from __future__ import annotations

import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
import copy
import hashlib
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

import final_control_clock as clock
from scene_calibration_v7 import TraceEnvironment
from dsls.metrics import execution_record, independently_recompute
from v7.standard_baselines import OriginalControlPPO, GreedyTrainer
from v7.training import OriginalOnlineTrainer
from v8.trainer_final import build_final_dsls, collect_demos_final
from v8.trainer import clone_bc_v8
from v4_diagnose import summarize

ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / "configs" / "main_protocol.json"
OUT = ROOT / "runs" / "main_experiment"
MAIN_CASE = "main"


def digest(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(val: object) -> str:
    return hashlib.sha256(
        json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def atomic_json(path: Path | str, val: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(
        json.dumps(
            val,
            allow_nan=False,
            separators=(",", ":"),
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def atomic_torch(path: Path | str, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def protocol() -> dict:
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


def resolved_cfg(p: dict, method: str, seed: int) -> dict:
    c = json.loads((ROOT / p["physical"]["base_config"]).read_text(encoding="utf-8"))
    c.update(p["physical"]["med3_overrides"])
    c.update(p["methods"][method]["config_delta"])
    c.update(p["cases"][MAIN_CASE]["overrides"])
    c.update(seed=seed, dataset_split="fit")
    if c.get("rpc_catalog"):
        rp = Path(c["rpc_catalog"])
        if not rp.is_absolute():
            c["rpc_catalog"] = str(ROOT / rp)
    c["budget_horizon"] = (
        math.ceil(
            max(
                13.0,
                (c["apps_per_vehicle"] - 1) * c["arrival_interval"] + c["deadline"] + c["grace"],
            )
            / c["dt"]
        )
        * c["dt"]
    )
    return c


def build_trainer(p: dict, method: str, seed: int):
    c = resolved_cfg(p, method, seed)
    if method == "dsls":
        return build_final_dsls(c, gnn=c.get("gnn", True))
    if method == "greedy":
        return GreedyTrainer(c, "greedy")
    if method == "fixed_original":
        tr = OriginalOnlineTrainer(c, "ppo_fixedbs", fixed=[0.5] + [math.pi] * c["irs_groups"])
        tr.follower.model = OriginalControlPPO(c["gnn"])
        tr.follower.opt = torch.optim.Adam(tr.follower.model.parameters(), lr=c["lr"])
        return tr
    if method == "ddqn_standard":
        return OriginalOnlineTrainer(c, "dueling_ddqn")
    if method == "shared_td3":
        return OriginalOnlineTrainer(c, "shared_td3_relaxation")
    if method == "random_standard":
        return OriginalOnlineTrainer(c, "random_sac")
    raise ValueError(f"Unknown method: {method}")


def eval_dev(tr, scenes: list[int]) -> dict:
    old_c = tr.c
    old_int = tr.interactions
    old_tm = copy.deepcopy(tr.timings)
    tr.c = copy.deepcopy(old_c)
    tr.c["dataset_split"] = "dev"
    rows = []
    try:
        for sc in scenes:
            e, _, _, _ = tr.rollout(sc, "evaluate")
            s = summarize(e)
            rows.append(
                dict(
                    scene=sc,
                    success_rate=float(s["success_rate"]),
                    completion_latency=None if s["mean_completed_latency"] is None else float(s["mean_completed_latency"]),
                    tav_j_per_dag=float(s["tav_j"]) / max(1, s["arrived_applications"]),
                    execution_cost=float(s["execution_cost"]),
                    bs_utility=float(s["bs_utility"]),
                    helper_utility=float(s["helper_utility"]),
                )
            )
    finally:
        tr.c = old_c
        tr.interactions = old_int
        tr.timings = old_tm
    lats = [r["completion_latency"] for r in rows if r["completion_latency"] is not None]
    return dict(
        success_rate=float(np.mean([r["success_rate"] for r in rows])),
        completion_latency=float(np.mean(lats)) if lats else float("nan"),
        tav_energy_per_dag=float(np.mean([r["tav_j_per_dag"] for r in rows])),
        execution_cost=float(np.mean([r["execution_cost"] for r in rows])),
        bs_net_utility=float(np.mean([r["bs_utility"] for r in rows])),
        helper_utility=float(np.mean([r["helper_utility"] for r in rows])),
    )


def train_one(spec: tuple[dict, str, int]) -> str:
    p, method, seed = spec
    t0 = time.perf_counter()
    c = resolved_cfg(p, method, seed)
    case_spec = p["cases"][MAIN_CASE]
    budget = int(case_spec["steps"])
    ckpts = list(case_spec["checkpoints"])
    thash = fingerprint(
        dict(
            case=MAIN_CASE,
            method=method,
            seed=seed,
            cfg=c,
            budget=budget,
            ckpts=ckpts,
            src=p["runtime_source_sha256"],
        )
    )
    res_file = OUT / "train" / f"{MAIN_CASE}_{method}_{seed}.json"
    if res_file.exists():
        old = json.loads(res_file.read_text(encoding="utf-8"))
        if old.get("task_hash") == thash and all(
            (ROOT / ck["path"]).exists() for ck in old.get("checkpoints", {}).values()
        ):
            return f"[SKIP] {MAIN_CASE}/{method}/s{seed}"

    tr = build_trainer(p, method, seed)
    if method == "dsls":
        demos = collect_demos_final(c, seed, count=p["training"]["bc_episodes"])
        clone_bc_v8(tr, demos, epochs=p["training"]["bc_epochs"])
        rng = random.Random(seed)
        samp = rng.sample(demos, min(p["training"]["bc_anchors"], len(demos)))
        with torch.no_grad():
            tr.follower.anchors = [
                (o, tr.follower.model.distribution(o).probs.detach().cpu().numpy().copy()) for o, _ in samp
            ]
    tr.interactions = 0
    tr.timings = {}

    nf, nl = p["training"]["follower_leader_cycle"]
    phase = 0
    ep = 0
    history = []
    ckpt_records = {}
    base_lr = float(c.get("lr", 1.5e-4))
    base_llr = float(c.get("leader_lr", 4e-5))
    dev_scenes = p["training"]["selection_scenes"]

    while tr.interactions < budget:
        pos = phase % (nf + nl)
        if method == "fixed_original":
            mode = "follower"
        elif method == "random_standard":
            mode = "leader"
        else:
            mode = "follower" if pos < nf else "leader"

        if method == "dsls" and mode == "leader" and pos == nf:
            tr.version += 1
            tr.leader.clear_version(tr.version)
            frac = min(1.0, tr.interactions / budget)
            for pg in tr.leader.ao.param_groups:
                pg["lr"] = base_llr * (1.0 - 0.9 * frac)

        e, recs, boot, stats = tr.rollout(seed + 700000 + phase, mode)
        if method == "dsls" and mode == "follower":
            frac = min(1.0, tr.interactions / budget)
            for pg in tr.follower.opt.param_groups:
                pg["lr"] = base_lr * (1.0 - 0.9 * frac)
            tr.follower.update(recs, boot)
            tr.ppo_updates += 1
        elif method == "fixed_original" and mode == "follower":
            tr.follower.update(recs, boot)
            tr.ppo_updates += 1

        ep += 1
        s = summarize(e)
        arr = max(1, int(s["arrived_applications"]))
        history.append(
            dict(
                scenario=MAIN_CASE,
                algorithm=p["methods"][method]["label"],
                method_id=method,
                seed=seed,
                episode=ep,
                training_steps=int(tr.interactions),
                update_mode=mode,
                completion_latency=None if s["mean_completed_latency"] is None else float(s["mean_completed_latency"]),
                all_sample_latency=float(s["observed_response_mean"]),
                task_success_rate=float(s["success_rate"]),
                task_success_rate_pct=float(s["success_rate"]) * 100.0,
                tav_energy_total=float(s["tav_j"]),
                arrived_dag_count=int(arr),
                tav_energy_per_dag=float(s["tav_j"]) / arr,
                system_energy=float(s["system_j"]),
                bs_net_utility=float(s["bs_utility"]),
                helper_utility=float(s["helper_utility"]),
                comprehensive_cost=float(s["execution_cost"]),
                follower_reward=float(stats["follower_reward"]),
                leader_reward=float(stats["leader_reward"]),
            )
        )

        if tr.interactions in ckpts:
            step = int(tr.interactions)
            ck_path = OUT / "models" / f"{MAIN_CASE}_{method}_{seed}_{step}.pt"
            s_buf = getattr(tr.follower, "buffer", None) if tr.follower is not None else None
            s_rep = getattr(tr.leader, "replay", None) if tr.leader is not None else None
            s_anc = getattr(tr.follower, "anchors", None) if tr.follower is not None else None
            if s_buf is not None:
                tr.follower.buffer = []
            if s_rep is not None:
                tr.leader.replay = []
            if s_anc is not None:
                tr.follower.anchors = []
            try:
                atomic_torch(ck_path, {"trainer": tr, "step": step, "case": MAIN_CASE, "method": method, "seed": seed})
            finally:
                if s_buf is not None:
                    tr.follower.buffer = s_buf
                if s_rep is not None:
                    tr.leader.replay = s_rep
                if s_anc is not None:
                    tr.follower.anchors = s_anc
            dev_sum = eval_dev(tr, dev_scenes)
            ckpt_records[str(step)] = dict(
                step=step,
                path=ck_path.relative_to(ROOT).as_posix(),
                sha256=digest(ck_path),
                dev=dev_sum,
            )
        phase += 1

    out_data = dict(
        task_hash=thash,
        case=MAIN_CASE,
        method=method,
        seed=seed,
        budget=budget,
        seconds=round(time.perf_counter() - t0, 2),
        checkpoints=ckpt_records,
        history=history,
    )
    atomic_json(res_file, out_data)
    last_dev = ckpt_records[str(ckpts[-1])]["dev"]
    return (
        f"[OK] {MAIN_CASE:8s} {method:15s} s{seed} | "
        f"END({budget}): SR={last_dev['success_rate']*100:5.2f}% Cost={last_dev['execution_cost']:5.1f} t={out_data['seconds']}s"
    )


def cmd_train(workers: int) -> None:
    p = protocol()
    order_weight = {"dsls": 0, "fixed_original": 1, "shared_td3": 2, "ddqn_standard": 3, "random_standard": 4}
    jobs = []
    for m in p["cases"][MAIN_CASE]["methods"]:
        if m == "greedy":
            continue
        for s in p["training"]["seeds"]:
            jobs.append((order_weight[m], m, s))
    jobs.sort()
    specs = [(p, m, s) for _, m, s in jobs]
    print(f"Launching {len(specs)} main-experiment training tasks with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(train_one, sp) for sp in specs]):
            print(fut.result(), flush=True)


class SplitTestEnv(TraceEnvironment):
    split = "test"
    last = None

    def __init__(self, c, case=None):
        c = copy.deepcopy(c)
        c["dataset_split"] = self.split
        super().__init__(c, case)
        self.controls = []
        SplitTestEnv.last = self

    def set_leader(self, a):
        super().set_leader(a)
        self.controls.append(dict(time=self.time, price=self.price, phases=self.radio.phases.tolist()))


def select_checkpoints(p: dict) -> dict:
    sel = {MAIN_CASE: {}}
    ckpts = [str(s) for s in p["cases"][MAIN_CASE]["checkpoints"]]
    for m in p["cases"][MAIN_CASE]["methods"]:
        if m == "greedy":
            sel[MAIN_CASE][m] = dict(selected_step=0, per_seed={})
            continue
        seeds = p["training"]["seeds"]
        cand = []
        for st in ckpts:
            costs, srs = [], []
            for sd in seeds:
                f = OUT / "train" / f"{MAIN_CASE}_{m}_{sd}.json"
                d = json.loads(f.read_text(encoding="utf-8"))
                dev = d["checkpoints"][st]["dev"]
                costs.append(dev["execution_cost"])
                srs.append(dev["success_rate"])
            cand.append((float(np.mean(costs)), -float(np.mean(srs)), -int(st), st))
        cand.sort()
        best_st = cand[0][3]
        per_seed = {}
        for sd in seeds:
            d = json.loads((OUT / "train" / f"{MAIN_CASE}_{m}_{sd}.json").read_text(encoding="utf-8"))
            per_seed[str(sd)] = d["checkpoints"][best_st]
        sel[MAIN_CASE][m] = dict(selected_step=int(best_st), per_seed=per_seed)
    atomic_json(OUT / "selection.json", sel)
    return sel


def load_selected_trainer(p: dict, sel: dict, method: str, seed: int):
    if method == "greedy":
        return build_trainer(p, "greedy", seed)
    ck = sel[MAIN_CASE][method]["per_seed"][str(seed)]
    p_path = ROOT / ck["path"]
    if digest(p_path) != ck["sha256"]:
        raise RuntimeError(f"Checksum mismatch: {p_path}")
    return torch.load(p_path, weights_only=False, map_location="cpu")["trainer"]


def profile_one(p: dict, sel: dict, method: str) -> dict:
    tr = load_selected_trainer(p, sel, method, 11)
    old = clock.TraceEnvironment
    clock.TraceEnvironment = SplitTestEnv
    SplitTestEnv.split = "dev"
    sc = p["evaluation"]["a3_profiling_scene"]
    repeats = p["evaluation"]["a3_profiling_repeats"]
    task_med, lead_med, cyc_med = [], [], []
    try:
        for rep in range(repeats):
            r = clock.run(tr, sc, False, cost=None, vehicles=tr.c["vehicles"], helpers=tr.c["helpers"])
            if rep > 0:
                acts = r["timing"]["action_seconds"]
                leds = r["timing"]["leader_seconds"]
                cycs = r["timing"]["cycle_seconds"]
                task_med.append(float(np.median(acts)) if acts else 0.0)
                lead_med.append(float(np.median(leds)) if leds else 0.0)
                cyc_med.append(float(np.median(cycs)) if cycs else 0.0)
    finally:
        clock.TraceEnvironment = old
    return dict(
        task_seconds=float(np.median(task_med)),
        leader_seconds=float(np.median(lead_med)),
        cycle_seconds=float(np.median(cyc_med)),
        task_ms=float(np.median(task_med)) * 1000.0,
        leader_ms=float(np.median(lead_med)) * 1000.0,
    )


def cmd_profile() -> None:
    p = protocol()
    sel = select_checkpoints(p)
    prof_file = OUT / "timings_a3.json"
    timings = json.loads(prof_file.read_text(encoding="utf-8")) if prof_file.exists() else {}
    timings.setdefault(MAIN_CASE, {})
    for m in p["cases"][MAIN_CASE]["methods"]:
        if m in timings[MAIN_CASE]:
            continue
        res = profile_one(p, sel, m)
        timings[MAIN_CASE][m] = res
        atomic_json(prof_file, timings)
        print(f"  [PROF] {MAIN_CASE:8s} {m:15s}: task={res['task_ms']:.3f}ms leader={res['leader_ms']:.3f}ms", flush=True)


def eval_bundle(spec: tuple[dict, dict, dict, str, int, str]) -> str:
    p, sel, timings, method, seed, clock_mode = spec
    out_file = OUT / "eval" / f"{MAIN_CASE}_{method}_{seed}_{clock_mode}.json"
    if out_file.exists():
        return f"[SKIP] {out_file.name}"
    tr = load_selected_trainer(p, sel, method, seed)
    cost = timings[MAIN_CASE][method] if clock_mode == "measured" else None
    old = clock.TraceEnvironment
    clock.TraceEnvironment = SplitTestEnv
    SplitTestEnv.split = "test"
    rows = []
    try:
        for sc in p["evaluation"]["scenes"]:
            r = clock.run(tr, sc, False, cost=cost, vehicles=tr.c["vehicles"], helpers=tr.c["helpers"])
            e = SplitTestEnv.last
            rec = execution_record(e)
            ind = independently_recompute(rec)
            m = r["metrics"]
            apps = max(1, m["arrived_applications"])
            errs = {k: abs(ind[k] - m[k]) for k in ("system_j", "tav_payment", "success_rate")}
            cons = max(
                [
                    abs(e.busy_seconds[n] * cpu.hz - sum(t.executed for t in e.tasks.values() if t.node == n)) / 1e9
                    for n, cpu in e.cpu.items()
                ]
                or [0.0]
            )
            if max(errs.values()) > 1e-6 or cons > 1e-7 or abs(m["ledger_residual"]) > 1e-6:
                raise ArithmeticError(
                    f"Conservation/recompute failed on {MAIN_CASE}/{method}/s{seed}/sc{sc}: {errs}, cons={cons}, bal={m['ledger_residual']}"
                )
            prices = [ctrl["price"] for ctrl in e.controls]
            rows.append(
                dict(
                    scene=sc,
                    workload_sha256=e.workload_sha256,
                    completion_latency=m["mean_completed_latency"],
                    observed_response_mean=m["observed_response_mean"],
                    tav_energy_per_dag=m["tav_j"] / apps,
                    system_energy=m["system_j"],
                    task_success_rate_pct=m["success_rate"] * 100.0,
                    bs_net_utility=m["bs_utility"],
                    helper_utility=m["helper_utility"],
                    comprehensive_cost=m["execution_cost"],
                    mean_price=float(np.mean(prices)) if prices else float(e.price),
                    com_w=float(m["communication_wait"]),
                    cpu_wait_mean=float(m["cpu_wait_mean"]),
                    skipped_nominal_ticks=int(r["timing"]["skipped_nominal_ticks"]),
                    controller_expired=int(r["timing"]["controller_expired"]),
                    max_abs_err=float(max(errs.values())),
                    max_cpu_cons=float(cons),
                    ledger_residual=float(abs(m["ledger_residual"])),
                )
            )
    finally:
        clock.TraceEnvironment = old
    atomic_json(out_file, dict(tag=MAIN_CASE, src_case=MAIN_CASE, method=method, seed=seed, clock=clock_mode, rows=rows))
    sr = float(np.mean([x["task_success_rate_pct"] for x in rows]))
    c_mean = float(np.mean([x["comprehensive_cost"] for x in rows]))
    return f"[EVAL] {MAIN_CASE:8s} {method:15s} s{seed} ({clock_mode:8s}): SR={sr:5.2f}% Cost={c_mean:5.1f}"


def cmd_evaluate(workers: int) -> None:
    p = protocol()
    sel = select_checkpoints(p)
    timings = json.loads((OUT / "timings_a3.json").read_text(encoding="utf-8"))
    specs = []
    for m in p["cases"][MAIN_CASE]["methods"]:
        seeds = [11] if m == "greedy" else p["training"]["seeds"]
        for s in seeds:
            specs.append((p, sel, timings, m, s, "measured"))
            specs.append((p, sel, timings, m, s, "ideal"))
    print(f"Evaluating {len(specs)} main-experiment bundles (30 scenes each) with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(eval_bundle, sp) for sp in specs]):
            print(fut.result(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="DSLS Main Experiment Runner (main case only)")
    ap.add_argument("cmd", choices=["train", "profile", "evaluate", "all"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args.workers)
    elif args.cmd == "profile":
        cmd_profile()
    elif args.cmd == "evaluate":
        cmd_evaluate(args.workers)
    elif args.cmd == "all":
        cmd_train(args.workers)
        cmd_profile()
        cmd_evaluate(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
