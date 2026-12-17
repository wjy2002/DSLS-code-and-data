"""Fast local verification suite for the extracted DSLS Main Experiment codebase."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import final_control_clock as clock
import run_main as rm
from dsls.metrics import execution_record, independently_recompute
from v7.risk_native import USING_NATIVE_C


def main() -> int:
    p = rm.protocol()
    assert list(p["cases"].keys()) == ["main"], f"Expected only 'main' case, got {list(p['cases'].keys())}"
    assert "hev_study" not in p, "Unexpected hev_study in main-only protocol"
    print(f"[CHECK] Protocol verified: cases={list(p['cases'].keys())}, methods={p['cases']['main']['methods']}")
    print(f"[CHECK] risk_native backend: {'Native C' if USING_NATIVE_C else 'Python/NumPy fallback'}")

    old_split = rm.SplitTestEnv.split
    old_env_cls = clock.TraceEnvironment
    clock.TraceEnvironment = rm.SplitTestEnv
    rm.SplitTestEnv.split = "dev"

    try:
        for method in p["cases"]["main"]["methods"]:
            tr = rm.build_trainer(p, method, seed=11)
            if method == "dsls":
                # Quick 1-episode BC warm check + 1 rollout + clock conservation check
                demos = rm.collect_demos_final(tr.c, 11, count=1)
                assert len(demos) > 0, "Empty demos"
            r = clock.run(tr, 31001, False, cost=None, vehicles=tr.c["vehicles"], helpers=tr.c["helpers"])
            e = rm.SplitTestEnv.last
            rec = execution_record(e)
            ind = independently_recompute(rec)
            m = r["metrics"]
            errs = {k: abs(ind[k] - m[k]) for k in ("system_j", "tav_payment", "success_rate")}
            cons = max(
                [
                    abs(e.busy_seconds[n] * cpu.hz - sum(t.executed for t in e.tasks.values() if t.node == n)) / 1e9
                    for n, cpu in e.cpu.items()
                ]
                or [0.0]
            )
            assert max(errs.values()) < 1e-6, f"{method} recompute err: {errs}"
            assert cons < 1e-7, f"{method} cpu cons err: {cons}"
            assert abs(m["ledger_residual"]) < 1e-6, f"{method} ledger residual: {m['ledger_residual']}"
            print(
                f"[PASS] {method:15s} | SR={m['success_rate']*100:5.1f}% "
                f"Cost={m['execution_cost']:5.1f} | err={max(errs.values()):.1e} cons={cons:.1e}"
            )
    finally:
        clock.TraceEnvironment = old_env_cls
        rm.SplitTestEnv.split = old_split

    print("[SUCCESS] All 6 main-experiment algorithms verified locally.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
