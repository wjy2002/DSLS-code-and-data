import copy, random, time
import numpy as np
import torch
from dsls.learning import PPO as PPOBase
from v7.environment import Environment
from v7.training import TrainerV7
from .features_final import observation, leader_state
from .policy_v8 import AdaptiveDAGPolicyV8
from .leader_v9 import QoSLeaderV9
from .trainer import PPOv8, clone_bc_v8

class TrainerV8_Frozen(TrainerV7):
    def __init__(self, c, algorithm="dsls", fixed=None):
        super().__init__(c, algorithm, fixed=fixed)

    def _leader_state(self, env):
        return leader_state(env, getattr(self, "last_entropy", 0.0))

    def _decide(self, env, deterministic, pending=None):
        factors = [[] for _ in range(self.c["vehicles"])]
        ent = []
        while True:
            choices = [
                t for t in env.placeable()
                if all(
                    env.tasks[p].status == "done" or (
                        env.tasks[p].status == "running" and
                        (env.tasks[p].cycles - env.tasks[p].executed) / env.cpu[env.tasks[p].node].hz <= env.c["dt"]
                    )
                    for p in t.preds
                )
            ]
            if not choices:
                break
            priority = int(round(env.time / env.c["dt"])) % env.c["vehicles"]
            t = min(choices, key=lambda x: ((x.owner - priority) % env.c["vehicles"], x.id))
            t0 = time.perf_counter()
            o = observation(env, t.owner, t)
            self.timings["candidate_and_graph"] = self.timings.get("candidate_and_graph", 0.0) + time.perf_counter() - t0
            agent = self.follower
            t1 = time.perf_counter()
            a, lp = agent.sample(o, deterministic)
            ent.append(agent.last_entropy)
            self.timings["follower_inference"] = self.timings.get("follower_inference", 0.0) + time.perf_counter() - t1
            executed, reason = env.place(t.id, o["nodes"][a])
            value = float(agent.model.v(o).detach()) if getattr(self, "training_mode", "evaluate") == "follower" else 0.0
            factors[t.owner].append(dict(
                obs=o, raw=a, old_log_prob=lp, value=value,
                executed=o["nodes"].index(executed), reason=reason,
                old_probs=agent.last_probs.copy(),
            ))
        if ent:
            self.last_entropy = float(np.mean(ent))
        return factors

    def rollout(self, seed, mode="evaluate", limit=None):
        saved_interactions = self.interactions
        self.last_entropy = 0.0
        self.training_mode = mode
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        c = copy.deepcopy(self.c); c["seed"] = seed
        env = Environment(c)
        records = []; macro = None; mr = 0.0; steps = 0; macro_elapsed = 0.0
        total_bs = 0.0; total_fr = 0.0; stats = {}
        lam_pen = float(c.get("leader_pen_weight", 1.25))
        lam_delay = float(c.get("leader_delay_weight", 0.12))
        lam_markup = float(c.get("leader_markup_weight", 1.45))
        p_ref = float(c.get("leader_price_ref", 0.42))
        price_trace = []
        while (env.time < env.horizon - 1e-9 if mode != "evaluate" or c.get("budget_horizon") else not env.done):
            if steps % c["macro_steps"] == 0:
                if macro is not None and mode == "leader":
                    s, raw = macro
                    self.leader.push(s, raw, mr, self._leader_state(env), False, macro_elapsed)
                    stats.update(self.leader.update())
                    self.leader_updates += stats.get("sac_updates", 0)
                state = self._leader_state(env)
                t0 = time.perf_counter()
                raw, action = self._leader_action(env, mode == "evaluate")
                self.timings["sac_inference"] = self.timings.get("sac_inference", 0.0) + time.perf_counter() - t0
                env.set_leader(action)
                price_trace.append(float(env.price))
                macro = (state, raw); mr = 0.0; macro_elapsed = 0.0

            states = [observation(env, v) for v in range(c["vehicles"])]
            if isinstance(self.follower, PPOBase) and mode == "follower":
                with torch.no_grad():
                    values = np.asarray([float(self.follower.model.v(o)) for o in states])
            else:
                values = np.zeros(c["vehicles"])
            factors = self._decide(env, mode == "evaluate")
            old_time = env.time
            d_before = float(env.delay_cost.sum())
            p_before = float(env.deadline_penalties.sum())
            pay_before = float(sum(env.ledger.pay.values()))
            reward, bs = env.advance(c["dt"])
            d_delay = float(env.delay_cost.sum()) - d_before
            d_pen = float(env.deadline_penalties.sum()) - p_before
            d_pay = float(sum(env.ledger.pay.values())) - pay_before
            offloaded_g = d_pay / max(env.price, 1e-6) if env.price > 1e-6 else 0.0
            markup_pen = lam_markup * max(0.0, env.price - p_ref) * offloaded_g
            r_leader_step = bs - lam_pen * d_pen - lam_delay * d_delay - markup_pen
            mr += (c["gamma"] ** macro_elapsed) * r_leader_step
            macro_elapsed += (env.time - old_time) / c["dt"]
            total_bs += bs; total_fr += float(sum(reward))
            steps += 1
            if mode != "evaluate":
                self.interactions += 1
            records.append(dict(
                states=states, factors=factors, values=values, rewards=reward,
                done=np.asarray([all(a.terminal is not None for a in env.apps.values() if a.owner == v) for v in range(c["vehicles"])]),
            ))
            if limit and steps >= limit:
                break
        if mode == "leader" and macro is not None:
            s, raw = macro
            self.leader.push(s, raw, mr, self._leader_state(env), env.done, macro_elapsed)
            stats.update(self.leader.update())
            self.leader_updates += stats.get("sac_updates", 0)
        if mode == "evaluate":
            self.interactions = saved_interactions
        boot = np.zeros(c["vehicles"])
        if not env.done and isinstance(self.follower, PPOBase) and mode == "follower":
            with torch.no_grad():
                boot = np.asarray([float(self.follower.model.v(observation(env, v))) for v in range(c["vehicles"])])
        env._price_trace = price_trace
        return env, records, boot, dict(follower_reward=total_fr, leader_reward=total_bs, steps=steps, **stats)

def collect_demos_final(c, seed, count=12):
    """Collect behavior cloning demonstrations using coherent IRS + balanced RobustPlanner score."""
    data = []
    for k in range(count):
        cfg = copy.deepcopy(c)
        cfg.update(seed=seed + 30000 + k, dataset_split="fit")
        e = Environment(cfg); step = 0
        prices = [0.15, 0.25, 0.35, 0.45]
        while e.time < e.horizon - 1e-9:
            if step % cfg["macro_steps"] == 0:
                if cfg.get("irs", True) and cfg.get("irs_elements", 0) > 0:
                    ep = int((e.time + 1e-9) / cfg["dt"])
                    groups = np.arange(cfg["irs_elements"]) * cfg["irs_groups"] // max(1, cfg["irs_elements"])
                    coeff = np.zeros(cfg["irs_groups"], dtype=complex)
                    for v in range(cfg["vehicles"]):
                        n = "L" + str(v); h = e.radio.segment(n, "B", ep)[0]
                        uv = e.radio.segment(n, "I", ep) * e.radio.segment("I", "B", ep)
                        for g in range(cfg["irs_groups"]):
                            coeff[g] += uv[groups == g].sum() * h.conjugate()
                    ph = list(np.mod(-np.angle(coeff), 2 * np.pi))
                else:
                    ph = [0.0] * cfg["irs_groups"]
                e.set_leader([prices[(k + step // cfg["macro_steps"]) % len(prices)]] + ph)
            while True:
                choices = [t for t in e.placeable() if all(
                    e.tasks[p].status == "done" or (e.tasks[p].status == "running" and (e.tasks[p].cycles - e.tasks[p].executed) / e.cpu[e.tasks[p].node].hz <= cfg["dt"])
                    for p in t.preds
                )]
                if not choices:
                    break
                priority = int(round(e.time / cfg["dt"])) % cfg["vehicles"]
                t = min(choices, key=lambda x: ((x.owner - priority) % cfg["vehicles"], x.id))
                o = observation(e, t.owner, t)
                pl_f = o["placement"]; pl = o["plan"]; mask = o["mask"]
                sc = pl_f[:, 13] + 0.35 * pl[:, 0] / max(1, pl[0, 16]) + 0.25 * pl_f[:, 14] + 0.4 * pl[:, 9] + 2.0 * pl[:, 3]
                sc[~mask] = np.inf
                a = int(np.argmin(sc))
                data.append((o, a))
                e.place(t.id, o["nodes"][a])
            e.advance(cfg["dt"]); step += 1
    return data

def build_final_dsls(c, gnn=True):
    tr = TrainerV8_Frozen(c, "dsls")
    tr.follower = PPOv8(c, AdaptiveDAGPolicyV8(gnn=gnn, prior_max=1.5, use_prior=True), anchors=[])
    sdim = len(leader_state(Environment(copy.deepcopy(c))))
    tr.leader = QoSLeaderV9(c, sdim)
    with torch.no_grad():
        tr.leader.actor.mu.bias[0] = -0.25
        tr.leader.actor.logstd.bias.fill_(-1.5)
    return tr
