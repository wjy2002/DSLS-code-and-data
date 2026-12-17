import copy, random, math, time
import numpy as np
import torch
from dsls.learning import PPO as PPOBase
from v5.learning import AnchoredPPO
class PPOv8(AnchoredPPO):
    @torch.no_grad()
    def sample(self, o, deterministic=False):
        dist = self.model.distribution(o)
        a = dist.probs.argmax() if deterministic else dist.sample()
        self.last_probs = dist.probs.cpu().numpy().copy()
        self.last_entropy = float(dist.entropy())
        return int(a), float(dist.log_prob(a))
from v7.environment import Environment
from v7.training import TrainerV7
from v4_diagnose import summarize
from .features import observation, leader_state
from .policy import AdaptiveDAGPolicy
from .leader import QoSLeader

class TrainerV8(TrainerV7):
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
        self.last_entropy = 0.0
        self.training_mode = mode
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        c = copy.deepcopy(self.c); c["seed"] = seed
        env = Environment(c)
        records = []; macro = None; mr = 0.0; steps = 0; macro_elapsed = 0.0
        total_bs = 0.0; total_fr = 0.0; stats = {}
        lam_pen = float(c.get("leader_pen_weight", 2.0))
        lam_delay = float(c.get("leader_delay_weight", 0.35))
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
            reward, bs = env.advance(c["dt"])
            d_delay = float(env.delay_cost.sum()) - d_before
            d_pen = float(env.deadline_penalties.sum()) - p_before
            r_leader_step = bs - lam_pen * d_pen - lam_delay * d_delay
            mr += (c["gamma"] ** macro_elapsed) * r_leader_step
            macro_elapsed += (env.time - old_time) / c["dt"]
            total_bs += bs; total_fr += float(sum(reward))
            steps += 1; self.interactions += 1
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
        boot = np.zeros(c["vehicles"])
        if not env.done and isinstance(self.follower, PPOBase):
            with torch.no_grad():
                boot = np.asarray([float(self.follower.model.v(observation(env, v))) for v in range(c["vehicles"])])
        return env, records, boot, dict(follower_reward=total_fr, leader_reward=total_bs, steps=steps, **stats)

def build_v8(c, use_prior=True, prior_max=1.5, gnn=True):
    tr = TrainerV8(c, "dsls")
    tr.follower = PPOv8(c, AdaptiveDAGPolicy(gnn=gnn, prior_max=prior_max, use_prior=use_prior), anchors=[])
    sdim = len(leader_state(Environment(copy.deepcopy(c))))
    tr.leader = QoSLeader(c, sdim)
    return tr

def collect_demos_v8(c, seed, count=12):
    data = []
    for k in range(count):
        cc = copy.deepcopy(c); cc["seed"] = seed + 30000 + k
        e = Environment(cc); step = 0
        prices = [0.15, 0.25, 0.35, 0.45]
        while e.time < e.horizon - 1e-9:
            if step % c["macro_steps"] == 0:
                ep = int((e.time + 1e-9) / c["dt"])
                groups = np.arange(c["irs_elements"]) * c["irs_groups"] // max(1, c["irs_elements"])
                coeff = np.zeros(c["irs_groups"], dtype=complex)
                for v in range(c["vehicles"]):
                    n = "L" + str(v); h = e.radio.segment(n, "B", ep)[0]
                    uv = e.radio.segment(n, "I", ep) * e.radio.segment("I", "B", ep)
                    for g in range(c["irs_groups"]):
                        coeff[g] += uv[groups == g].sum() * h.conjugate()
                ph = np.mod(-np.angle(coeff), 2 * np.pi)
                e.set_leader([prices[(k + step // c["macro_steps"]) % len(prices)]] + list(ph))
            while True:
                choices = [t for t in e.placeable() if all(
                    e.tasks[p].status == "done" or (e.tasks[p].status == "running" and (e.tasks[p].cycles - e.tasks[p].executed) / e.cpu[e.tasks[p].node].hz <= c["dt"])
                    for p in t.preds
                )]
                if not choices:
                    break
                priority = int(round(e.time / c["dt"])) % c["vehicles"]
                t = min(choices, key=lambda x: ((x.owner - priority) % c["vehicles"], x.id))
                o = observation(e, t.owner, t)
                p = o["placement"]; pl = o["plan"]; mask = o["mask"]
                # Deadline-risk + completion-speed + payment balanced teacher
                sc = p[:, 13] + 0.35 * pl[:, 0] / max(1, pl[0, 16]) + 0.25 * p[:, 14] + 2.0 * pl[:, 3]
                sc[~mask] = np.inf
                a = int(np.argmin(sc))
                data.append((o, a))
                e.place(t.id, o["nodes"][a])
            e.advance(c["dt"]); step += 1
    return data

def clone_bc_v8(tr, data, epochs=12, batch_size=64, lr=5e-4):
    model = tr.follower.model
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_val = 0.0
    for _ in range(epochs):
        idx = np.random.permutation(len(data))
        for start in range(0, len(idx), batch_size):
            losses = []
            for j in idx[start:start + batch_size]:
                o, a = data[j]
                d = model.distribution(o)
                losses.append(-d.log_prob(torch.as_tensor(a, device=d.logits.device)))
            loss = torch.stack(losses).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            loss_val = float(loss.detach())
    model.value_encoder.load_state_dict(model.encoder.state_dict())
    return loss_val
