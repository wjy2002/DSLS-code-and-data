import copy, math, random
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

class LeaderActorV8(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.mu = nn.Linear(128, action_dim)
        self.logstd = nn.Linear(128, action_dim)
        nn.init.zeros_(self.mu.weight)
        nn.init.constant_(self.mu.bias, 0.0)
        with torch.no_grad():
            self.mu.bias[0] = -0.35  # initial price ~0.33 (well above HeV IR floor 0.143)
        nn.init.constant_(self.logstd.bias, -1.1)

    def parameters_of_distribution(self, s):
        h = self.net(s)
        return self.mu(h), self.logstd(h).clamp(-5.0, 0.5)

    def forward(self, s, deterministic=False):
        mu, ls = self.parameters_of_distribution(s)
        d = Normal(mu, ls.exp())
        z = mu if deterministic else d.rsample()
        a = z.tanh()
        lp = d.log_prob(z) - torch.log(1.0 - a.square() + 1e-6)
        return a, lp

class LeaderQV8(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))

class QoSLeader:
    def __init__(self, c, state_dim):
        self.c = c
        ad = 1 + c["irs_groups"]
        self.actor = LeaderActorV8(state_dim, ad)
        self.q1 = LeaderQV8(state_dim, ad)
        self.q2 = LeaderQV8(state_dim, ad)
        self.t1 = copy.deepcopy(self.q1)
        self.t2 = copy.deepcopy(self.q2)
        for p in list(self.t1.parameters()) + list(self.t2.parameters()):
            p.requires_grad_(False)
        self.ao = torch.optim.Adam(self.actor.parameters(), lr=c.get("leader_lr", 1e-4))
        self.qo = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=c.get("critic_lr", 3e-4))
        self.log_alpha = torch.tensor([math.log(0.03), math.log(0.03)], requires_grad=True)
        self.alphao = torch.optim.Adam([self.log_alpha], lr=1e-4)
        self.replay = []
        self.version = 0
        self.n = 0

    def action(self, s, deterministic=False):
        with torch.no_grad():
            a, _ = self.actor(torch.tensor(s, dtype=torch.float32)[None], deterministic)
        raw = a[0].numpy()
        out = raw.copy()
        out[0] = (raw[0] + 1.0) / 2.0 * (self.c["price_max"] - self.c["price_min"]) + self.c["price_min"]
        out[1:] = (raw[1:] + 1.0) * np.pi
        return raw, out

    def push(self, s, a, r, ns, done, steps):
        self.replay.append((s, a, r, ns, done, steps, self.version))
        self.replay = self.replay[-6000:]

    def clear_version(self, version):
        self.version = version
        self.replay = self.replay[-512:]

    def entropy_term(self, lp):
        alpha = self.log_alpha.detach().exp()
        return alpha[0] * lp[:, :1] + alpha[1] * lp[:, 1:].sum(-1, keepdim=True)

    def update(self):
        if len(self.replay) < self.c.get("replay_warmup", 48):
            return dict(sac_updates=0)
        cur = [r for r in self.replay if r[-1] == self.version]
        old = [r for r in self.replay if r[-1] != self.version]
        size = 32
        batch = random.choices(cur or self.replay, k=size // 2) + random.choices(old or cur or self.replay, k=size // 2)
        cols = list(zip(*batch))
        s, a, r, ns, done, span = [torch.tensor(np.array(x), dtype=torch.float32) for x in cols[:6]]
        w = torch.tensor([0.8 ** (self.version - v) for v in cols[6]], dtype=torch.float32)[:, None]
        w = w / w.mean()
        with torch.no_grad():
            na, lp = self.actor(ns)
            y = r[:, None] + (self.c["gamma"] ** span[:, None]) * (1.0 - done[:, None]) * (
                torch.minimum(self.t1(ns, na), self.t2(ns, na)) - self.entropy_term(lp)
            )
        loss = (w * (
            torch.nn.functional.smooth_l1_loss(self.q1(s, a), y, reduction="none") +
            torch.nn.functional.smooth_l1_loss(self.q2(s, a), y, reduction="none")
        )).mean()
        self.qo.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 5.0)
        self.qo.step()

        with torch.no_grad():
            old_mu, old_ls = self.actor.parameters_of_distribution(s)
        old_params = [p.detach().clone() for p in self.actor.parameters()]

        for p in list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(False)
        aa, lp = self.actor(s)
        al = (self.entropy_term(lp) - torch.minimum(self.q1(s, aa), self.q2(s, aa))).mean()
        self.ao.zero_grad(); al.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.ao.step()
        for p in list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(True)

        # Trust-region KL guard prevents tanh boundary collapse
        kl_limit = float(self.c.get("leader_kl", 0.015))
        with torch.no_grad():
            new_mu, new_ls = self.actor.parameters_of_distribution(s)
            old_sd, new_sd = old_ls.exp(), new_ls.exp()
            kl = float(((new_ls - old_ls) + (old_sd.square() + (old_mu - new_mu).square()) / (2.0 * new_sd.square()) - 0.5).sum(-1).mean())
        if kl > kl_limit:
            with torch.no_grad():
                for p, old_p in zip(self.actor.parameters(), old_params):
                    p.copy_(old_p)

        grouped = torch.cat([lp[:, :1], lp[:, 1:].sum(-1, keepdim=True)], dim=-1)
        target = lp.new_tensor([-1.0, -2.0])
        alpha_loss = -(self.log_alpha * (grouped.detach() + target)).mean()
        self.alphao.zero_grad(); alpha_loss.backward(); self.alphao.step()
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(0.001), math.log(0.15))

        with torch.no_grad():
            for q, t in [(self.q1, self.t1), (self.q2, self.t2)]:
                for p, z in zip(q.parameters(), t.parameters()):
                    z.lerp_(p, self.c["tau"])
        self.n += 1
        return dict(
            sac_updates=1,
            sac_critic_loss=float(loss.detach()),
            sac_actor_loss=float(al.detach()),
            leader_kl=kl,
            alpha_price=float(self.log_alpha[0].detach().exp()),
            alpha_phase=float(self.log_alpha[1].detach().exp()),
        )
