import random
import numpy as np
import torch
from .leader import QoSLeader

class QoSLeaderV9(QoSLeader):
    def clear_version(self, version):
        self.version = version
        self.replay = self.replay[-1024:]

    def update(self):
        if len(self.replay) < self.c.get("replay_warmup", 48):
            return dict(sac_updates=0)
        cur = [r for r in self.replay if r[-1] == self.version]
        old = [r for r in self.replay if r[-1] != self.version]
        size = 32
        # Avoid 16x oversampling of tiny initial cur buffers at block start
        if len(cur) >= 16 and old:
            batch = random.choices(cur, k=size // 2) + random.choices(old, k=size // 2)
        else:
            recent = self.replay[-256:]
            batch = random.choices(recent, k=size)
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

        kl_limit = float(self.c.get("leader_kl", 0.008))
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
            self.log_alpha.clamp_(float(np.log(0.001)), float(np.log(0.15)))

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
