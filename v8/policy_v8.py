import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

D = 32

class ReZeroBiDirEncoderV8(nn.Module):
    def __init__(self, in_dim=14, hidden=D, layers=2, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.in_dim = in_dim
        self.hidden = hidden
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh())
        self.msgs = nn.ModuleList([nn.Linear(3 * hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.res_scale = nn.Parameter(torch.full((layers,), 0.25))

    def forward(self, x, edges, edge_data=None):
        h0 = self.input(x)
        if not self.enabled or len(h0) == 0:
            return h0
        h = h0
        has_edges = edges.numel() > 0
        if has_edges:
            u, v = edges
            w = torch.ones(len(u), 1, device=h.device) if edge_data is None else (1.0 + torch.log1p(edge_data[:, None]))
            ones = torch.ones(len(u), 1, device=h.device)
        for idx, (msg_l, norm_l) in enumerate(zip(self.msgs, self.norms)):
            pre = torch.zeros_like(h)
            suc = torch.zeros_like(h)
            degp = torch.zeros(len(h), 1, device=h.device)
            degs = torch.zeros_like(degp)
            if has_edges:
                pre.index_add_(0, v, h[u] * w)
                suc.index_add_(0, u, h[v] * w)
                degp.index_add_(0, v, ones)
                degs.index_add_(0, u, ones)
            cat = torch.cat([h, pre / degp.clamp_min(1.0), suc / degs.clamp_min(1.0)], dim=-1)
            upd = norm_l(torch.tanh(msg_l(cat)))
            h = h + self.res_scale[idx].clamp(-0.8, 0.8) * upd
        return h

class AdaptiveDAGPolicyV8(nn.Module):
    def __init__(self, gnn=True, prior_max=1.5, use_prior=True):
        super().__init__()
        self.encoder = ReZeroBiDirEncoderV8(14, D, layers=2, enabled=gnn)
        self.value_encoder = ReZeroBiDirEncoderV8(14, D, layers=2, enabled=gnn)
        self.use_prior = use_prior
        self.prior_max = float(prior_max)
        self.register_buffer(
            "plan_scale",
            torch.tensor([50., 5., 5., 1., 50., 5., 30., 20., 2., 5., 20., 10., 5., 5., 5., 10., 10., 4.], dtype=torch.float32),
        )
        self.register_buffer("dag_scale", torch.tensor([5., 5., 2., 5.], dtype=torch.float32))
        self.node_proj = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.SiLU())
        self.cand_proj = nn.Sequential(nn.Linear(52, 64), nn.LayerNorm(64), nn.SiLU())
        # FiLM modulation allows graph node state h to scale candidate-specific costs/latencies
        self.node_film = nn.Linear(D, 128)
        self.score = nn.Sequential(
            nn.Linear(D + 64, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.prior_gate = nn.Linear(D, 1)
        nn.init.zeros_(self.prior_gate.weight)
        nn.init.zeros_(self.prior_gate.bias)

        self.value = nn.Sequential(
            nn.Linear(2 * D + 12, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode(self, o):
        dev = next(self.parameters()).device
        return self.encoder(
            torch.as_tensor(o["x"], device=dev, dtype=torch.float32),
            torch.as_tensor(o["edges"], device=dev, dtype=torch.long),
            torch.as_tensor(o.get("edge_data", np.ones(o["edges"].shape[1])), device=dev, dtype=torch.float32),
        )

    def _cand_tensor(self, o, dev):
        cand = torch.as_tensor(o["candidates"], device=dev, dtype=torch.float32)
        place = torch.as_tensor(o["placement"], device=dev, dtype=torch.float32)
        plan_raw = torch.as_tensor(o["plan"], device=dev, dtype=torch.float32)
        plan = plan_raw / self.plan_scale
        dag = torch.as_tensor(o["dag"], device=dev, dtype=torch.float32) / self.dag_scale
        mask = torch.as_tensor(o["mask"], device=dev, dtype=torch.bool)
        slack = torch.as_tensor(o["dag_slack"], device=dev, dtype=torch.float32).clamp(-6.0, 6.0) / 2.0

        def rel(vec, scale, hi=5.0):
            mval = vec.masked_fill(~mask, float("inf")).min()
            if not torch.isfinite(mval):
                return torch.zeros_like(vec)
            return ((vec - mval) / scale).clamp(0.0, hi)

        p_cost_rel = rel(plan_raw[:, 0], 2.0)
        p_lat_rel = rel(plan_raw[:, 1], 1.0)
        e_fin_rel = rel(place[:, 13], 1.0)
        tav_rel = rel(plan_raw[:, 9], 0.1)
        pay_rel = rel(place[:, 14], 0.5)
        rel_feats = torch.stack([p_cost_rel, p_lat_rel, e_fin_rel, tav_rel, pay_rel, slack], dim=-1)
        place_s = place.clone()
        place_s[:, 12] = place_s[:, 12].clamp(-6.0, 6.0) / 3.0
        place_s[:, 13] = place_s[:, 13].clamp(0.0, 10.0) / 3.0
        full = torch.cat([cand, place_s, plan, dag, rel_feats], dim=-1)
        ref_adv = (0.50 * p_cost_rel + 0.50 * e_fin_rel + 0.25 * tav_rel + 0.20 * pay_rel).clamp(0.0, 4.0)
        return full, mask, ref_adv

    def distribution(self, o):
        h_all = self.encode(o)
        h_raw = h_all[o["index"]]
        h = self.node_proj(h_raw)
        full, mask, ref_adv = self._cand_tensor(o, h.device)
        cf = self.cand_proj(full)
        gamma, beta = self.node_film(h_raw).chunk(2, dim=-1)
        cf_mod = cf * (1.0 + 0.5 * torch.tanh(gamma)) + 0.25 * beta
        z = self.score(torch.cat([h.expand(len(cf_mod), -1), cf_mod], dim=-1)).squeeze(-1)
        if self.use_prior:
            alpha = self.prior_max * torch.sigmoid(self.prior_gate(h)).squeeze(-1)
            z = z - alpha * ref_adv
        return Categorical(logits=z.masked_fill(~mask, -torch.inf))

    def v(self, o):
        dev = next(self.parameters()).device
        x_t = torch.as_tensor(o["x"], device=dev, dtype=torch.float32)
        h = self.value_encoder(
            x_t,
            torch.as_tensor(o["edges"], device=dev, dtype=torch.long),
            torch.as_tensor(o.get("edge_data", np.ones(o["edges"].shape[1])), device=dev, dtype=torch.float32),
        )
        active = x_t[:, 8] < 0.75
        ha = h[active] if active.any() else h
        h_mean = ha.mean(0)
        h_max = ha.max(0).values
        r = torch.as_tensor(
            np.concatenate([
                o["resource"] / np.asarray([10., 10., 10., 100., 1., 10., 1., 1.], dtype=np.float32),
                o.get("global_summary", np.zeros(4, dtype=np.float32)),
            ]),
            device=dev,
            dtype=torch.float32,
        )
        return self.value(torch.cat([h_mean, h_max, r], dim=-1)).squeeze()
