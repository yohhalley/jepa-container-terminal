"""Stage 1 terminal JEPA (E3): tube-masked tubelet tokens, EMA target, change-from-now future target, SIGReg.

Tokens: 46 yard blocks + 4 berths + 1 context token, over P past tubelets (2 h) plus one slot per horizon (1 shift,
1 day). The context encoder sees the past with some places hidden for the whole window (tube masks). The predictor
gets the context embeddings plus a mask token for every hidden past place and every future slot, and predicts:
  hidden past:  the target encoder's embedding of that place
  future slot:  the CHANGE of that place's target embedding from the last past tubelet (v1 lost to "nothing changes")
The target encoder is an EMA copy that sees everything (past and future) and gets no gradient (stop-gradient).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import N_BERTH, N_BLOCK, N_ENT, P, TYPE


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp)), nn.GELU(), nn.Linear(int(d * mlp), d))

    def forward(self, x, pad=None):
        h = self.n1(x)
        x = x + self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class Positions(nn.Module):
    """Place id + type + layout position (x, y, row, column) + time slot (P past slots, then one per horizon)."""

    def __init__(self, d, n_slots, layout: np.ndarray):
        super().__init__()
        self.ent = nn.Embedding(N_ENT, d)
        self.typ = nn.Embedding(3, d)
        self.slot = nn.Embedding(n_slots, d)
        self.register_buffer("types", torch.tensor(TYPE))
        self.register_buffer("layout", torch.tensor(layout, dtype=torch.float32))
        self.geo = nn.Linear(layout.shape[1], d)
        for e in (self.ent, self.slot):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, slots: int):
        place = self.ent.weight + self.typ(self.types) + self.geo(self.layout)  # [N, d]
        return place[None] + self.slot.weight[:slots, None]  # [S, N, d]


def layout_features(meta: dict) -> np.ndarray:
    """[N_ENT, 4] normalised x, y, row, column for each place (berths on the quay line, context at the centre)."""
    b = meta["bounds"]
    w, h = b["x1"] - b["x0"], b["y1"] - b["y0"]
    rows = [[(x["x"] - b["x0"]) / w, (x["y"] - b["y0"]) / h, x["row"] / 8, x["col"] / 6] for x in meta["blocks"]]
    rows += [[((x["x0"] + x["x1"]) / 2 - b["x0"]) / w, (0 - b["y0"]) / h, -1 / 8, 0] for x in meta["berths"]]
    rows += [[0.5, 0.5, 0, 0]]
    return np.array(rows, dtype=np.float32)


class Embed(nn.Module):
    def __init__(self, dims: dict, d: int):
        super().__init__()
        self.proj = nn.ModuleDict({n: nn.Linear(k, d) for n, k in dims.items()})

    def forward(self, x: dict) -> torch.Tensor:
        """x: block [B,S,46,Fb], berth [B,S,4,Fq], ctx [B,S,1,Fc] -> [B, S, N_ENT, d]"""
        return torch.cat([self.proj["block"](x["block"]), self.proj["berth"](x["berth"]), self.proj["ctx"](x["ctx"])], 2)


class Encoder(nn.Module):
    def __init__(self, dims, layout, n_slots, d=192, depth=6, heads=6):
        super().__init__()
        self.embed = Embed(dims, d)
        self.pos = Positions(d, n_slots, layout)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.d = d

    def forward(self, x: dict, slots: int, hidden: torch.Tensor | None = None):
        """-> [B, slots*N_ENT, d]; hidden [B, slots*N_ENT] True = not shown (attention ignores it)."""
        h = self.embed({k: v[:, :slots] for k, v in x.items()}) + self.pos(slots)[None]
        h = h.flatten(1, 2)
        if hidden is not None:
            h = h.masked_fill(hidden[..., None], 0.0)
        for blk in self.blocks:
            h = blk(h, hidden)
        return self.norm(h)


class Predictor(nn.Module):
    def __init__(self, layout, n_slots, d=192, dp=128, depth=4, heads=4):
        super().__init__()
        self.inp = nn.Linear(d, dp)
        self.mask = nn.Parameter(torch.zeros(dp))
        self.pos = Positions(dp, n_slots, layout)
        self.blocks = nn.ModuleList([Block(dp, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dp)
        self.out = nn.Linear(dp, d)
        self.n_slots = n_slots
        nn.init.normal_(self.mask, std=0.02)

    def forward(self, ctx, visible_past):
        """ctx [B, P*N, d], visible_past [B, P*N] -> predictions for all n_slots*N tokens [B, S*N, d]"""
        B = ctx.shape[0]
        L = self.n_slots * N_ENT
        h = self.mask.expand(B, L, -1).clone()
        h[:, : P * N_ENT] = torch.where(visible_past[..., None], self.inp(ctx), self.mask.expand(B, P * N_ENT, -1))
        h = h + self.pos(self.n_slots).flatten(0, 1)[None]
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.norm(h))


def sigreg(z: torch.Tensor, n_dirs: int = 64, n_t: int = 17) -> torch.Tensor:
    """SIGReg (LeJEPA): Epps-Pulley distance between the empirical characteristic function of random 1-D
    projections of z and that of N(0, 1), averaged over directions. z [n, d]."""
    d = z.shape[1]
    u = torch.randn(d, n_dirs, device=z.device)
    u = u / u.norm(dim=0, keepdim=True)
    p = z.float() @ u  # [n, M]
    t = torch.linspace(-3, 3, n_t, device=z.device)
    tp = p[..., None] * t  # [n, M, T]
    ecf_re, ecf_im = tp.cos().mean(0), tp.sin().mean(0)  # [M, T]
    target = torch.exp(-0.5 * t**2)
    w = torch.exp(-0.5 * t**2)
    return (((ecf_re - target) ** 2 + ecf_im**2) * w).mean()


class TerminalJEPA(nn.Module):
    def __init__(self, dims: dict, layout: np.ndarray, n_horizons: int = 2, d=192, depth=6, pred_depth=4, heads=6):
        super().__init__()
        if d % heads:
            heads = next(h for h in (8, 6, 4, 2, 1) if d % h == 0)
        self.n_slots = P + n_horizons
        self.context = Encoder(dims, layout, self.n_slots, d, depth, heads)
        self.target = copy.deepcopy(self.context)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(layout, self.n_slots, d, 128, pred_depth, 4)
        self.d = d

    @torch.no_grad()
    def ema(self, m: float):
        for pc, pt in zip(self.context.parameters(), self.target.parameters()):
            pt.mul_(m).add_(pc.detach(), alpha=1 - m)

    def loss(self, x: dict, visible: torch.Tensor, lam: float = 0.05):
        """x: per-type tensors [B, P+H, N, F]; visible [B, N_ENT] (tube mask: same places hidden in every past slot)."""
        B, N, S = visible.shape[0], N_ENT, self.n_slots
        with torch.no_grad():  # stop-gradient: the answer is fixed for this step
            tgt = F.layer_norm(self.target(x, S), (self.d,)).reshape(B, S, N, self.d)
            now = tgt[:, P - 1 : P]
            fut = tgt[:, P:] - now  # change from now
        vis_past = visible[:, None, :].expand(B, P, N).reshape(B, P * N)
        ctx = self.context(x, P, hidden=~vis_past)
        pred = self.predictor(ctx, vis_past).reshape(B, S, N, self.d)
        hid = ~visible[:, None, :].expand(B, P, N)
        e_past = F.smooth_l1_loss(pred[:, :P], tgt[:, :P], reduction="none").mean(-1)
        l_past = (e_past * hid).sum() / hid.sum().clamp(min=1)
        l_fut = F.smooth_l1_loss(pred[:, P:], fut, reduction="none").mean()
        z = ctx[vis_past]
        z = z[torch.randperm(z.shape[0], device=z.device)[:4096]]
        reg = sigreg(z)
        loss = l_past + l_fut + lam * reg
        with torch.no_grad():
            # change-from-now test (E3): does the predicted change point the same way as the real change?
            cos = F.cosine_similarity(pred[:, P:].flatten(0, 2), fut.flatten(0, 2), dim=-1).mean()
            std = z.std(0).mean()
        return loss, {"loss": loss.item(), "past": l_past.item(), "future": l_fut.item(), "sigreg": reg.item(), "cos_change": cos.item(), "z_std": std.item()}

    @torch.no_grad()
    def embed_now(self, x: dict) -> torch.Tensor:
        """Frozen readout for probes: context embeddings of the full past, mean over the P slots -> [B, N_ENT, d]."""
        ctx = self.context(x, P)
        return ctx.reshape(ctx.shape[0], P, N_ENT, self.d).mean(1)


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of normalised singular values): a collapse shows as a rank near 1."""
    s = torch.linalg.svdvals(z.float() - z.float().mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))
