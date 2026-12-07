"""Tubelet tokens from exported frames (scripts/export-frames.ts), for the stage 1 JEPA (experiment E3).

A token is one place over one tubelet of TUBELET_S seconds: each of the 46 yard blocks, each of the 4 berths, and one
context token for the whole terminal. Its features are the mean and the last value of that place's frame features
over the tubelet. A training window is P past tubelets plus the tubelets one shift and one day ahead.

Only frames are read here as inputs. labels/ (the answer key and KPI targets) is read by evaluate.py for probes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TUBELET_S = 15 * 60
P = 8  # past tubelets: 2 h of context
HORIZONS_S = {"shift": 6 * 3600, "day": 24 * 3600}
N_BLOCK, N_BERTH = 46, 4
N_ENT = N_BLOCK + N_BERTH + 1  # + context token
TYPE = np.array([0] * N_BLOCK + [1] * N_BERTH + [2])


@dataclass
class Run:
    name: str
    block: np.ndarray  # [U, 46, 2*Fb]  U tubelets
    berth: np.ndarray  # [U, 4, 2*Fq]
    ctx: np.ndarray  # [U, 1, 2*Fc]
    t0: np.ndarray  # [U] tubelet start (s)
    meta: dict
    run_dir: Path


def _tubelets(x: np.ndarray, k: int) -> np.ndarray:
    u = x.shape[0] // k
    x = np.asarray(x[: u * k], dtype=np.float32).reshape(u, k, *x.shape[1:])
    return np.concatenate([x.mean(1), x[:, -1]], axis=-1)


def load_run(run_dir: str | Path) -> Run:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "frames" / "meta.json").read_text())
    T = meta["frames"]
    step = meta["stepS"]
    k = TUBELET_S // step
    rd = lambda f, dt: np.fromfile(run_dir / "frames" / f, dtype=dt).reshape(meta["shapes"][f])  # noqa: E731
    block = _tubelets(rd("block.f32", "<f4"), k)
    berth = _tubelets(rd("berth.f32", "<f4"), k)
    ctx = _tubelets(rd("context.f32", "<f4")[:, None, :], k)
    t = np.fromfile(run_dir / "frames" / "t.i32", dtype="<i4")[: (T // k) * k : k]
    return Run(f"{meta['scenario']}/s{meta['seed']}", block, berth, ctx, t, meta, run_dir)


def runs_under(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p.parent.parent for p in root.glob("*/s*/frames/meta.json"))


class Norm:
    """Per-feature mean and std over training runs, per token type."""

    def __init__(self, runs: list[Run]):
        self.stats = {}
        for name in ("block", "berth", "ctx"):
            x = np.concatenate([getattr(r, name).reshape(-1, getattr(r, name).shape[-1]) for r in runs])
            self.stats[name] = (x.mean(0), x.std(0) + 1e-3)

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        m, s = self.stats[name]
        return (x - m) / s


class Windows:
    """Sampled windows: past tubelets [P] and future tubelets at each horizon. Returns per-type arrays."""

    def __init__(self, runs: list[Run], norm: Norm, warmup_s: int = 86400):
        self.runs = runs
        self.norm = norm
        self.fut = [h // TUBELET_S for h in HORIZONS_S.values()]
        self.index = []
        for ri, r in enumerate(runs):
            U = len(r.t0)
            for u in range(P - 1, U - max(self.fut)):
                if r.t0[u] >= warmup_s:
                    self.index.append((ri, u))
        self.cache = [
            {n: norm(n, getattr(r, n)).astype(np.float32) for n in ("block", "berth", "ctx")} for r in runs
        ]

    def __len__(self):
        return len(self.index)

    def get(self, ids: np.ndarray):
        """-> dict of block [B, P+H, 46, Fb], berth [B, P+H, 4, Fq], ctx [B, P+H, 1, Fc] (time-major: past then horizons)."""
        out = {n: [] for n in ("block", "berth", "ctx")}
        for i in ids:
            ri, u = self.index[i]
            steps = list(range(u - P + 1, u + 1)) + [u + f for f in self.fut]
            for n in out:
                out[n].append(self.cache[ri][n][steps])
        return {n: np.stack(v) for n, v in out.items()}


def zones(meta: dict) -> list[list[int]]:
    """Places that go dark together: each yard row, each yard section (column), each berth, all berths, the context."""
    rows, cols = {}, {}
    for i, b in enumerate(meta["blocks"]):
        rows.setdefault(b["row"], []).append(i)
        cols.setdefault(b["col"], []).append(i)
    berths = [[N_BLOCK + j] for j in range(N_BERTH)]
    return list(rows.values()) + list(cols.values()) + berths + [[N_BLOCK + j for j in range(N_BERTH)], [N_ENT - 1]]


def sample_visible(B: int, zone_list: list[list[int]], rng: np.random.Generator) -> np.ndarray:
    """Tube masks: [B, N_ENT] True = visible in every past tubelet. Each sample hides one or two zones, or a random
    20-50% of places. The same places stay hidden for the whole window, so they cannot be copied from a neighbour frame."""
    vis = np.ones((B, N_ENT), bool)
    for i in range(B):
        if rng.random() < 0.7:
            for z in rng.choice(len(zone_list), size=rng.integers(1, 3), replace=False):
                vis[i, zone_list[z]] = False
        else:
            vis[i, rng.random(N_ENT) < rng.uniform(0.2, 0.5)] = False
        if vis[i].all():
            vis[i, rng.integers(N_ENT)] = False
    return vis
