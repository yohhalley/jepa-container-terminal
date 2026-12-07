"""Train the stage 1 terminal JEPA on exported frames (E3).

    python -m tjepa2.train --frames data/frames --out runs/e3 [--steps 20000 --batch 64 --device cuda]

Splits runs by seed: seeds above --val-from are held out for evaluate.py. Saves the model, the normalisation and the
training log (loss parts, change-from-now cosine, embedding SD and effective rank: watch these for collapse).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .data import HORIZONS_S, Norm, Windows, load_run, runs_under, sample_visible, zones
from .model import TerminalJEPA, effective_rank, layout_features


def split(paths, val_from):
    tr = [p for p in paths if int(p.name[1:]) < val_from]
    va = [p for p in paths if int(p.name[1:]) >= val_from]
    return tr, va


def to_t(batch, device):
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--out", default="runs/e3")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--sigreg", type=float, default=0.05)
    ap.add_argument("--val-from", type=int, default=16, help="seeds >= this are held out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_paths, va_paths = split(runs_under(a.frames), a.val_from)
    print(f"{len(tr_paths)} training runs, {len(va_paths)} held out (seed >= {a.val_from})")
    runs = [load_run(p) for p in tr_paths]
    norm = Norm(runs)
    win = Windows(runs, norm)
    meta = runs[0].meta
    zl = zones(meta)
    dims = {"block": runs[0].block.shape[-1], "berth": runs[0].berth.shape[-1], "ctx": runs[0].ctx.shape[-1]}
    model = TerminalJEPA(dims, layout_features(meta), len(HORIZONS_S), d=a.d, depth=a.depth).to(a.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.05)
    warm = min(1000, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    amp = a.device.startswith("cuda")
    print(f"{len(win)} windows, {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M parameters, device {a.device}")
    log = []
    t0 = time.time()
    for step in range(a.steps):
        ids = rng.integers(0, len(win), a.batch)
        x = to_t(win.get(ids), a.device)
        vis = torch.from_numpy(sample_visible(a.batch, zl, rng)).to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, info = model.loss(x, vis, a.sigreg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.ema(0.996 + (1 - 0.996) * step / a.steps)  # momentum 0.996 -> 1, as in I-JEPA
        if step % 100 == 0 or step == a.steps - 1:
            with torch.no_grad():
                z = model.embed_now(x).flatten(0, 1)
                info["eff_rank"] = effective_rank(z)
            info.update(step=step, lr=sched.get_last_lr()[0], s=round(time.time() - t0))
            log.append(info)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()), flush=True)
    torch.save({"model": model.state_dict(), "dims": dims, "args": vars(a)}, out / "model.pt")
    pickle.dump(norm, open(out / "norm.pkl", "wb"))
    json.dump({"args": vars(a), "log": log, "train_runs": [str(p) for p in tr_paths], "val_runs": [str(p) for p in va_paths]}, open(out / "train.json", "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
