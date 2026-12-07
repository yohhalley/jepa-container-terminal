"""E3: does the frozen JEPA forecast the next shift and day better than simple baselines?

    python -m tjepa2.evaluate --frames data/frames --model runs/e3 [--noise docs/noise-floor-fork.json]

For each window (every 30 min of every run after warm-up), linear probes read KPIs over the next shift and the next
day from: the trained encoder, the same network untrained, and the frame features themselves; plus persistence (the
KPI over the previous window of the same length). Probes are fitted on training runs and scored on held-out seeds
(R^2). With --noise, R^2 is also shown as skill = R^2 / R2max, R2max from the fork noise floor (what is knowable).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from .data import HORIZONS_S, N_BERTH, N_BLOCK, P, TUBELET_S, Windows, load_run
from .model import TerminalJEPA, layout_features

KPIS = ["moves", "truck_wait_h", "qc_wait_h", "vessel_overrun_h", "rolled_boxes"]


def kpi_targets(run, u: int, h: int) -> dict:
    meta = run.meta
    step = meta["stepS"]
    lab = json.loads((run.run_dir / "labels" / "labels.json").read_text()) if not hasattr(run, "_lab") else run._lab
    run._lab = lab
    k = np.fromfile(run.run_dir / "labels" / "kpi.f32", dtype="<f4").reshape(meta["frames"], 4) if not hasattr(run, "_kpi") else run._kpi
    run._kpi = k
    t = int(run.t0[u]) + TUBELET_S
    f0, f1 = t // step, min((t + h) // step, len(k) - 1)
    over = 0.0
    for v in lab["visits"]:
        d, b = v["departedAt"], v["berthedAt"]
        if d is not None and b is not None and t <= d < t + h:
            over += max(0.0, d - (b + v["scheduledDeparture"] - v["scheduledArrival"])) / 3600
    return {
        "moves": float(k[f1, 0] - k[f0, 0]),
        "truck_wait_h": float(k[f0:f1, 2].sum() * step / 3600),
        "qc_wait_h": float(k[f0:f1, 3].sum() * step / 3600),
        "vessel_overrun_h": over,
        "rolled_boxes": float(k[f1, 1] - k[f0, 1]),
    }


def pool(e: np.ndarray) -> np.ndarray:
    """[B, N_ENT, d] -> [B, 7d]: block mean and max, the 4 berths, the context token."""
    b = e[:, :N_BLOCK]
    return np.concatenate([b.mean(1), b.max(1), e[:, N_BLOCK : N_BLOCK + N_BERTH].reshape(len(e), -1), e[:, -1]], 1)


def ridge_fit(X, y, alphas=(0.1, 1, 10, 100, 1000)):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    ym = y.mean()
    n = len(Z)
    cut = int(n * 0.8)
    best = None
    for a in alphas:  # choose alpha on the last 20% of the training windows
        w = np.linalg.solve(Z[:cut].T @ Z[:cut] + a * np.eye(Z.shape[1]), Z[:cut].T @ (y[:cut] - ym))
        err = ((Z[cut:] @ w + ym - y[cut:]) ** 2).mean()
        if best is None or err < best[0]:
            best = (err, a)
    w = np.linalg.solve(Z.T @ Z + best[1] * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def collect(paths, norm, models, device, every=2):
    runs = [load_run(p) for p in paths]
    win = Windows(runs, norm)
    sel = np.arange(0, len(win), every)
    feats = {k: [] for k in list(models) + ["frames"]}
    targets = {h: {k: [] for k in KPIS} for h in HORIZONS_S}
    persist = {h: {k: [] for k in KPIS} for h in HORIZONS_S}
    for i in range(0, len(sel), 256):
        ids = sel[i : i + 256]
        batch = win.get(ids)
        x = {k: torch.from_numpy(v).to(device) for k, v in batch.items()}
        for name, m in models.items():
            feats[name].append(pool(m.embed_now(x).float().cpu().numpy()))
        b = batch["block"][:, P - 1]
        feats["frames"].append(np.concatenate([b.mean(1), b.max(1), batch["berth"][:, P - 1].reshape(len(ids), -1), batch["ctx"][:, P - 1, 0]], 1))
        for j in ids:
            ri, u = win.index[j]
            for hn, h in HORIZONS_S.items():
                y = kpi_targets(runs[ri], u, h)
                back = h // TUBELET_S
                yp = kpi_targets(runs[ri], max(0, u - back), min(h, int(runs[ri].t0[u]) + TUBELET_S))  # the previous window
                for k in KPIS:
                    targets[hn][k].append(y[k])
                    persist[hn][k].append(yp[k])
    return {k: np.concatenate(v) for k, v in feats.items()}, {h: {k: np.array(v) for k, v in d.items()} for h, d in targets.items()}, {h: {k: np.array(v) for k, v in d.items()} for h, d in persist.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--model", default="runs/e3")
    ap.add_argument("--noise", default=None, help="docs/noise-floor-fork.json for skill = R2 / R2max")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    md = Path(a.model)
    ck = torch.load(md / "model.pt", map_location=a.device, weights_only=False)
    tr = json.loads((md / "train.json").read_text())
    norm = pickle.load(open(md / "norm.pkl", "rb"))
    meta = load_run(tr["train_runs"][0]).meta
    args = ck["args"]
    trained = TerminalJEPA(ck["dims"], layout_features(meta), len(HORIZONS_S), d=args["d"], depth=args["depth"]).to(a.device).eval()
    trained.load_state_dict(ck["model"])
    torch.manual_seed(123)
    untrained = TerminalJEPA(ck["dims"], layout_features(meta), len(HORIZONS_S), d=args["d"], depth=args["depth"]).to(a.device).eval()
    models = {"jepa": trained, "untrained": untrained}
    Xtr, Ytr, _ = collect(tr["train_runs"], norm, models, a.device, every=4)
    Xva, Yva, Pva = collect(tr["val_runs"], norm, models, a.device, every=2)
    ceiling = {}
    if a.noise:
        nf = json.loads(Path(a.noise).read_text())
        for h in HORIZONS_S:
            for k in KPIS:
                vals = [nf["scenarios"][s][h][k]["r2max"] for s in nf["scenarios"] if k in nf["scenarios"][s][h]]
                ceiling[(h, k)] = float(np.mean(vals)) if vals else None
    rows = []
    for h in HORIZONS_S:
        for k in KPIS:
            row = {"horizon": h, "kpi": k, "persistence": float(r2(Yva[h][k], Pva[h][k]))}
            for name in Xtr:
                f = ridge_fit(Xtr[name], Ytr[h][k])
                row[name] = float(r2(Yva[h][k], f(Xva[name])))
            row["r2max"] = ceiling.get((h, k))
            rows.append(row)
    cols = ["persistence", "frames", "untrained", "jepa"]
    print("| Horizon | KPI | " + " | ".join(cols) + " | R2 max | JEPA skill |")
    print("|---|---|" + "---|" * (len(cols) + 2))
    for r in rows:
        sk = f"{r['jepa'] / r['r2max']:.2f}" if r["r2max"] else "-"
        print(f"| {r['horizon']} | {r['kpi']} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + f" | {r['r2max'] if r['r2max'] is None else round(r['r2max'], 2)} | {sk} |")
    json.dump(rows, open(md / "e3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
