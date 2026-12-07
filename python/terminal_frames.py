"""Load frames written by scripts/export-frames.ts (numpy only, memory-mapped).

    from terminal_frames import load_run, runs
    for d in runs("data/frames"):
        r = load_run(d)
        r["block"].shape   # (T, 46, F_block)
        r["meta"]["features"]["block"]
        r["labels"]["alarms"][:3]   # answer key and targets: grade probes with it, never train the JEPA on it

`tubelets(x, k)` groups frames into tubelets of k frames (mean over time), the token layout of note 17.70.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DTYPES = {"i32": "<i4", "f32": "<f4", "u8": "u1", "i16": "<i2"}


def runs(root: str | Path):
    """Run directories under root, from its index.json."""
    root = Path(root)
    index = json.loads((root / "index.json").read_text())
    return [Path(r["dir"]) if Path(r["dir"]).is_absolute() else root / r["scenario"] / f"s{r['seed']}" for r in index["runs"]]


def load_run(run_dir: str | Path, labels: bool = True) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "frames" / "meta.json").read_text())
    out: dict = {"meta": meta}
    for name, shape in meta["shapes"].items():
        stem, ext = name.rsplit(".", 1)
        out[stem] = np.memmap(run_dir / "frames" / name, dtype=DTYPES[ext], mode="r", shape=tuple(shape))
    if labels:
        out["labels"] = json.loads((run_dir / "labels" / "labels.json").read_text())
    return out


def tubelets(x: np.ndarray, k: int) -> np.ndarray:
    """(T, ...) -> (T // k, ...): the mean of each run of k frames."""
    t = (x.shape[0] // k) * k
    return np.asarray(x[:t], dtype=np.float32).reshape(t // k, k, *x.shape[1:]).mean(axis=1)


def alarm_active(labels: dict, times: np.ndarray, kinds: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """(T, kinds) count of alarms of each kind active at each frame time, from the labels (targets only)."""
    kinds = kinds or sorted({a["kind"] for a in labels["alarms"]})
    y = np.zeros((len(times), len(kinds)), dtype=np.float32)
    end = float(labels["end"])
    for a in labels["alarms"]:
        k = kinds.index(a["kind"]) if a["kind"] in kinds else None
        if k is None:
            continue
        until = a["until"] if a["until"] is not None else end
        y[(times >= a["at"]) & (times < until), k] += 1
    return y, kinds


if __name__ == "__main__":
    import sys

    for d in runs(sys.argv[1] if len(sys.argv) > 1 else "data/frames"):
        r = load_run(d)
        y, kinds = alarm_active(r["labels"], r["t"])
        print(d, {k: v.shape for k, v in r.items() if hasattr(v, "shape")}, dict(zip(kinds, y.mean(0).round(2))))
