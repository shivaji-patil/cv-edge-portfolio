"""Shared pieces: SSDD splits, the prompt, answer parsing and scoring."""
import json
import os
import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "SSDD" / "data"
OUT = HERE / "outputs"     # adapters, merged model, GGUF files (not committed)
RES = HERE / "results"     # metrics and figures (committed)
BASE_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
PROMPT = "How many ships are in this SAR image? Answer with a number only."


def count_ships(label_file: Path) -> int:
    """SSDD labels are YOLO text files, one box per line. A missing file means no ships."""
    if not label_file.exists():
        return 0
    return sum(1 for line in label_file.read_text().splitlines() if line.strip())


def load_split(split: str, scheme: str = None) -> list:
    """Return [(image_path, ship_count)] for 'train', 'val' or 'test'.

    scheme 'scene' (default): splits/scene.json, with no detected overlap between splits (see make_scene_split.py).
    scheme 'official': SSDD's own train/test split, which leaks scenes; 'val' is a seeded 10% cut of its train part.
    """
    scheme = scheme or os.environ.get("SSDD_SPLIT", "scene")
    folders = [DATA / "images" / s for s in ("train", "test")]
    every = {p.name: (p, count_ships(DATA / "labels" / f.name / (p.stem + ".txt")))
             for f in folders for p in sorted(f.glob("*.jpg"))}
    if scheme == "scene":
        names = json.loads((HERE / "splits" / "scene.json").read_text())[split]
        return [every[n] for n in names]
    if scheme != "official":
        raise ValueError(scheme)
    items = [v for v in every.values() if v[0].parent.name == ("test" if split == "test" else "train")]
    if split == "test":
        return items
    random.Random(0).shuffle(items)
    n_val = len(items) // 10
    return items[:n_val] if split == "val" else items[n_val:]


def parse_count(text: str):
    """First integer in the model's answer, or None if there is none."""
    m = re.search(r"\d+", text)
    return int(m.group()) if m else None


def score(truth: list, pred: list) -> dict:
    """Exact-count accuracy, within-one accuracy and mean absolute error. Unparsed answers count as wrong."""
    t = np.array(truth)
    ok = np.array([p is not None for p in pred])
    p = np.array([q if q is not None else -100 for q in pred])
    err = np.abs(p - t)
    out = {"n": len(t), "exact_pct": float(100 * (err == 0).mean()), "within1_pct": float(100 * (err <= 1).mean()),
           "mae": float(np.where(ok, err, np.abs(t)).mean()), "unparsed": int((~ok).sum())}
    for name, lo, hi in (("1 ship", 1, 1), ("2-3 ships", 2, 3), ("4+ ships", 4, 999)):
        m = (t >= lo) & (t <= hi)
        out[f"exact_pct_{name}"] = float(100 * (err[m] == 0).mean()) if m.any() else None
    return out


def baselines(train: list, test: list) -> dict:
    """What you get with no image at all: always answer the most common count, or the rounded mean."""
    counts = [c for _, c in train]
    mode = max(set(counts), key=counts.count)
    mean = int(round(float(np.mean(counts))))
    truth = [c for _, c in test]
    return {f"always_{mode}": score(truth, [mode] * len(truth)), f"always_{mean}_mean": score(truth, [mean] * len(truth))}


def save(name: str, obj):
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2))
