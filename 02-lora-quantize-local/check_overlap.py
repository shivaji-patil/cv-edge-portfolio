"""Find test images that show the same scene as a training or validation image.

SIFT keypoints are matched between every test image and every non-test image (plain and mirrored), then RANSAC fits a
rotation + shift + scale. Many consistent matches mean the two crops share pixels. Needs opencv-python-headless.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # one thread per worker process

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common import RES, load_split


def features(args):
    path, flip = args
    cv2.setNumThreads(1)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.flip(img, 1) if flip else img
    kp, d = cv2.SIFT_create(800).detectAndCompute(img, None)
    if d is None or len(kp) < 8:
        return None
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)      # RootSIFT
    return np.float32([k.pt for k in kp]), d


def inliers(a, b):
    if a is None or b is None:
        return 0
    sim = a[1] @ b[1].T
    top = np.argpartition(-sim, 1, axis=1)[:, :2]
    s = np.take_along_axis(sim, top, 1)
    best, second = s.max(1), s.min(1)
    j = top[np.arange(len(top)), s.argmax(1)]
    ok = np.sqrt(np.maximum(0, 2 - 2 * best)) < 0.8 * np.sqrt(np.maximum(0, 2 - 2 * second))
    if ok.sum() < 6:
        return 0
    p, q = a[0][ok], b[0][j[ok]]
    M, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3)
    if M is None:
        return 0
    scale = np.hypot(M[0, 0], M[1, 0])
    if not 0.5 < scale < 2:
        return 0
    m = mask.ravel() > 0
    return len({tuple(x) for x in np.round(q[m]).astype(int)})      # distinct target points only


REF = None


def init(ref):
    global REF
    REF = ref
    cv2.setNumThreads(1)


def nearest(f):
    c = [(max(inliers(f, r) for r in pair), n) for n, pair in REF]
    return max(c)


def main():
    ref_items = [(p, c, s) for s in ("train", "val") for p, c in load_split(s, "official")]
    test = load_split("test", "official")
    with ProcessPoolExecutor(4) as ex:
        plain = list(ex.map(features, [(p, False) for p, _, _ in ref_items]))
        flipped = list(ex.map(features, [(p, True) for p, _, _ in ref_items]))
        tf = list(ex.map(features, [(p, False) for p, _ in test]))
    ref = [(p.name, (a, b)) for (p, _, _), a, b in zip(ref_items, plain, flipped)]
    info = {p.name: (c, s) for p, c, s in ref_items}
    with ProcessPoolExecutor(4, initializer=init, initargs=(ref,)) as ex:
        hits = list(ex.map(nearest, tf, chunksize=4))
    rows = [{"image": p.name, "truth": c, "nearest": n, "nearest_truth": info[n][0], "nearest_split": info[n][1],
             "matches": k} for (p, c), (k, n) in zip(test, hits)]
    Path(RES / "official_split" / "overlap_test.json").write_text(json.dumps(rows, indent=1))
    m = np.array([r["matches"] for r in rows])
    for t in (8, 10, 12, 15, 20, 30, 50):
        print(f">= {t} matches: {(m >= t).sum()} of {len(m)}")


if __name__ == "__main__":
    main()
