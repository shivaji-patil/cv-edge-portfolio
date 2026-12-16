"""Group SSDD images that show the same scene, and cut a train/val/test split that keeps each group on one side.

Two images are linked if SIFT matches agree on one rotation + shift + scale AND, once aligned, the shared pixels
correlate. Linked images are then joined into groups (connected components). Needs opencv-python-headless.
Writes results/scene_links.json.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # one thread per worker process; must come before numpy

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from check_overlap import features
from common import HERE, RES, load_split

MIN_MATCHES, MIN_CORR, MIN_SHARED = 6, 0.5, 0.1
PATHS, PLAIN, FLIP = None, None, None


def init(paths, plain, flip):
    global PATHS, PLAIN, FLIP
    PATHS, PLAIN, FLIP = paths, plain, flip
    cv2.setNumThreads(1)


def align(a, b):
    """Number of consistent matches and the transform taking image a onto image b."""
    if a is None or b is None:
        return 0, None
    sim = a[1] @ b[1].T
    top = np.argpartition(-sim, 1, axis=1)[:, :2]
    s = np.take_along_axis(sim, top, 1)
    j = top[np.arange(len(top)), s.argmax(1)]
    ok = np.sqrt(np.maximum(0, 2 - 2 * s.max(1))) < 0.8 * np.sqrt(np.maximum(0, 2 - 2 * s.min(1)))
    if ok.sum() < MIN_MATCHES:
        return 0, None
    p, q = a[0][ok], b[0][j[ok]]
    M, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3)
    if M is None or not 0.5 < np.hypot(M[0, 0], M[1, 0]) < 2:
        return 0, None
    return len({tuple(x) for x in np.round(q[mask.ravel() > 0]).astype(int)}), M


def links_of(i):
    out = []
    img = cv2.imread(str(PATHS[i]), cv2.IMREAD_GRAYSCALE)
    for j in range(i + 1, len(PATHS)):
        n, M, f = max(((*align(PLAIN[i], g[j]), k) for k, g in enumerate((PLAIN, FLIP))), key=lambda t: t[0])
        if n < MIN_MATCHES:
            continue
        other = cv2.imread(str(PATHS[j]), cv2.IMREAD_GRAYSCALE)
        other = cv2.flip(other, 1) if f else other
        size = (other.shape[1], other.shape[0])
        mask = cv2.warpAffine(np.full_like(img, 255), M, size) > 250
        shared = float(mask.sum() / min(img.size, other.size))
        if shared < MIN_SHARED:
            continue
        x, y = cv2.warpAffine(img, M, size)[mask].astype(float), other[mask].astype(float)
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
        if corr >= MIN_CORR:
            out.append((PATHS[i].name, PATHS[j].name, n, round(corr, 3), round(shared, 3)))
    return out


def main():
    items = [x for s in ("train", "val", "test") for x in load_split(s, "official")]
    items.sort(key=lambda x: x[0].name)
    paths, count = [p for p, _ in items], {p.name: c for p, c in items}
    with ProcessPoolExecutor(4) as ex:
        plain = list(ex.map(features, [(p, False) for p in paths]))
        flip = list(ex.map(features, [(p, True) for p in paths]))
    with ProcessPoolExecutor(4, initializer=init, initargs=(paths, plain, flip)) as ex:
        links = [e for r in ex.map(links_of, range(len(paths)), chunksize=4) for e in r]
    RES.mkdir(exist_ok=True)
    (RES / "scene_links.json").write_text(json.dumps({"fields": ["a", "b", "matches", "pixel_corr", "shared_area"],
                                                      "links": links}))
    print(len(paths), "images", len(links), "links")
    for mm, mc in ((6, .5), (8, .6), (10, .7), (15, .8)):
        root = {n: n for n in count}

        def find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x
        for a, b, n, c, _ in links:
            if n >= mm and c >= mc:
                root[find(a)] = find(b)
        g = {}
        for n in count:
            g.setdefault(find(n), []).append(n)
        sz = sorted((len(v) for v in g.values()), reverse=True)
        print(f"matches>={mm} corr>={mc}: {len(sz)} groups, largest {sz[:12]}, singles {sz.count(1)}")


if __name__ == "__main__":
    main()
