"""Cut SSDD into train/val/test with no detected overlap between splits. Run scene_groups.py first.

Neighbouring crops of one radar image that share no pixels cannot be linked this way, so they may still be divided.

Rules, fixed before any model was trained on this split:
- every link in scene_links.json joins two images into one group, and a group is never divided;
- groups larger than 5% of the data go to train, so that no single scene dominates the test set;
- the rest are dealt at random to test (20%), val (10%) and train. Of 2,000 seeded deals, keep the one whose test and
  val sets come closest to the target sizes and to the overall mix of 1, 2-3 and 4+ ship images.
"""
import json
import random

from common import HERE, RES, load_split

BINS = [(1, 1), (2, 3), (4, 999)]


def bins(names, count):
    return [sum(lo <= count[n] <= hi for n in names) for lo, hi in BINS]


def main():
    count = {p.name: c for s in ("train", "val", "test") for p, c in load_split(s, "official")}
    root = {n: n for n in count}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    links = json.loads((RES / "scene_links.json").read_text())["links"]
    for a, b, *_ in links:
        root[find(a)] = find(b)
    groups = {}
    for n in sorted(count):
        groups.setdefault(find(n), []).append(n)
    groups = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    total, mix = len(count), bins(count, count)
    small = [g for g in groups if len(g) <= 0.05 * total]
    big = [n for g in groups if len(g) > 0.05 * total for n in g]

    def deal(seed):
        order = small[:]
        random.Random(seed).shuffle(order)
        out = {"test": [], "val": [], "train": list(big)}
        for g in order:
            where = next((s for s, f in (("test", .20), ("val", .10)) if len(out[s]) + len(g) <= f * total), "train")
            out[where] += g
        cost = sum(abs(k - f * m) / (f * m) for s, f in (("test", .20), ("val", .10)) for k, m in
                   zip(bins(out[s], count), mix))
        return cost, seed, out

    cost, seed, out = min((deal(s) for s in range(2000)), key=lambda t: t[:2])
    out = {s: sorted(out[s]) for s in ("train", "val", "test")}
    where = {n: s for s, v in out.items() for n in v}
    assert len(where) == total and all(where[a] == where[b] for a, b, *_ in links), "a scene is split"
    (HERE / "splits").mkdir(exist_ok=True)
    (HERE / "splits" / "scene.json").write_text(json.dumps(out, indent=0))
    print(f"{len(groups)} groups, largest {[len(g) for g in groups[:8]]}; {len(big)} images in oversized groups; seed {seed}")
    for s, v in out.items():
        print(s, len(v), "images", sum(any(n in set(v) for n in g) for g in groups), "scenes; 1 / 2-3 / 4+ ships:",
              bins(v, count))


if __name__ == "__main__":
    main()
