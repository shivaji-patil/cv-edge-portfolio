"""Summarise the scene-split test results. The comparisons were chosen before any test score existed, except where noted.

- 95% intervals resample whole scenes, not images, because images of one scene are not independent.
- The headline numbers drop every test image flagged by check_split.py (added after the first scores were seen: the
  grouping had missed some overlaps, and the flagged images were easier, so this lowers the score).
- 'file neighbour' checks the weak point of the split: test images next to a train/val image in file order may be
  non-overlapping crops of the same radar image.
"""
import json

import numpy as np

from common import HERE, RES, score

split = json.loads((HERE / "splits" / "scene.json").read_text())
where = {n: s for s, v in split.items() for n in v}
root = {n: n for n in where}


def find(x):
    while root[x] != x:
        root[x] = root[root[x]]
        x = root[x]
    return x


for a, b, *_ in json.loads((RES / "scene_links.json").read_text())["links"]:
    root[find(a)] = find(b)
order = sorted(where)
near = {n for i, n in enumerate(order) if where[n] == "test"
        and any(0 <= k < len(order) and where[order[k]] != "test" for k in (i - 1, i + 1))}


def rows(name):
    return json.loads((RES / f"{name}_test.json").read_text())["rows"]


def right(rs):
    return {r["image"]: float(r["pred"] == r["truth"]) for r in rs}


def interval(values):
    """Scene bootstrap of the mean of {image: value}."""
    g = {}
    for n, v in values.items():
        g.setdefault(find(n), []).append(v)
    s, k = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
    i = np.random.default_rng(0).integers(0, len(s), (10000, len(s)))
    return [round(100 * float(q), 1) for q in np.percentile(s[i].sum(1) / k[i].sum(1), [2.5, 97.5])]


def pct(v):
    return round(100 * float(np.mean(list(v))), 1)


flagged = {h[0] for h in json.loads((RES / "split_check.json").read_text()) if h[1] == "test"}
clean = set(split["test"]) - flagged


def summary(keep):
    keep = sorted(keep)
    tuned, base = right(rows("lora_scene")), right(rows("base"))
    one = {r["image"]: float(r["truth"] == 1) for r in rows("lora_scene")}
    out = {"n": len(keep), "scenes": len({find(n) for n in keep})}
    for name, v in (("tuned", tuned), ("base", base), ("always_1", one)):
        out[name] = {"exact_pct": pct(v[n] for n in keep), "ci95": interval({n: v[n] for n in keep})}
    for name, v in (("tuned_minus_always_1", one), ("tuned_minus_base", base)):
        d = {n: tuned[n] - v[n] for n in keep}
        out[name] = {"points": pct(d.values()), "ci95": interval(d)}
    return out


def table(keep):
    """Full metrics of every results file on the kept images."""
    ref = {r["image"]: r["pred"] for r in rows("lora_scene")}
    truth = [r["truth"] for r in rows("base") if r["image"] in keep]
    out = {"always_1": score(truth, [1] * len(truth))}
    for f in sorted(RES.glob("*_test.json")):
        if f.name == "baselines_test.json":
            continue
        d = json.loads(f.read_text())
        rs = [r for r in d["rows"] if r["image"] in keep]
        m = score([r["truth"] for r in rs], [r["pred"] for r in rs])
        m["images_differing_from_pytorch"] = sum(r["pred"] != ref[r["image"]] for r in rs) if "lora" in f.name else None
        m.update({k: d["metrics"].get(k) for k in ("seconds_per_image", "request_seconds_per_image", "model_mb", "mmproj_mb")})
        out[f.name[:-10]] = m
    return out


out = {"clean": summary(clean), "all_scene_split_test_images": summary(split["test"]), "flagged_only": summary(flagged),
       "clean_with_file_neighbour": summary(clean & near), "clean_without_file_neighbour": summary(clean - near),
       "table_clean": table(clean)}
(RES / "scene_summary.json").write_text(json.dumps(out, indent=2))
if __name__ == "__main__":
    for k, v in out.items():
        if k != "table_clean":
            print(k, json.dumps(v))
    for k, m in out["table_clean"].items():
        print(k.ljust(30), {a: round(b, 3) if isinstance(b, float) else b for a, b in m.items()})
