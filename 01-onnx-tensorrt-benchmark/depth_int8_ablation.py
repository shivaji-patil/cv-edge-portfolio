"""Why does INT8 break the depth model? Keep different parts in FP32 and measure each engine.

All variants reuse the calibration cache written by `run.py depth`, so they see the same scales.
"""
import argparse
import json
import warnings

import numpy as np
import tensorrt as trt
import torch

from common import ART, RES, TEST_SEQS, TrtRunner, build_engine, frame_paths, load_frames, time_gpu
from run import depth_fidelity

warnings.filterwarnings("ignore")
SENSITIVE = {trt.LayerType.SOFTMAX, trt.LayerType.REDUCE, trt.LayerType.UNARY, trt.LayerType.NORMALIZATION}


def in_head(layer):
    return layer.name.startswith(("/model/neck", "/model/head"))


def sensitive_op(layer):
    """Softmax and the pieces of LayerNorm (reduce, pow, sqrt) plus GELU's erf."""
    if layer.type in SENSITIVE:
        return True
    if layer.type == trt.LayerType.ELEMENTWISE:
        return "Pow" in layer.name or "Div" in layer.name or "/norm" in layer.name
    return False


VARIANTS = {
    "int8_head_neck_fp32": in_head,
    "int8_norm_softmax_fp32": sensitive_op,
    "int8_head_neck_and_norm_softmax_fp32": lambda l: in_head(l) or sensitive_op(l),
    "int8_minmax_calibration": None,
    "int8_minmax_mlp_fc2_fp32": lambda l: "/mlp/fc2/" in l.name,
}
MINMAX = {"int8_minmax_calibration", "int8_minmax_mlp_fc2_fp32"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tum", required=True)
    ap.add_argument("--test-per-seq", type=int, default=100)
    ap.add_argument("--calib-per-seq", type=int, default=100)
    ap.add_argument("--only", nargs="*", help="run only these variants")
    args = ap.parse_args()
    cache = ART / "depth_int8.calib"
    assert cache.exists(), "run `python run.py depth` first; it writes the calibration cache"
    test = load_frames(frame_paths(args.tum, TEST_SEQS, args.test_per_seq), 518)
    dummy = test[:1]  # the calibrator is never asked for frames when the cache exists
    from common import CALIB_SEQS
    calib = load_frames(frame_paths(args.tum, CALIB_SEQS, args.calib_per_seq), 518)

    ref = json.loads((RES / "depth.json").read_text())
    runner = TrtRunner(ART / "depth_fp32.engine")
    ref_out = np.concatenate([runner(f[None].cuda()).cpu().numpy() for f in test])
    del runner
    base = ref["results"]["pytorch_fp32"]["median_ms"]

    out = {}
    path = RES / "depth_int8_ablation.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name, rule in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        print(name)
        eng = ART / f"depth_{name}.engine"
        if name in MINMAX:
            b = build_engine(ART / "depth.onnx", eng, calib, keep_fp32=rule,
                             calib_cache=ART / "depth_int8_minmax.calib", calibrator="minmax")
        else:
            b = build_engine(ART / "depth.onnx", eng, dummy, keep_fp32=rule, calib_cache=cache)
        run = TrtRunner(eng)
        pred = np.concatenate([run(f[None].cuda()).cpu().numpy() for f in test])
        t = time_gpu(lambda: run())
        del run
        torch.cuda.empty_cache()
        t.update(build=b, speedup=round(base / t["median_ms"], 2),
                 fidelity_vs_pytorch_fp32=depth_fidelity(ref_out, pred))
        out[name] = t
        print(f"  median {t['median_ms']:.2f} ms  {t['speedup']}x  {t['fidelity_vs_pytorch_fp32']}")
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
