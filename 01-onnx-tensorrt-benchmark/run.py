"""Export a model to ONNX, build TensorRT FP32 and INT8 engines, then measure speed and fidelity.

  python run.py depth    --tum /path/to/tum      Depth Anything V2 Small (vision transformer), 518x518
  python run.py resnet50 --tum /path/to/tum      ResNet-50 (convolutional), 224x224

Fidelity is measured against the PyTorch FP32 output on test frames the calibrator never saw.
"""
import argparse
import json
import warnings

import numpy as np
import torch

from common import (ART, CALIB_SEQS, RES, TEST_SEQS, TrtRunner, build_engine, env_info, export_onnx,
                    frame_paths, load_frames, time_gpu)

warnings.filterwarnings("ignore")


class DepthNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModelForDepthEstimation
        self.model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")

    def forward(self, x):
        return self.model(pixel_values=x).predicted_depth


def make_model(name: str):
    if name == "depth":
        return DepthNet().eval(), 518
    import torchvision
    return torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).eval(), 224


def depth_fidelity(ref: np.ndarray, out: np.ndarray) -> dict:
    """Compare relative-depth maps. Pixels where the reference is near zero (far away) are skipped."""
    m = ref > 0.05 * ref.max()
    rel = np.abs(out[m] - ref[m]) / ref[m]
    ratio = np.maximum(out[m] / ref[m], ref[m] / np.maximum(out[m], 1e-9))
    return {"mean_rel_err_pct": float(100 * rel.mean()), "pixels_within_5pct": float(100 * (ratio < 1.05).mean()),
            "pixels_within_25pct": float(100 * (ratio < 1.25).mean())}


def class_fidelity(ref: np.ndarray, out: np.ndarray) -> dict:
    """Compare class scores: does the top class agree, and how close are the score vectors?"""
    cos = (ref * out).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(out, axis=1))
    top5 = np.argsort(-out, axis=1)[:, :5]
    return {"top1_agreement_pct": float(100 * (ref.argmax(1) == out.argmax(1)).mean()),
            "ref_top1_in_top5_pct": float(100 * (top5 == ref.argmax(1)[:, None]).any(1).mean()),
            "mean_cosine": float(cos.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["depth", "resnet50"])
    ap.add_argument("--tum", required=True, help="folder holding the TUM RGB-D sequence folders")
    ap.add_argument("--calib-per-seq", type=int, default=100)
    ap.add_argument("--test-per-seq", type=int, default=100)
    args = ap.parse_args()
    ART.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = True

    net, size = make_model(args.model)
    calib = load_frames(frame_paths(args.tum, CALIB_SEQS, args.calib_per_seq), size)
    test = load_frames(frame_paths(args.tum, TEST_SEQS, args.test_per_seq), size)
    print(f"{args.model}: {len(calib)} calibration frames, {len(test)} test frames, input {size}x{size}")

    onnx_path = ART / f"{args.model}.onnx"
    export_onnx(net, test[:1], onnx_path)
    builds = {"fp32": build_engine(onnx_path, ART / f"{args.model}_fp32.engine"),
              "int8": build_engine(onnx_path, ART / f"{args.model}_int8.engine", calib)}
    print("builds", builds)

    x1 = test[:1].cuda()
    outputs, results = {}, {}
    net = net.cuda()
    with torch.inference_mode():
        outputs["pytorch_fp32"] = np.concatenate([net(f[None].cuda()).float().cpu().numpy() for f in test])
        results["pytorch_fp32"] = time_gpu(lambda: net(x1))
    net.cpu()
    torch.cuda.empty_cache()
    for prec in ("fp32", "int8"):
        run = TrtRunner(ART / f"{args.model}_{prec}.engine")
        outputs[f"tensorrt_{prec}"] = np.concatenate([run(f[None].cuda()).cpu().numpy() for f in test])
        results[f"tensorrt_{prec}"] = time_gpu(lambda: run())
        results[f"tensorrt_{prec}"]["build"] = builds[prec]
        del run

    fid = depth_fidelity if args.model == "depth" else class_fidelity
    base = results["pytorch_fp32"]["median_ms"]
    for k, r in results.items():
        r["speedup"] = round(base / r["median_ms"], 2)
        r["fidelity_vs_pytorch_fp32"] = fid(outputs["pytorch_fp32"], outputs[k])
    params = sum(p.numel() for p in net.parameters())
    meta = {"model": args.model, "params_m": round(params / 1e6, 1), "input": [1, 3, size, size],
            "calibration_frames": len(calib), "test_frames": len(test),
            "calibration_sequences": CALIB_SEQS, "test_sequences": TEST_SEQS}
    (RES / f"{args.model}.json").write_text(json.dumps({"env": env_info(), "meta": meta, "results": results}, indent=2))
    if args.model == "depth":
        np.savez_compressed(ART / "depth_samples.npz", frame=test[0].numpy(),
                            **{k: v[0] for k, v in outputs.items()})

    for k, r in results.items():
        print(f"{k:<15} median {r['median_ms']:7.2f} ms  p99 {r['p99_ms']:7.2f} ms  {r['fps']:7.1f} FPS  "
              f"{r['speedup']:5.2f}x  {r['fidelity_vs_pytorch_fp32']}")


if __name__ == "__main__":
    main()
