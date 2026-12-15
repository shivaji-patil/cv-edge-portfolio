"""Draw the result figures from results/*.json and artifacts/depth_samples.npz."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ART, MEAN, RES, STD

LABEL = {"pytorch_fp32": "PyTorch\nFP32", "tensorrt_fp32": "TensorRT\nFP32", "tensorrt_int8": "TensorRT\nINT8"}
COLOR = {"pytorch_fp32": "#8a8f98", "tensorrt_fp32": "#2f6fb0", "tensorrt_int8": "#1b9e77"}


def latency():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (model, title) in zip(axs, [("resnet50", "ResNet-50, 224x224"),
                                         ("depth", "Depth Anything V2 Small, 518x518")]):
        d = json.loads((RES / f"{model}.json").read_text())
        r = d["results"]
        names = list(r)
        bars = ax.bar([LABEL[n] for n in names], [r[n]["median_ms"] for n in names],
                      color=[COLOR[n] for n in names])
        ax.bar_label(bars, labels=[f"{r[n]['median_ms']:.1f} ms\n{r[n]['speedup']:.2f}x" for n in names],
                     padding=2, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("median latency, batch 1 (ms)")
        ax.set_ylim(0, max(r[n]["median_ms"] for n in names) * 1.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{d['env']['gpu']}, TensorRT {d['env']['tensorrt']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "latency.png", dpi=150)


def depth_maps():
    s = np.load(ART / "depth_samples.npz")
    img = (s["frame"].transpose(1, 2, 0) * STD + MEAN).clip(0, 1)
    ref, q = s["pytorch_fp32"], s["tensorrt_int8"]
    vmax = ref.max()
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
    axs[0].imshow(img)
    axs[0].set_title("test frame (TUM fr3 office)")
    axs[1].imshow(ref, cmap="magma", vmin=0, vmax=vmax)
    axs[1].set_title("PyTorch FP32")
    axs[2].imshow(s["tensorrt_fp32"], cmap="magma", vmin=0, vmax=vmax)
    axs[2].set_title("TensorRT FP32")
    axs[3].imshow(q, cmap="magma", vmin=0, vmax=vmax)
    axs[3].set_title("TensorRT INT8 (post-training)")
    for a in axs:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(RES / "depth_comparison.png", dpi=120)


if __name__ == "__main__":
    latency()
    depth_maps()
