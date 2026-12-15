# TensorRT FP32 and INT8 on a GTX 1080 Ti: a CNN and a vision transformer

This project exports two vision models from PyTorch to ONNX, builds TensorRT engines in FP32 and INT8, and measures latency and how far each engine's output drifts from PyTorch. INT8 engines are calibrated on 300 indoor frames from the TUM RGB-D dataset. They are tested on 200 frames from two other TUM sequences that the calibrator never saw.

## Results

![latency](results/latency.png)

| Model | Backend | Median latency | p99 | FPS | Speed vs PyTorch | Agreement with PyTorch FP32 |
|---|---|---|---|---|---|---|
| ResNet-50, 224x224 | PyTorch FP32 | 4.34 ms | 4.76 ms | 230 | 1.00x | reference |
| | TensorRT FP32 | 2.07 ms | 2.13 ms | 484 | **2.10x** | same top-1 class on 100% of frames |
| | TensorRT INT8 | 1.05 ms | 1.08 ms | 949 | **4.12x** | same top-1 class on 96% of frames; PyTorch's class in INT8's top 5 on 100% |
| Depth Anything V2 Small, 518x518 | PyTorch FP32 | 25.54 ms | 26.41 ms | 39 | 1.00x | reference |
| | TensorRT FP32 | 27.32 ms | 27.67 ms | 37 | 0.93x | identical (error under 0.0001%) |
| | TensorRT INT8 | 20.96 ms | 21.06 ms | 48 | 1.22x | **unusable:** mean depth error 25%; only 14% of pixels within 5% |

All runs use batch 1, 300 timed passes after 30 warm-up passes, with the input already on the GPU. Software: TensorRT 8.6.1, PyTorch 2.3.1, CUDA 12.1.

![depth maps](results/depth_comparison.png)

## What the numbers say

1. **The CNN gains on both counts.** TensorRT FP32 halves ResNet-50's latency with no change in output. INT8 halves it again and shrinks the engine from 127 MB to 33 MB.
2. **INT8 changes some answers, so it needs a task check before use.** The INT8 engine picked a different top class on 4% of test frames, and on 8% in an earlier build from the same calibration. The TUM frames are not ImageNet classes, so this measures agreement with the FP32 model, not accuracy.
3. **The transformer gains nothing in FP32.** TensorRT's FP32 engine for Depth Anything is 7% slower than PyTorch. This GPU has no tensor cores and runs FP16 at a fraction of FP32 speed, so INT8 is the only lower precision worth testing on it.
4. **Post-training INT8 breaks the transformer.** The INT8 depth engine is 22% faster, but its depth maps are blurred and wrong. Rescaling its output to best fit the FP32 map still leaves 11–20% error and a correlation of 0.83–0.97 per frame, so this is not a simple offset.

## Finding the cause in the transformer

I rebuilt the INT8 depth engine five more ways, keeping different parts in FP32 (`depth_int8_ablation.py`).

| Variant | Speed vs PyTorch | Mean depth error | Pixels within 5% |
|---|---|---|---|
| All INT8, entropy calibration | 1.22x | 24.9% | 13.8% |
| Depth head and neck kept FP32 | 1.14x | 25.2% | 12.6% |
| Softmax and LayerNorm kept FP32 | 1.16x | 24.8% | 13.9% |
| Both of the above kept FP32 | 1.10x | 25.2% | 12.6% |
| All INT8, min-max calibration | 1.20x | 64.1% | 1.0% |
| Min-max, MLP output layers kept FP32 | 1.13x | 61.0% | 1.0% |

Keeping the head, the normalisation and the softmax in FP32 changes nothing, so the damage is done in the encoder's matrix multiplies. Min-max calibration is far worse than entropy calibration. That fits a few very large activation values that stretch the INT8 range. Fixing this would need per-channel smoothing of those activations or quantization-aware training, neither of which is built here.

## Run it

```bash
source ../env.sh
export TUM=/path/to/folder/with/tum/sequences   # rgbd_dataset_freiburg* folders
python run.py resnet50 --tum $TUM
python run.py depth --tum $TUM                    # INT8 calibration takes about 6 minutes
python depth_int8_ablation.py --tum $TUM          # reuses the calibration cache from run.py
python figures.py
```

| File | Purpose |
|---|---|
| `common.py` | frame loading, GPU timing, INT8 calibrators, engine build with per-layer FP32 pins, engine runner |
| `run.py` | export, FP32 and INT8 builds, timing and fidelity for one model |
| `depth_int8_ablation.py` | the mixed-precision and calibration variants above |
| `figures.py` | the two figures |
| `results/` | `resnet50.json`, `depth.json`, `depth_int8_ablation.json` and the figures |

`artifacts/` holds the ONNX files, engines and calibration caches and is not committed.

The test frame in the figure is from the TUM RGB-D benchmark (Sturm et al., IROS 2012).

## Not done yet

- Task accuracy for INT8 on labelled data: ImageNet validation for ResNet-50, and depth against the TUM depth maps.
- SmoothQuant-style or quantization-aware INT8 for the transformer.
- Batch sizes above 1.
- ONNX Runtime as a third backend.
