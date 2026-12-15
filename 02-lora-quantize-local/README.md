# LoRA fine-tune, quantize and run a vision-language model locally

This project teaches SmolVLM-256M-Instruct, a small open-source vision-language model, to count ships in radar (SAR) satellite images. It fine-tunes the model with LoRA on one GTX 1080 Ti, converts it to GGUF, quantizes it, and runs it with llama.cpp on the GPU and on the CPU. Every step is scored on the same 232 test images.

> **Correction, 15 December 2026: the accuracy after fine-tuning (86.2%) is inflated.** SSDD's own train/test split puts overlapping crops of the same radar scene on both sides. A check found that about 9 in 10 test images share pixels with a training image. The numbers below therefore mostly measure scenes the model has already seen. I am re-splitting the data by scene, retraining and re-measuring. The comparisons between PyTorch and the quantized models (same answers, size, speed) are not affected.

## Results

Test set: 232 SSDD images, each with 1 to 24 ships.

| Model | Exact count | Within 1 | Mean absolute error |
|---|---|---|---|
| Always answer "1" (no image) | 58.2% | 75.4% | 1.35 |
| SmolVLM-256M, before fine-tuning | 47.4% | 71.6% | 1.66 |
| **SmolVLM-256M + LoRA** | **86.2%** | **94.0%** | **0.33** |

The 95% interval on 86.2% is 81% to 90%.

| Ships in the image | Test images | Before | After LoRA |
|---|---|---|---|
| 1 | 135 | 72.6% | 99.3% |
| 2 to 3 | 62 | 19.4% | 82.3% |
| 4 or more | 35 | 0% | 42.9% |

### After quantization (llama.cpp, GTX 1080 Ti)

| Language model / vision part | Total size | Exact count | Same answer as PyTorch | Model time per image |
|---|---|---|---|---|
| f16 / f16 | 518 MB | 86.2% | 100% | 102 ms |
| Q8_0 / f16 | 365 MB | 86.2% | 100% | 99 ms |
| Q8_0 / Q8_0 | 279 MB | 86.2% | 100% | 93 ms |
| Q4_K_M / f16 | 315 MB | 86.2% | 97.4% | 101 ms |
| Q4_K_M / Q8_0 | 229 MB | 87.1% | 97.8% | 94 ms |

Model time is the llama-server request only. Reading and resizing the image in Python adds about 120 ms.

### CPU only (Core i9-7900X)

| Language model / vision part | Exact count | Model time per image |
|---|---|---|
| f16 / f16 | 86.2% | 507 ms |
| Q8_0 / Q8_0 | 86.2% | 630 ms |
| Q4_K_M / Q8_0 | 86.6% | 705 ms |

## What the numbers say

1. **Fine-tuning made the model useful.** The base model did worse than always answering "1". LoRA trained 7.5 M added parameters in 26 minutes and beat both baselines.
2. **Q8_0 is free here.** Both parts at Q8_0 cut the size by 46% and gave the same count as PyTorch on all 232 images.
3. **Q4_K_M changes a few answers, not the accuracy.** It differs from PyTorch on 5 or 6 images, some better and some worse. Its 87.1% is not a real gain over 86.2%: it lost 1 image and won 3.
4. **Quantization saves space, not time.** GPU time barely moves. On this CPU, f16 was the fastest. From image file to answer, llama.cpp on the GPU (about 0.22 s) is no faster than PyTorch (0.21 s for the base model; 0.25 s with the adapter unmerged).
5. **Crowded scenes are still weak.** With 4 or more ships, fewer than half the counts are exact, and the model mostly undercounts. The worst misses are 24 ships counted as 11 and 13 counted as 1. Only 108 of the 711 training images have 4 or more ships.

## Making llama.cpp match PyTorch

A quantized score means nothing until the unquantized GGUF reproduces PyTorch. At first it did not, for two reasons.

- **Image layout.** Training sends one 512x512 view (64 image tokens). llama.cpp always adds tiles as well, even when the image fits in one. `llama_cpp_single_view.patch` makes it send only the single view in that case, as Hugging Face does. Larger images still tile as before (1,150 prompt tokens in both).
- **One extra space.** The chat endpoint builds `User: <image>`; training used `User:<image>`. `eval_gguf.py` sends the exact training prompt instead.

With both fixed, the f16 GGUF gives the same count as PyTorch on 232 of 232 images, for the base model and the tuned one.

| Image layout in llama.cpp | Prompt tokens | Base model | Tuned model | Model time (tuned) |
|---|---|---|---|---|
| Single view, patched | 90 | 47.4% | 86.2% | 102 ms |
| Single view + 1 tile, stock, `preproc_image_size` 512 | 157 | 11.2% | 85.8% | 159 ms |
| 16 tiles + overview, stock default | 1,150 | not run | 87.5% | 1,804 ms |

The mismatch wrecked the base model but hardly touched the tuned one. For the tuned model the patch is therefore about speed and a clean comparison, not accuracy. Default tiling costs about 18 times more model time for a difference within the noise.

## Method

- **Data:** SSDD, 711 train, 78 validation (a seeded cut of the training set) and 232 test images. The target is the number of labelled ship boxes.
- **Training:** LoRA rank 16 on every linear layer of the vision encoder and language model, 2.9% of all parameters. FP32, batch 8, 6 epochs, learning rate 2e-4 with cosine decay. Flips and 90-degree turns as augmentation.
- **Model choice:** the epoch with the best validation accuracy (epoch 4, 89.7%). The test set was not used for training or for choosing the epoch.

## Limits

- One training run with one seed. Timings are averages over 232 images from a single pass.
- The test set overlaps the training set; see the correction at the top.
- Every image has at least one ship, so the model has never learned to answer 0.
- The SSDD repository is Apache-2.0, but its dataset card warns that some source images (TerraSAR-X) may carry their own redistribution limits. The images are not included here.

## Run it

```bash
.venv/bin/python train_lora.py --epochs 6 --name lora_r16   # about 26 min
GPU=0 ./run_all.sh lora_r16                                 # merge, convert, quantize, test scores
```

`run_all.sh` does not cover the base-model GGUF rows or the 16-tile row. For those, convert the base model the same way and set `clip.vision.preproc_image_size` in the vision GGUF (512 or 2048) with llama.cpp's `gguf_set_metadata.py`.

Needs Python 3.12, torch 2.7.1 (cu126), transformers 5.27, peft 0.22 and the SSDD images in `data/SSDD`. `LLAMA_CPP` (source, used by `make_gguf.sh`) and `LLAMA_BIN` (binaries, used by `eval_gguf.py`) point to a CUDA build of llama.cpp; commit 18f7ad7fc was used. Build `libmtmd` from the same commit with the patch applied and put it in `outputs/mtmd-patched/`:

```bash
git clone https://github.com/ggml-org/llama.cpp outputs/llama.cpp-patched && cd outputs/llama.cpp-patched
git checkout 18f7ad7fc && git apply ../../llama_cpp_single_view.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target mtmd -j
mkdir -p ../mtmd-patched && cp -a build/bin/libmtmd.so* ../mtmd-patched/
```

| File | Purpose |
|---|---|
| `common.py` | Data splits, prompt, scoring |
| `train_lora.py`, `eval_hf.py` | Fine-tuning and PyTorch evaluation |
| `merge_lora.py`, `make_gguf.sh` | Merge the adapter, convert and quantize |
| `eval_gguf.py`, `run_all.sh` | llama.cpp evaluation and the full test run |
| `results/` | Scores and every individual answer |
