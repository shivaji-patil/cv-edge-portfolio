# LoRA fine-tune, quantize and run a vision-language model locally

This project teaches SmolVLM-256M-Instruct, a small open-source vision-language model, to count ships in radar (SAR) satellite images. It fine-tunes the model with LoRA on one GTX 1080 Ti, converts it to GGUF, quantizes it, and runs it with llama.cpp on the GPU and on the CPU.

> **Correction, 15 December 2026.** The first version of this page reported 86.2% accuracy on the dataset's own test split. That split leaks: 216 of its 232 test images overlap an image used for training or validation. I rebuilt the split by scene, retrained with the same settings, and removed the test images that still overlapped. The accuracy is 72.9%. See [The leak](#the-leak).

## Results

Test set: 166 images from 47 scenes, each with 1 to 11 ships. No overlap with the training or validation images was found.

| Model | Exact count | 95% interval | Within 1 | Mean absolute error |
|---|---|---|---|---|
| Always answer "1" (no image) | 56.6% | 42 to 78% | 72.9% | 1.28 |
| SmolVLM-256M, before fine-tuning | 44.0% | 32 to 61% | 64.5% | 1.68 |
| **SmolVLM-256M + LoRA** | **72.9%** | 61 to 89% | **88.6%** | **0.45** |

The intervals resample whole scenes and are wide because there are only 47. The gains are clearer: 16 points over always answering "1" (interval 6 to 25) and 29 over the base model (19 to 41).

| Ships in the image | Test images | Before | After LoRA |
|---|---|---|---|
| 1 | 94 | 73.4% | 96.8% |
| 2 to 3 | 43 | 7.0% | 65.1% |
| 4 or more | 29 | 3.4% | 6.9% |

### After quantization (llama.cpp, GTX 1080 Ti)

| Language model / vision part | Total size | Exact count | Images where the count differs from PyTorch | Model time per image |
|---|---|---|---|---|
| f16 / f16 | 518 MB | 72.9% | 0 | 101 ms |
| Q8_0 / f16 | 365 MB | 72.9% | 0 | 100 ms |
| Q8_0 / Q8_0 | 279 MB | 73.5% | 3 | 93 ms |
| Q4_K_M / f16 | 315 MB | 74.1% | 4 | 102 ms |
| Q4_K_M / Q8_0 | 229 MB | 74.1% | 4 | 92 ms |

Model time is the llama-server request only. Reading and resizing the image in Python adds about 130 ms.

### CPU only (Core i9-7900X)

| Language model / vision part | Exact count | Model time per image |
|---|---|---|
| f16 / f16 | 72.9% | 493 ms |
| Q8_0 / Q8_0 | 72.9% | 696 ms |
| Q4_K_M / Q8_0 | 74.1% | 641 ms |

## What the numbers say

1. **Fine-tuning works for one to three ships.** The base model did worse than always answering "1". LoRA trained 7.5 M added parameters in 34 minutes and beat both baselines.
2. **It fails on crowded scenes.** With 4 or more ships, only 2 of 29 counts are exact. Only 110 of the 715 training images are like this.
3. **Q8_0 for the language model changes nothing here.** The size drops by 30% and every count matches PyTorch. Quantizing the vision part as well saves 46% and changes 3 of 166 counts.
4. **Q4_K_M is not more accurate.** Its 74.1% against 72.9% is 2 images.
5. **Quantization saves space, not time.** GPU time barely moves, and on this CPU f16 was the fastest. From image file to answer, llama.cpp on the GPU (0.23 s) is no faster than PyTorch (0.23 s for the base model; 0.26 s with the adapter unmerged).

## The leak

SSDD images are small crops of larger radar images. Its published split puts overlapping crops on both sides: 9 test images are exact copies of training images, and 216 of 232 share pixels with a training or validation image. A model can score well by recognising the scene.

| Test set | Images | Always "1" | Base model | Fine-tuned |
|---|---|---|---|---|
| Dataset's own split | 232 | 58.2% | 47.4% | 86.2% |
| Split by scene | 204 | 60.8% | 46.6% | 77.0% |
| **Split by scene, flagged images removed** | **166** | **56.6%** | **44.0%** | **72.9%** |

How the new split was made:

1. `scene_groups.py` matches local detail (SIFT) between every pair of images, including mirrored ones, and links two images if their shared pixels correlate. 3,277 links join the 1,021 images into 215 groups.
2. `make_scene_split.py` deals whole groups to train (715), validation (102) and test (204). The rules were fixed before training, and the training set is the same size as before (711), so the split is the main change.
3. `check_split.py`, a more sensitive search run after the first scores, found overlaps the first one had missed. It flagged 38 test images. The model got 94.7% of them right, so all 38 were removed, including doubtful matches.

## Making llama.cpp match PyTorch

A quantized score means nothing until the unquantized GGUF reproduces PyTorch. At first it did not, for two reasons.

- **Image layout.** Training sends one 512x512 view (64 image tokens). llama.cpp always adds tiles as well, even when the image fits in one. `llama_cpp_single_view.patch` makes it send only the single view in that case, as Hugging Face does. Larger images still tile as before (1,150 prompt tokens in both).
- **One extra space.** The chat endpoint builds `User: <image>`; training used `User:<image>`. `eval_gguf.py` sends the exact training prompt instead.

With both fixed, the f16 GGUF gives the same count as PyTorch on every test image, for the first tuned model and the retrained one. The base model also matches on all 232 images of the original test set.

This table compares image layouts on the dataset's own split, with the first tuned model. Read it for the differences between rows, not for accuracy:

| Image layout in llama.cpp | Prompt tokens | Base model | Tuned model | Model time (tuned) |
|---|---|---|---|---|
| Single view, patched | 90 | 47.4% | 86.2% | 102 ms |
| Single view + 1 tile, stock, `preproc_image_size` 512 | 157 | 11.2% | 85.8% | 159 ms |
| 16 tiles + overview, stock default | 1,150 | not run | 87.5% | 1,804 ms |

The mismatch wrecked the base model but hardly touched the tuned one. For the tuned model the patch is therefore about speed and a clean comparison, not accuracy. Default tiling costs about 18 times more model time for a difference within the noise.

## Method

- **Data:** 1,021 SSDD images: 715 train, 102 validation, 204 test before the flagged images were removed. The target is the number of labelled ship boxes. The 139 images in the download's `valid` folder were not used.
- **Training:** LoRA rank 16 on every linear layer of the vision encoder and language model, 2.9% of all parameters. FP32, batch 8, 6 epochs, learning rate 2e-4 with cosine decay. Flips and 90-degree turns as augmentation.
- **Model choice:** the epoch with the best validation accuracy (epoch 4, 75.5%). The test set was not used for training or for choosing the epoch.

## Limits

- One training run with one seed, and only 47 test scenes. Timings are averages from a single pass over 204 images.
- Pixel matching cannot link neighbouring crops that do not overlap, so some test images may still come from the same radar image as a training image. Images with a neighbouring file number in training or validation scored higher (79.8% of 84) than the rest (65.9% of 82). Part of that gap is easier images: always answering "1" gets 61.9% and 51.2%.
- Every image has at least one ship, so the model has never learned to answer 0.
- The SSDD repository is Apache-2.0, but its dataset card warns that some source images (TerraSAR-X) may carry their own redistribution limits. The images are not included here.

## Run it

```bash
.venv/bin/python train_lora.py --epochs 6 --name lora_scene   # about 35 min
GPU=0 ./run_all.sh lora_scene                                 # merge, convert, quantize, test scores
.venv/bin/python analyse_scene.py                             # tables and intervals above
```

`splits/scene.json` holds the split. To rebuild it, run `scene_groups.py`, `make_scene_split.py` and `check_split.py`; they also need `opencv-python-headless`. Set `SSDD_SPLIT=official` to use the dataset's own split.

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
| `scene_groups.py`, `make_scene_split.py`, `check_split.py` | Find shared scenes, build the split, check it |
| `check_overlap.py` | Overlap check of the dataset's own split |
| `analyse_scene.py` | Final tables and intervals |
| `results/` | Scores and every individual answer; `official_split/` holds the superseded ones |
