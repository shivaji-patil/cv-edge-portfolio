# CV edge portfolio

Two small projects that show model deployment work with measured numbers.

| Folder | What it shows | Status |
|---|---|---|
| `01-onnx-tensorrt-benchmark` | ONNX export, TensorRT FP32 and INT8 engines, latency and output drift against PyTorch, for a CNN and a vision transformer | Done on a GTX 1080 Ti |
| `02-lora-quantize-local` | Fine-tune a small open-source vision-language model with LoRA, quantize it, run it locally; find and fix a leak in the dataset's published split | Done: exact ship counts 44% to 73% on unseen scenes; 518 MB to 365 MB with no counts changed |

## Setup

This Python 3.11 environment in `.venv` is for project 01. Project 02 has its own; see its README.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "torch==2.3.1" "torchvision==0.18.1" --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/bin/python "tensorrt==8.6.1.post1" "transformers==4.46.3" "onnx==1.16.2" "numpy<2" pillow matplotlib --extra-index-url https://pypi.nvidia.com
source env.sh
```

`env.sh` puts the CUDA and TensorRT libraries on the library path. It also sets `GLIBC_TUNABLES=glibc.rtld.execstack=2`, because glibc 2.41 and later refuse to load one TensorRT 8.6 library without it.

The versions are pinned because TensorRT 8.6.1 is the last release that supports GTX 10-series (Pascal) cards; the current release (11.5) refuses them.

## License

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free to use, change and share for any noncommercial purpose, including personal study, research and teaching. Commercial use needs permission.

Third-party parts keep their own terms: `02-lora-quantize-local/llama_cpp_single_view.patch` modifies llama.cpp and is offered under llama.cpp's MIT license, the office photo in the depth figure is from the TUM RGB-D benchmark, and the models and datasets are not included.
