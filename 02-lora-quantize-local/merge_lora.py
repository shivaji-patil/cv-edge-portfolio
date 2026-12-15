"""Fold a LoRA adapter into the base weights and save a plain Hugging Face folder ready for GGUF conversion."""
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import BASE_MODEL

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.float32)
model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.save_pretrained(args.out)
AutoProcessor.from_pretrained(BASE_MODEL).save_pretrained(args.out)

# Keep the base model's own config, tokenizer and preprocessor files: the GGUF converter expects that layout.
src = Path(snapshot_download(BASE_MODEL, allow_patterns=["*.json", "*.txt"]))
for f in src.glob("*"):
    if f.suffix in (".json", ".txt") and "index" not in f.name:
        (Path(args.out) / f.name).write_bytes(f.read_bytes())
pre = Path(args.out) / "preprocessor_config.json"
cfg = json.loads(pre.read_text())
cfg["size"]["longest_edge"] = 512      # one 512x512 view, as in training
pre.write_text(json.dumps(cfg, indent=2))
print("merged model saved to", args.out)
