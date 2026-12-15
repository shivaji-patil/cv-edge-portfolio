"""Evaluate SmolVLM (base, or base + LoRA adapter, or a merged folder) on an SSDD split with PyTorch."""
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")  # transformers 5 otherwise fetches optional kernels from the Hub

import argparse
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import BASE_MODEL, PROMPT, load_split, parse_count, save, score


def load(model_path: str, adapter: str = None):
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    processor.image_processor.do_image_splitting = False   # one 512x512 view, 64 image tokens
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.float32).cuda().eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    return processor, model


def prompt_text(processor):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True)


@torch.inference_mode()
def predict(processor, model, image_path):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(text=prompt_text(processor), images=[[img]], return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=6, do_sample=False)
    return processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter")
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True, help="results file stem")
    args = ap.parse_args()
    processor, model = load(args.model, args.adapter)
    items = load_split(args.split)
    rows, t0 = [], time.time()
    for path, truth in items:
        ans = predict(processor, model, path)
        rows.append({"image": path.name, "truth": truth, "answer": ans, "pred": parse_count(ans)})
    secs = time.time() - t0
    m = score([r["truth"] for r in rows], [r["pred"] for r in rows])
    m["seconds_per_image"] = secs / len(rows)
    save(f"{args.name}_{args.split}.json", {"metrics": m, "rows": rows})
    print(args.name, args.split, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})


if __name__ == "__main__":
    main()
