"""LoRA fine-tune SmolVLM-256M to count ships in SAR images (SSDD).

Training runs in FP32: the GTX 1080 Ti has no tensor cores and runs FP16 maths far slower than FP32.
LoRA adapters go on every linear layer of the vision encoder and the language model; the base weights stay frozen.
"""
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")  # transformers 5 otherwise fetches optional kernels from the Hub

import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from common import BASE_MODEL, OUT, PROMPT, load_split, parse_count, score
from eval_hf import predict

TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|fc1|fc2)"


def augment(img):
    """Flips and 90-degree turns do not change the number of ships."""
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    if random.random() < 0.5:
        img = ImageOps.flip(img)
    return img.rotate(90 * random.randint(0, 3), expand=True)


def encode(processor, items, train=True):
    """Build a batch where only the answer tokens carry a loss."""
    texts, prompts, images = [], [], []
    for path, count in items:
        img = Image.open(path).convert("RGB")
        img = augment(img) if train else img
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        prompt = processor.apply_chat_template([user], add_generation_prompt=True)
        full = processor.apply_chat_template(
            [user, {"role": "assistant", "content": [{"type": "text", "text": str(count)}]}])
        texts.append(full)
        prompts.append(prompt)
        images.append([img])
    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for i, prompt in enumerate(prompts):
        n_prompt = len(processor(text=prompt, images=[images[i]], return_tensors="pt")["input_ids"][0])
        start = int((batch["attention_mask"][i] == 0).sum()) if processor.tokenizer.padding_side == "left" else 0
        labels[i, :start + n_prompt] = -100
    batch["labels"] = labels
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--name", default="lora_scene")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.float32).cuda()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=TARGETS)
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_train / 1e6:.2f} M of {n_all / 1e6:.1f} M parameters ({100 * n_train / n_all:.2f}%)")

    train, val = load_split("train"), load_split("val")
    steps = args.epochs * (len(train) // args.batch)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    out_dir = OUT / args.name
    log, best, step, t0 = [], -1.0, 0, time.time()

    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train)
        losses = []
        for i in range(0, len(train) - args.batch + 1, args.batch):
            batch = encode(processor, train[i:i + args.batch]).to("cuda")
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
        model.eval()
        preds = [parse_count(predict(processor, model, p)) for p, _ in val]
        m = score([c for _, c in val], preds)
        row = {"epoch": epoch + 1, "step": step, "train_loss": sum(losses) / len(losses),
               "val_exact_pct": m["exact_pct"], "val_mae": m["mae"], "minutes": (time.time() - t0) / 60}
        log.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        if m["exact_pct"] > best:      # keep the epoch with the best validation accuracy
            best = m["exact_pct"]
            model.save_pretrained(out_dir)
            row["saved"] = True

    (out_dir / "train_log.json").write_text(json.dumps({"args": vars(args), "trainable_params": n_train,
                                                        "total_params": n_all, "log": log}, indent=2))


if __name__ == "__main__":
    main()
