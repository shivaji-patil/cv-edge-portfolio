"""Evaluate a GGUF model (language model + vision projector) on an SSDD split through llama.cpp's llama-server.

Images are resized here with the same Hugging Face code used in training and sent as lossless 512x512 PNGs,
so llama.cpp has nothing left to resize and any difference from PyTorch comes from the model itself.
"""
import argparse
import base64
import io
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "0")

import numpy as np
from PIL import Image
from transformers import AutoImageProcessor

from common import BASE_MODEL, OUT, PROMPT, RES, load_split, parse_count, save, score

LLAMA_BIN = Path(os.environ.get("LLAMA_BIN", Path.home() / "Downloads/llama.cpp/build/bin"))

MTMD_LIB = OUT / "mtmd-patched"


def png_b64(ip, path):
    """The exact pixels PyTorch sees: undo the mean/std normalisation, then encode as PNG."""
    px = ip([[Image.open(path).convert("RGB")]], return_tensors="np")["pixel_values"][0, 0]
    u8 = np.clip(np.rint((px * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8).transpose(1, 2, 0)
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()


def get(port, route):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=10) as r:
        return json.load(r)


def post(port, marker, png_b64):
    """Send the exact training prompt. The chat endpoint would add a space ("User: <image>"), one token off."""
    text = f"<|im_start|>User:{marker}{PROMPT}<end_of_utterance>\nAssistant:"
    body = {"prompt": {"prompt_string": text, "multimodal_data": [png_b64]},
            "n_predict": 6, "temperature": 0, "top_k": 1, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True, help="results file stem")
    ap.add_argument("--reference", help="PyTorch results file stem to compare answers with, image by image")
    ap.add_argument("--ngl", default="99", help="0 = run everything on the CPU")
    ap.add_argument("--stock-mtmd", action="store_true", help="unpatched llama.cpp image handling")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    ip = AutoImageProcessor.from_pretrained(BASE_MODEL)
    ip.do_image_splitting = False
    items = load_split(args.split)[:args.limit]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [str(LLAMA_BIN / "llama-server"), "-m", args.model, "--mmproj", args.mmproj, "--host", "127.0.0.1",
           "--port", str(port), "-ngl", args.ngl, "-c", "4096", "-np", "1"]
    if args.ngl == "0":
        cmd.append("--no-mmproj-offload")
    OUT.mkdir(exist_ok=True)
    log = open(OUT / f"server_{args.name}.log", "w")
    env = dict(os.environ)
    if not args.stock_mtmd:        # libmtmd built with llama_cpp_single_view.patch; everything else is stock
        env["LD_LIBRARY_PATH"] = f"{MTMD_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    if args.ngl == "0":
        env["CUDA_VISIBLE_DEVICES"] = ""       # -ngl 0 alone still sends large batches to a visible GPU
    server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise SystemExit(f"llama-server exited early, see {log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit(f"llama-server never became ready, see {log.name}")
        marker = get(port, "/props").get("media_marker", "<__media__>")
        post(port, marker, png_b64(ip, items[0][0]))       # warm-up, not timed
        rows, secs, request_secs = [], 0.0, 0.0
        for path, truth in items:
            t0 = time.perf_counter()
            png = png_b64(ip, path)
            t1 = time.perf_counter()
            r = post(port, marker, png)
            t2 = time.perf_counter()
            secs += t2 - t0
            request_secs += t2 - t1
            ans = r["content"].strip()
            rows.append({"image": path.name, "truth": truth, "answer": ans, "pred": parse_count(ans)})
        tokens = r["tokens_evaluated"]
    finally:
        server.terminate()
        server.wait()
        log.close()

    m = score([r["truth"] for r in rows], [r["pred"] for r in rows])
    m["seconds_per_image"] = secs / len(rows)      # from image file to answer, as in eval_hf.py
    m["request_seconds_per_image"] = request_secs / len(rows)      # llama-server only
    m["prompt_tokens"] = tokens
    m["model_mb"] = Path(args.model).stat().st_size / 1e6
    m["mmproj_mb"] = Path(args.mmproj).stat().st_size / 1e6
    if args.reference:
        ref = {r["image"]: r["pred"] for r in
               json.loads((RES / f"{args.reference}_{args.split}.json").read_text())["rows"]}
        m["agree_with_pytorch_pct"] = 100 * sum(r["pred"] == ref[r["image"]] for r in rows) / len(rows)
    save(f"{args.name}_{args.split}.json", {"metrics": m, "rows": rows})
    print(args.name, args.split, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})


if __name__ == "__main__":
    main()
