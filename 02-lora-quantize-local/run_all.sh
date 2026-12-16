#!/usr/bin/env bash
# Test-set scores after training (PyTorch, quantized GPU and CPU runs). Usage: GPU=0 ./run_all.sh lora_scene
set -euo pipefail
cd "$(dirname "$0")"
NAME="${1:?adapter name under outputs/}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY=.venv/bin/python
G="outputs/gguf/$NAME"
$PY eval_hf.py --name base
$PY eval_hf.py --adapter "outputs/$NAME" --name "$NAME"
./make_gguf.sh "$NAME" > "outputs/make_gguf_$NAME.log" 2>&1
ev() { $PY eval_gguf.py --model "$G/model-$1.gguf" --mmproj "$G/mmproj-$2.gguf" --reference "$NAME" "${@:3}"; }
ev f16 f16 --name "${NAME}_f16"
ev q8_0 f16 --name "${NAME}_q8_0"
ev q4_k_m f16 --name "${NAME}_q4_k_m"
ev q8_0 q8_0 --name "${NAME}_q8_0_vision_q8_0"
ev q4_k_m q8_0 --name "${NAME}_q4_k_m_vision_q8_0"
ev f16 f16 --stock-mtmd --name "${NAME}_f16_stock_llamacpp"
for q in f16 q8_0 q4_k_m; do v=q8_0; [ $q = f16 ] && v=f16; ev $q $v --ngl 0 --name "${NAME}_cpu_$q"; done
