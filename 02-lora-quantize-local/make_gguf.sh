#!/usr/bin/env bash
# Merge the adapter, convert to GGUF (f16), then quantize the language model to Q8_0 and Q4_K_M.
# Usage: ./make_gguf.sh lora_scene
set -euo pipefail
cd "$(dirname "$0")"
NAME="${1:?adapter name under outputs/}"
LLAMA="${LLAMA_CPP:-$HOME/Downloads/llama.cpp}"
PY=.venv/bin/python
G="outputs/gguf/$NAME"
mkdir -p "$G"
CUDA_VISIBLE_DEVICES= $PY merge_lora.py --adapter "outputs/$NAME" --out "outputs/merged_$NAME"
export PYTHONPATH="$LLAMA/gguf-py"
$PY "$LLAMA/convert_hf_to_gguf.py" "outputs/merged_$NAME" --outtype f16 --outfile "$G/model-f16.gguf"
$PY "$LLAMA/convert_hf_to_gguf.py" "outputs/merged_$NAME" --mmproj --outtype f16 --outfile "$G/mmproj-f16.gguf"
$PY "$LLAMA/convert_hf_to_gguf.py" "outputs/merged_$NAME" --mmproj --outtype q8_0 --outfile "$G/mmproj-q8_0.gguf"
for q in Q8_0 Q4_K_M; do
  "$LLAMA/build/bin/llama-quantize" "$G/model-f16.gguf" "$G/model-$(echo $q | tr A-Z a-z).gguf" $q
done
ls -l "$G"
