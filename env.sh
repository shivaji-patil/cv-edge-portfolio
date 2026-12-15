# Source this before running TensorRT 8.6 scripts:  source env_trt86.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SP="$ROOT/.venv/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$(ls -d "$SP"/nvidia/*/lib | tr '\n' ':')$SP/tensorrt_libs"
# glibc 2.41+ refuses libraries that ask for an executable stack; TensorRT 8.6 has one.
export GLIBC_TUNABLES=glibc.rtld.execstack=2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
