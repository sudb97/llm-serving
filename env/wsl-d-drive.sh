# Source from /mnt/d/Projects/llm-serving:  source env/wsl-d-drive.sh
export LLM_SERVING_ROOT=/mnt/d/Projects/llm-serving
export PATH="$LLM_SERVING_ROOT/bin:$PATH"
export PIP_CACHE_DIR=/mnt/d/caches/pip
export XDG_CACHE_HOME=/mnt/d/caches/xdg
export HF_HOME=/mnt/d/caches/hf
export HUGGINGFACE_HUB_CACHE=/mnt/d/caches/hf
export TMPDIR=/mnt/d/caches/tmp
export TMP=/mnt/d/caches/tmp
export TEMP=/mnt/d/caches/tmp
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$LLM_SERVING_ROOT/bin"
cd "$LLM_SERVING_ROOT"
