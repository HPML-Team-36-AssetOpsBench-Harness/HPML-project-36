#!/usr/bin/env bash
# One-time setup on the VM: vLLM in a uv venv, the Qwen 3.5 9B weights, tmux and Nsight Systems.
#
#     bash ~/vm/setup.sh                 # latest vLLM
#     VLLM_VERSION=0.22.0 bash ~/vm/setup.sh   # pin a version (record it in the report)
#
# Weights go to ~/.cache/huggingface on the boot disk, so stopping and starting the VM keeps them.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
VENV="$HOME/vllm-env"

echo "== GPU"
for _ in $(seq 1 30); do  # the Deep Learning VM may still be installing the driver on first boot
    nvidia-smi >/dev/null 2>&1 && break
    echo "waiting for the NVIDIA driver ..."; sleep 10
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== tools"
sudo apt-get update -qq
sudo apt-get install -y -qq tmux jq >/dev/null
# Nsight Systems CLI from the CUDA apt repo the image already has; skipped if the name differs.
NSYS_PKG=$(apt-cache search --names-only '^nsight-systems-[0-9]' | sort -V | tail -1 | cut -d' ' -f1 || true)
if [ -n "$NSYS_PKG" ]; then sudo apt-get install -y -qq "$NSYS_PKG" >/dev/null && echo "installed $NSYS_PKG"; \
else echo "nsight-systems package not found in apt; install it by hand later if needed"; fi

echo "== uv + vLLM"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CONCURRENT_DOWNLOADS=4   # few parallel connections: many at once got cut off behind Cloud NAT
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if [ -n "${VLLM_WHEEL:-}" ]; then
    uv pip install "$VLLM_WHEEL" "torch==${EXPECT_TORCH:?set Torch version}" \
        --torch-backend="${UV_TORCH_BACKEND:?set CUDA wheel backend}"
elif [ -n "${VLLM_VERSION:-}" ]; then
    uv pip install "vllm==${VLLM_VERSION}" --torch-backend=auto
else
    uv pip install -U vllm --torch-backend=auto
fi
# The vLLM dependency resolution includes the Hugging Face CLI. Upgrading it
# independently can break the installed Transformers and Tokenizers versions.
uv pip check

echo "== weights: $MODEL"
if [ -n "${MODEL_REVISION:-}" ]; then
    hf download "$MODEL" --revision "$MODEL_REVISION" >/dev/null
else
    hf download "$MODEL" >/dev/null
fi
du -sh "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}"

echo "== versions"
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"
command -v nsys >/dev/null && nsys --version || true
echo "Done. Start the server with: bash ~/vm/serve.sh base"
