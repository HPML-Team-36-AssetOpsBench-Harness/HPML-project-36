#!/usr/bin/env bash
# Keep the locked Python packages, selecting PyTorch's CPU wheel for CPU nodes.
set -euo pipefail
umask 077
cd "${HPML_ROOT:-$HOME/hpml-stirrup}"
uv=$PWD/tools/uv-x86_64-unknown-linux-gnu/uv
export UV_CACHE_DIR=$PWD/tools/cache
export UV_PYTHON_INSTALL_DIR=$PWD/tools/python
"$uv" python install 3.12
if [[ ! -d AssetOpsBench-cpu ]]; then
  git clone --local AssetOpsBench AssetOpsBench-cpu
fi
cd AssetOpsBench-cpu
"$uv" venv --allow-existing --managed-python --python 3.12 .venv
"$uv" export --locked --no-dev --no-hashes --no-annotate --no-emit-project |
  grep -Ev '^(nvidia-|cuda-|triton==)' >../tools/cpu-requirements.txt
"$uv" pip install --python .venv/bin/python --torch-backend cpu -r ../tools/cpu-requirements.txt
"$uv" pip install --python .venv/bin/python --no-deps -e .
.venv/bin/stirrup-agent --help >/dev/null
.venv/bin/python -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'
