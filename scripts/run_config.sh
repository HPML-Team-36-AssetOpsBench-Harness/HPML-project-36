#!/usr/bin/env bash
# Run the label_once serving benchmark on Validation for one config in configs/.
#
#     bash scripts/run_config.sh configs/optimized_final.env
#
# Needs: a running vLLM server started with the SERVER_* settings of the same config
# (the script prints the launch command), VLLM_BASE_URL pointing at it, and the private
# inputs TAGS_FILE and EXAMPLE_RUNS plus the .env paths described in README.md.
# Test evaluation is sealed and goes through evaluation/run_final.py only.
set -euo pipefail

config=${1:?usage: bash scripts/run_config.sh configs/<name>.env}
# shellcheck disable=SC1090
source "$config"

echo "Server launch on the VM (fresh process):"
echo "  source ~/vm/benchmark.env"
echo "  MAX_LEN=$SERVER_MAX_LEN MAX_SEQS=$SERVER_MAX_SEQS GPU_UTIL=0.965 bash ~/vm/serve.sh $SERVER_PRESET"

: "${VLLM_BASE_URL:?set VLLM_BASE_URL, e.g. http://127.0.0.1:8000/v1 through the IAP tunnel}"
: "${TAGS_FILE:?set TAGS_FILE to the frozen tags JSON}"
: "${EXAMPLE_RUNS:?set EXAMPLE_RUNS to the frozen training example runs}"
export VLLM_BASE_URL

name="${RUN_NAME:-$RUN_LABEL-$(date -u +%Y%m%dT%H%M%SZ)}"
# shellcheck disable=SC2086
uv run --locked python -m profiling.serving_bench run \
  --stage "$STAGE" --backend vllm --preset "$SERVER_PRESET" \
  --max-model-len "$SERVER_MAX_LEN" --cache-state "$CACHE_STATE" --threads "$THREADS" \
  $HARNESS_FLAGS \
  --tags-file "$TAGS_FILE" --examples-run "$EXAMPLE_RUNS" \
  --name "$name" --checkpoint
