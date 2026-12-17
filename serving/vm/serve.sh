#!/usr/bin/env bash
# Start the vLLM OpenAI-compatible server for one experiment preset (run on the VM, inside tmux).
#
#     bash ~/vm/serve.sh base        # BF16, prefix caching OFF   (configuration 0: the baseline)
#     bash ~/vm/serve.sh prefix      # BF16, prefix caching ON    (configuration 1)
#     bash ~/vm/serve.sh fp8         # FP8 weights (online), prefix caching ON   (configuration 3)
#     bash ~/vm/serve.sh fp8-no-prefix # FP8 weights (online), prefix caching OFF (FP8 ABBA arm)
#     bash ~/vm/serve.sh mtp         # BF16 + MTP speculative decoding, prefix caching ON   (configuration 4)
#     bash ~/vm/serve.sh mtp-no-prefix # BF16 + MTP, prefix caching OFF
#     bash ~/vm/serve.sh fp8-mtp     # both
#     bash ~/vm/serve.sh selective-fp8-mtp-no-prefix # FP8 target linears, BF16 GDN and MTP, prefix OFF
#     bash ~/vm/serve.sh mtp-fp8-kv  # BF16 weights + FP8 attention KV + MTP, prefix caching ON
#
# Environment overrides: MAX_LEN (default 65536), GPU_UTIL (0.92), MAX_SEQS (16),
# MAX_NUM_BATCHED_TOKENS (unset uses the vLLM scheduler default),
# ATTENTION_BACKEND (sets both the target and MTP draft backends; unset uses auto selection),
# DISABLE_CUDA_GRAPH=1 (diagnostic, leaves torch.compile enabled),
# SPEC_TOKENS (1), PROFILE=1 (enables /start_profile and /stop_profile, traces in ~/traces),
# PROFILE_ITERATIONS (128 engine iterations per torch trace),
# NSYS=1 (run the server under Nsight Systems; stop it with Ctrl-C to write ~/nsys/<preset>.nsys-rep).
#
# The server listens on 127.0.0.1:8000 only; reach it through the SSH tunnel.
# The exact command line is saved to ~/serve_logs/<preset>-<time>.cmd next to the log.
set -euo pipefail

PRESET="${1:-base}"
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
SERVED="${SERVED:-qwen3.5-9b}"     # the harness calls it as --task-model vllm/qwen3.5-9b
MAX_LEN="${MAX_LEN:-65536}"         # ~22k prompt + up to 32k output per call
GPU_UTIL="${GPU_UTIL:-0.92}"
MAX_SEQS="${MAX_SEQS:-16}"
SPEC_TOKENS="${SPEC_TOKENS:-1}"

# shellcheck disable=SC1091
source "$HOME/vllm-env/bin/activate"
if [ -n "${EXPECT_TORCH:-}" ]; then
    python - <<'PY'
import os
import torch
import vllm

actual = (vllm.__version__.split("+")[0], torch.__version__, torch.version.cuda)
expected = (os.environ["VLLM_VERSION"], os.environ["EXPECT_TORCH"], os.environ["EXPECT_TORCH_CUDA"])
if actual != expected or not torch.cuda.is_available():
    raise SystemExit(f"Unexpected or unavailable CUDA stack: {actual}; expected {expected}")
print(f"Serving stack: {actual}")
PY
fi
# FlashInfer's sampling kernel is JIT-compiled with the system CUDA toolkit, which does not match the
# wheel's CUDA (13.2) on this image, so the build fails at start-up. Use vLLM's PyTorch sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

ARGS=(serve "$MODEL"
      --served-model-name "$SERVED"
      --host 127.0.0.1 --port 8000
      --max-model-len "$MAX_LEN"
      --gpu-memory-utilization "$GPU_UTIL"
      --max-num-seqs "$MAX_SEQS"
      --reasoning-parser qwen3
      --limit-mm-per-prompt '{"image": 0, "video": 0}'   # text only: frees the vision encoder's memory budget
      --generation-config "${GENERATION_CONFIG:-auto}")

if [ -n "${MAX_NUM_BATCHED_TOKENS:-}" ]; then
    ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi
if [ -n "${ATTENTION_BACKEND:-}" ]; then
    ARGS+=(--attention-backend "$ATTENTION_BACKEND")
fi
if [ "${DISABLE_CUDA_GRAPH:-0}" = 1 ]; then
    ARGS+=(--compilation-config '{"cudagraph_mode":"NONE"}')
fi

if [ -n "${MODEL_REVISION:-}" ]; then
    ARGS+=(--revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION" --dtype bfloat16 --seed 0)
fi

case "$PRESET" in
    base)     ARGS+=(--no-enable-prefix-caching) ;;
    prefix)   ARGS+=(--enable-prefix-caching) ;;
    fp8)      ARGS+=(--enable-prefix-caching --quantization fp8) ;;
    fp8-no-prefix) ARGS+=(--no-enable-prefix-caching --quantization fp8) ;;
    mtp|mtp-no-prefix|fp8-mtp|mtp-fp8-kv|selective-fp8-mtp-no-prefix)
        if [[ "$PRESET" == *-no-prefix ]]; then
            ARGS+=(--no-enable-prefix-caching)
        else
            ARGS+=(--enable-prefix-caching)
        fi
        if [ "$PRESET" = fp8-mtp ]; then
            ARGS+=(--quantization fp8)
        elif [ "$PRESET" = mtp-fp8-kv ]; then
            ARGS+=(--kv-cache-dtype fp8)
        elif [ "$PRESET" = selective-fp8-mtp-no-prefix ]; then
            ARGS+=(--quantization fp8_per_tensor --quantization-config
                '{"ignore":["re:^(.*\\.)?linear_attn\\..*$","re:^(.*\\.)?lm_head$","re:^(.*\\.)?mtp\\..*$"]}')
        fi
        SPEC_CONFIG="{\"method\": \"mtp\", \"num_speculative_tokens\": $SPEC_TOKENS"
        if [[ "$PRESET" == *-no-prefix ]] && [ -n "${MODEL_REVISION:-}" ]; then
            SPEC_CONFIG+=", \"revision\": \"$MODEL_REVISION\""
        fi
        if [ -n "${ATTENTION_BACKEND:-}" ]; then
            SPEC_CONFIG+=", \"attention_backend\": \"$ATTENTION_BACKEND\""
        fi
        ARGS+=(--speculative-config "${SPEC_CONFIG}}")
        ;;
    *) echo "unknown preset: $PRESET"; exit 1 ;;
esac

if [ "${PROFILE:-0}" = "1" ]; then
    TRACE_DIR="$HOME/traces/$PRESET-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$TRACE_DIR"
    PROFILER_CONFIG=$(python - "$TRACE_DIR" "${PROFILE_ITERATIONS:-128}" <<'PY'
import json
import sys

print(json.dumps({
    "profiler": "torch",
    "torch_profiler_dir": sys.argv[1],
    "max_iterations": int(sys.argv[2]),
    "ignore_frontend": True,
    "torch_profiler_with_stack": False,
}))
PY
    )
    ARGS+=(--profiler-config "$PROFILER_CONFIG")
fi

mkdir -p "$HOME/serve_logs" "$HOME/nsys"
STAMP="$PRESET-$(date +%Y%m%d-%H%M%S)"
printf '%q ' vllm "${ARGS[@]}" > "$HOME/serve_logs/$STAMP.cmd"; echo >> "$HOME/serve_logs/$STAMP.cmd"
echo "preset=$PRESET  log: ~/serve_logs/$STAMP.log"

if [ "${NSYS:-0}" = "1" ]; then
    nsys profile -o "$HOME/nsys/$STAMP" --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
        --force-overwrite=true vllm "${ARGS[@]}" 2>&1 | tee "$HOME/serve_logs/$STAMP.log"
else
    vllm "${ARGS[@]}" 2>&1 | tee "$HOME/serve_logs/$STAMP.log"
fi
