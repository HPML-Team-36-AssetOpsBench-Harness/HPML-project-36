#!/usr/bin/env bash
# Log GPU utilization, memory and power twice a second to ~/gpu_logs/<name>.csv (run on the VM,
# in a second tmux window, for the length of one benchmark run). Stop with Ctrl-C.
#
#     bash ~/vm/gpu_log.sh base_val_r1
#
# Copy it back afterwards:  gcloud compute scp --tunnel-through-iap hpml-vllm:gpu_logs/base_val_r1.csv .
set -euo pipefail
NAME="${1:?usage: gpu_log.sh <run-name>}"
mkdir -p "$HOME/gpu_logs"
OUT="$HOME/gpu_logs/$NAME.csv"
echo "writing $OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,sm_clock,mem_clock \
    --format=csv,nounits -lms 500 > "$OUT"
