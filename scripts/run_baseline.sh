#!/usr/bin/env bash
# Baseline R0 on Validation. See configs/baseline_r0.env.
exec bash "$(dirname "$0")/run_config.sh" "$(dirname "$0")/../configs/baseline_r0.env"
