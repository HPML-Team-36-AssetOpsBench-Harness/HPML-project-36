#!/usr/bin/env bash
# Final configuration (R0 + A3 + A5, 32K) on Validation. See configs/optimized_final.env.
exec bash "$(dirname "$0")/run_config.sh" "$(dirname "$0")/../configs/optimized_final.env"
