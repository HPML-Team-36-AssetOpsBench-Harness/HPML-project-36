#!/usr/bin/env bash
# Run as a Slurm job with afternotok:<previous job ID>.
set -e
source /etc/profile
set -uo pipefail
root=${HPML_ROOT:-"$HOME/hpml-stirrup"}
previous=$1
state=$(sacct -X -j "$previous" -n -P -o State | head -1)
case "$state" in
  TIMEOUT|PREEMPTED|NODE_FAIL) ;;
  *) echo "Previous job $previous ended in $state; inspect its log."; exit 0 ;;
esac
cd "$root"
test ! -s results/qwen3-4b-fmsr-seed0/test.json || exit 0
sbatch --parsable --dependency="afternotok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
  -A edu -p short -c 16 --mem=32G -t 12:00:00 -J stirrup-resume -o experiment-%j.log \
  experiment/scripts/insomnia_resume.sh "$SLURM_JOB_ID"
exec bash experiment/scripts/insomnia_stirrup.sh
