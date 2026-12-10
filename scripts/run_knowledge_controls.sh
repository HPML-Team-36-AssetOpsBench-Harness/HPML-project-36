#!/usr/bin/env bash
# Same-knowledge controls for label-once, through a hosted API (no local model server).
#
#     MODEL=tokenrouter/qwen/qwen3.5-9b TAGS_FILE=/private/tags.json bash scripts/run_knowledge_controls.sh
#
# Runs on Validation (default) with REPEATS runs per scenario:
#   1. direct  : every note with its MaintIE tags in one prompt, the model answers directly
#                (harness/direct.py, --program direct --direct-knowledge tags)
#   2. stirrup : the AssetOpsBench stirrup agent with the same knowledge: the MaintIE reference and
#                guidelines in its system prompt, the tags as knowledge/maintie_tags.json in its code
#                workspace (STIRRUP_KNOWLEDGE_DIR, needs the fork's stirrup knowledge support)
#   3. ours    : label-once with the frozen harness flags on the same API model, for a matched
#                comparison (only when EXAMPLE_RUNS is set)
# Choose with ONLY=direct|stirrup|ours. Needs the .env paths from README.md (SCENARIO_DATA_DIR,
# ASSETOPSBENCH_DIR, HARNESS_OUT_DIR) and TOKENROUTER_API_KEY / TOKENROUTER_BASE_URL.
# Stirrup also needs CouchDB up and the code-track Docker image (STIRRUP_CODE_IMAGE, default assetops-code).
set -euo pipefail

: "${TAGS_FILE:?set TAGS_FILE to the frozen tags JSON}"
MODEL=${MODEL:-tokenrouter/qwen/qwen3.5-9b}
SPLIT=${SPLIT:-val}
REPEATS=${REPEATS:-2}
REASONING=${REASONING:-off}       # off: thinking off, as the frozen configuration
THREADS=${THREADS:-2}
ONLY=${ONLY:-all}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
TAG=${RUN_TAG:-$(basename "$MODEL")-$STAMP}

set -a
# shellcheck disable=SC1091
[ -f .env ] && source .env
set +a
: "${HARNESS_OUT_DIR:?set HARNESS_OUT_DIR in .env}"
: "${ASSETOPSBENCH_DIR:?set ASSETOPSBENCH_DIR in .env}"
: "${SCENARIO_DATA_DIR:?set SCENARIO_DATA_DIR in .env}"

common=(--split "$SPLIT" --task-model "$MODEL" --temperature 0 --reasoning "$REASONING"
        --max-tokens 32000 --repeats "$REPEATS" --threads "$THREADS" --tags-file "$TAGS_FILE" --scheme-examples)

if [[ $ONLY == all || $ONLY == direct ]]; then
  uv run python -m harness.run --program direct --direct-knowledge tags "${common[@]}" --name "control-direct-tags-$TAG"
fi

if [[ $ONLY == all || $ONLY == ours ]] && [[ -n ${EXAMPLE_RUNS:-} ]]; then
  # The frozen label-once flags (profiling/serving_bench.py) without the vLLM-only transport and caps.
  uv run python -m harness.run --program label_once --explore-rounds 2 --review-rounds 0 --tag-check \
    --robust-code --worked-examples 3 --exact-samples --literal-check --helpers --examples-run "$EXAMPLE_RUNS" \
    "${common[@]}" --name "control-ours-$TAG"
fi

if [[ $ONLY == all || $ONLY == stirrup ]]; then
  root="$HARNESS_OUT_DIR/control-stirrup-tags-$TAG"
  pack="$root/knowledge"
  uv run python -m harness.knowledge_pack --level tags --tags-file "$TAGS_FILE" --scheme-examples --out "$pack"
  ids="$root/ids.txt"
  uv run python -c "from evaluation.scenario import load_split; print('\n'.join(load_split('$SPLIT')))" > "$ids"
  runs=()
  for ((rep = 0; rep < REPEATS; rep++)); do
    traj="$root/rep$rep"
    (cd "$ASSETOPSBENCH_DIR" && \
      STIRRUP_KNOWLEDGE_DIR="$pack" STIRRUP_REASONING_OFF=$([[ $REASONING == off ]] && echo 1 || echo 0) \
      uv run python -m benchmark.scenario_suite_runner --agent_name stirrup_agent --model-id "$MODEL" \
        --temperature 0 --scenario-ids "$ids" --scenario-root "$SCENARIO_DATA_DIR" \
        --trajectory-root "$traj" --reports-root "$root/reports$rep" --no-evaluate --continue-on-error)
    runs+=("$traj")
  done
  uv run python -m evaluation.score_trajectories --name "control-stirrup-tags-$TAG/scored" --runs "${runs[@]}"
fi
