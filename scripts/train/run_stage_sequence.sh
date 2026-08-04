#!/usr/bin/env bash
# Sequential multi-stage template. Each task must export its next HF checkpoint.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the initial/base checkpoint}
TASK_ORDER=${TASK_ORDER:-"math science code logic"}
STAGE_MODEL_TEMPLATE=${STAGE_MODEL_TEMPLATE:?set STAGE_MODEL_TEMPLATE, e.g. outputs/{task}/merged_model}
launcher=${PARAMETERIZATION:-lora}
script_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
for task in $TASK_ORDER; do
  echo "=== stage: $task; input: $MODEL_PATH ==="
  MODEL_PATH="$MODEL_PATH" TASK="$task" bash "$script_root/scripts/train/run_strategy.sh" single_task "$launcher"
  next_model=${STAGE_MODEL_TEMPLATE//\{task\}/$task}
  [[ -d "$next_model" ]] || { echo "expected stage checkpoint not found: $next_model" >&2; exit 1; }
  MODEL_PATH="$next_model"
done
