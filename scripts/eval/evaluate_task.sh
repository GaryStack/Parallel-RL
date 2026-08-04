#!/usr/bin/env bash
# Thin wrapper around an installed evaluator (lighteval/LiveCodeBench/Logic-RL).
set -euo pipefail
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
EVAL_TASK=${EVAL_TASK:?set EVAL_TASK, e.g. math500}
EVAL_CMD=${EVAL_CMD:?set EVAL_CMD, e.g. 'python -m lighteval'}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/eval_results/$EVAL_TASK"}
mkdir -p "$OUTPUT_DIR"

echo "Model: $MODEL_PATH"
echo "Task: $EVAL_TASK"
echo "Sampling: temperature=${TEMPERATURE:-0.6}, top_p=${TOP_P:-0.95}, max_new_tokens=${MAX_NEW_TOKENS:-8192}"
echo "Running external evaluator; its own task/license instructions apply."
read -r -a eval_command <<< "$EVAL_CMD"
"${eval_command[@]}" --model "$MODEL_PATH" --task "$EVAL_TASK" --output_dir "$OUTPUT_DIR"
