#!/usr/bin/env bash
# Matrix entry point: single_task, mixed_data, multi_stage, parallel, adapted.
set -euo pipefail
strategy=${1:?"usage: run_strategy.sh {single_task|mixed_data|multi_stage|parallel|adapted} [lora|full]"}
parameterization=${2:-lora}
script_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
case "$parameterization" in
  lora) task_launcher="$script_root/scripts/train/train_task_lora.sh" ;;
  full) task_launcher="$script_root/scripts/train/train_task_full.sh" ;;
  *) echo "parameterization must be lora or full" >&2; exit 2 ;;
esac

case "$strategy" in
  single_task) [[ -n "${TASK:-}" ]] || { echo "set TASK=math|science|code|logic" >&2; exit 2; }; exec "$task_launcher" "$TASK" ;;
  mixed_data) exec bash "$script_root/scripts/train/run_mixed_data.sh" ;;
  multi_stage) exec bash "$script_root/scripts/train/run_stage_sequence.sh" ;;
  parallel) exec bash "$script_root/scripts/train/run_parallel_tasks.sh" ;;
  adapted) echo "Merge the parallel checkpoints, set TRAIN_FILE to a 5% adaptation subset, then run scripts/train/run_mixed_data.sh."; exit 0 ;;
  *) echo "unknown strategy: $strategy" >&2; exit 2 ;;
esac
