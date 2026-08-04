#!/usr/bin/env bash
# Launch independent task jobs. Example: TASK_GPU_MAP='math=0,1 code=2,3 logic=4,5'.
set -euo pipefail
TASK_GPU_MAP=${TASK_GPU_MAP:?set TASK_GPU_MAP, e.g. 'math=0,1 code=2,3 logic=4,5'}
PARAMETERIZATION=${PARAMETERIZATION:-lora}
script_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
for assignment in $TASK_GPU_MAP; do
  task=${assignment%%=*}
  devices=${assignment#*=}
  echo "launching $task on CUDA_VISIBLE_DEVICES=$devices"
  CUDA_VISIBLE_DEVICES="$devices" TASK="$task" bash "$script_root/scripts/train/run_strategy.sh" single_task "$PARAMETERIZATION" &
done
wait
