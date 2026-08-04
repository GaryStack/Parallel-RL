#!/usr/bin/env bash
# Full-parameter GRPO counterpart to train_task_lora.sh.
set -euo pipefail

task=${1:?"usage: bash scripts/train/train_task_full.sh {math|science|code|logic}"}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT}
OUTPUT_ROOT=${OUTPUT_ROOT:-"$PWD/outputs"}
N_GPUS=${N_GPUS:-8}
TP_SIZE=${TP_SIZE:-2}
VERL_DIR=${VERL_DIR:-"${PWD}/../verl"}

case "$task" in
  math) train_file="$DATA_ROOT/math/train.parquet"; val_file="$DATA_ROOT/math/math500.parquet"; reward_file="$VERL_DIR/verl/utils/reward_score/deepscaler_reward.py"; batch_size=1024 ;;
  code) train_file="$DATA_ROOT/code/train.parquet"; val_file="$DATA_ROOT/code/livecodebench.parquet"; reward_file="$VERL_DIR/verl/utils/reward_score/code_reward.py"; batch_size=512 ;;
  logic) train_file="$DATA_ROOT/logic/train.parquet"; val_file="$DATA_ROOT/logic/test.parquet"; reward_file="$VERL_DIR/verl/utils/reward_score/kk.py"; batch_size=256 ;;
  science) train_file="$DATA_ROOT/science/train.parquet"; val_file="$DATA_ROOT/science/gpqa_diamond.parquet"; reward_file=${REWARD_FILE:-}; batch_size=128 ;;
  *) echo "unknown task: $task" >&2; exit 2 ;;
esac
[[ -f "$train_file" && -f "$val_file" ]] || { echo "missing data for $task" >&2; exit 1; }
[[ -f "$reward_file" ]] || { echo "set REWARD_FILE for science or provide the VERL reward file" >&2; exit 1; }

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo data.train_files="$train_file" data.val_files="$val_file" \
  data.train_batch_size="$batch_size" data.max_prompt_length=512 data.max_response_length=8192 \
  data.filter_overlong_prompts=True data.truncation=error data.shuffle=False \
  actor_rollout_ref.model.path="$MODEL_PATH" actor_rollout_ref.actor.optim.lr=3e-6 \
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" actor_rollout_ref.rollout.temperature=0.6 \
  actor_rollout_ref.rollout.top_p=0.95 actor_rollout_ref.rollout.n=16 \
  algorithm.use_kl_in_reward=False custom_reward_function.path="$reward_file" custom_reward_function.name=compute_score \
  trainer.logger='["console","wandb"]' trainer.project_name=parallel_rl_full_parameter \
  trainer.experiment_name="$task" trainer.n_gpus_per_node="$N_GPUS" trainer.nnodes=1 \
  trainer.default_local_dir="$OUTPUT_ROOT/$task" trainer.save_freq=10 trainer.test_freq=10 trainer.total_epochs=1
