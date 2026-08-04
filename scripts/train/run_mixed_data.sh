#!/usr/bin/env bash
# Mixed-data SFT/GRPO template. Supply one mixed parquet and a reward function.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
TRAIN_FILE=${TRAIN_FILE:?set TRAIN_FILE}
VAL_FILE=${VAL_FILE:?set VAL_FILE}
REWARD_FILE=${REWARD_FILE:?set REWARD_FILE}
OUTPUT_ROOT=${OUTPUT_ROOT:-"$PWD/outputs/mixed_data"}
N_GPUS=${N_GPUS:-8}
PARAMETERIZATION=${PARAMETERIZATION:-lora}
[[ -f "$TRAIN_FILE" && -f "$VAL_FILE" && -f "$REWARD_FILE" ]] || { echo "missing TRAIN_FILE, VAL_FILE, or REWARD_FILE" >&2; exit 1; }

extra=()
if [[ "$PARAMETERIZATION" == lora ]]; then
  extra+=(actor_rollout_ref.model.lora_rank=64 actor_rollout_ref.model.lora_alpha=32)
elif [[ "$PARAMETERIZATION" != full ]]; then
  echo "PARAMETERIZATION must be lora or full" >&2; exit 2
fi

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo data.train_files="$TRAIN_FILE" data.val_files="$VAL_FILE" \
  data.train_batch_size="${TRAIN_BATCH_SIZE:-128}" data.max_prompt_length=512 data.max_response_length=8192 \
  data.filter_overlong_prompts=True data.truncation=error data.shuffle=True \
  actor_rollout_ref.model.path="$MODEL_PATH" "${extra[@]}" \
  actor_rollout_ref.actor.optim.lr=3e-6 actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=0.6 actor_rollout_ref.rollout.top_p=0.95 actor_rollout_ref.rollout.n=16 \
  algorithm.use_kl_in_reward=False custom_reward_function.path="$REWARD_FILE" custom_reward_function.name=compute_score \
  trainer.logger='["console","wandb"]' trainer.project_name=parallel_rl_mixed_data \
  trainer.experiment_name="${PARAMETERIZATION}_mixed" trainer.n_gpus_per_node="$N_GPUS" trainer.nnodes=1 \
  trainer.default_local_dir="$OUTPUT_ROOT" trainer.save_freq=10 trainer.test_freq=10 trainer.total_epochs=1
