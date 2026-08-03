#!/usr/bin/env bash
# Launch one independent GRPO task. Run this script once per task on separate GPU sets.
set -euo pipefail

task=${1:?"usage: bash scripts/train_task.sh {math|science|code|logic}"}
MODEL_PATH=${MODEL_PATH:?"set MODEL_PATH to a Hugging Face model directory"}
DATA_ROOT=${DATA_ROOT:?"set DATA_ROOT to the directory containing task parquet files"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"$PWD/outputs"}
N_GPUS=${N_GPUS:-2}
TP_SIZE=${TP_SIZE:-$N_GPUS}
VERL_DIR=${VERL_DIR:-"${PWD}/../verl"}

case "$task" in
  math)
    train_file="$DATA_ROOT/math/train.parquet"
    val_file="$DATA_ROOT/math/math500.parquet"
    reward_file="$VERL_DIR/verl/utils/reward_score/deepscaler_reward.py"
    batch_size=1024
    ;;
  code)
    train_file="$DATA_ROOT/code/train.parquet"
    val_file="$DATA_ROOT/code/livecodebench.parquet"
    reward_file="$VERL_DIR/verl/utils/reward_score/code_reward.py"
    batch_size=512
    ;;
  logic)
    train_file="$DATA_ROOT/logic/train.parquet"
    val_file="$DATA_ROOT/logic/test.parquet"
    reward_file="$VERL_DIR/verl/utils/reward_score/kk.py"
    batch_size=256
    ;;
  science)
    echo "The science verifier/data recipe is marked for a follow-up release. Set REWARD_FILE explicitly to run it." >&2
    train_file="$DATA_ROOT/science/train.parquet"
    val_file="$DATA_ROOT/science/gpqa_diamond.parquet"
    reward_file=${REWARD_FILE:-}
    batch_size=128
    ;;
  *) echo "unknown task: $task" >&2; exit 2 ;;
esac

[[ -f "$train_file" ]] || { echo "missing training data: $train_file" >&2; exit 1; }
[[ -f "$val_file" ]] || { echo "missing validation data: $val_file" >&2; exit 1; }
[[ -n "$reward_file" && -f "$reward_file" ]] || { echo "missing reward function: ${reward_file:-<unset>}" >&2; exit 1; }

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$train_file" data.val_files="$val_file" \
  data.train_batch_size="$batch_size" data.max_prompt_length=512 data.max_response_length=8192 \
  data.filter_overlong_prompts=True data.truncation=error data.shuffle=False \
  actor_rollout_ref.model.path="$MODEL_PATH" actor_rollout_ref.model.lora_rank=64 actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.actor.optim.lr=3e-6 actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" \
  actor_rollout_ref.rollout.temperature=0.6 actor_rollout_ref.rollout.top_p=0.95 actor_rollout_ref.rollout.n=16 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True algorithm.use_kl_in_reward=False \
  custom_reward_function.path="$reward_file" custom_reward_function.name=compute_score \
  trainer.logger='["console","wandb"]' trainer.project_name=parallel_rl trainer.experiment_name="$task" \
  trainer.n_gpus_per_node="$N_GPUS" trainer.nnodes=1 trainer.default_local_dir="$OUTPUT_ROOT" \
  trainer.save_freq=10 trainer.test_freq=10 trainer.total_epochs=1
