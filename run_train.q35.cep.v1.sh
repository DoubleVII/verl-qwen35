#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}"

export FLA_TILELANG="${FLA_TILELANG:-1}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export NCCL_IBEXT_DISABLE="${NCCL_IBEXT_DISABLE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-/home/yangs/wandb_logs}"

TRAIN_DIR=/home/nfs06/yangs/data/parquet_data/training_data/candidate_error_prediction.candidate.qwen35.oss_legacy.verl
TRAIN_FILES="[\
\"${TRAIN_DIR}/tower_all.oss_notes.difficulty5.subset2000.parquet\",\
\"${TRAIN_DIR}/tower_all.oss_notes.difficulty_lt5.subset2000.parquet\",\
\"${TRAIN_DIR}/ltb_v1_dev.parquet\"]"
VAL_FILES="[\
\"${TRAIN_DIR}/seedx_challenge_enzh.subset100.parquet\",\
\"${TRAIN_DIR}/seedx_challenge_zhen.subset100.parquet\",\
\"${TRAIN_DIR}/ltb_v1_eval.subset300.parquet\",\
\"${TRAIN_DIR}/wmt23_zhen.subset100.parquet\",\
\"${TRAIN_DIR}/wmt24pp_en_zh.subset100.parquet\"]"
ACTOR_MODEL_PATH=${ACTOR_MODEL_PATH:-/home/nfs06/yangs/LLM/Qwen/Qwen3.5-4B}
DEFAULT_LOCAL_DIR=${DEFAULT_LOCAL_DIR:-/home/zfs01/yangs/ckpt/Qwen/Qwen3.5-4B/verl/cep/unmerged/v1}

DATA=(
  "data.train_files=${TRAIN_FILES}"
  "data.val_files=${VAL_FILES}"
  data.train_batch_size=256
  data.val_batch_size=256
  data.max_prompt_length=3200
  data.max_response_length=2000
  data.filter_overlong_prompts=True
  data.shuffle=True
  data.truncation=error
  +data.apply_chat_template_kwargs.enable_thinking=False
)
ACTOR=(
  "actor_rollout_ref.model.path='${ACTOR_MODEL_PATH}'"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1
  actor_rollout_ref.actor.optim.lr=1e-5
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant
  actor_rollout_ref.actor.optim.min_lr_ratio=null
  actor_rollout_ref.actor.optim.lr_warmup_steps=-1
  actor_rollout_ref.actor.ppo_mini_batch_size=128
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32
  actor_rollout_ref.actor.shuffle=True
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.policy_loss.loss_mode=gspo
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
  actor_rollout_ref.actor.clip_ratio_low=0.0003
  actor_rollout_ref.actor.clip_ratio_high=0.0004
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.ref.strategy=fsdp2
)
ROLLOUT=(
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6
  actor_rollout_ref.rollout.calculate_log_probs=False
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=128
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.n=8
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0
  actor_rollout_ref.rollout.val_kwargs.top_p=0.9
  actor_rollout_ref.rollout.val_kwargs.top_k=-1
  actor_rollout_ref.rollout.val_kwargs.do_sample=True
)
REWARD=(
  reward.reward_manager.name=naive
  reward.reward_model.enable=False
  "reward.custom_reward_function.path='${SCRIPT_DIR}/reward_utils/candidate_error_prediction_reward.py'"
  reward.custom_reward_function.name=compute_score
  +reward.custom_reward_function.reward_kwargs.localization_metric=f2
  +reward.custom_reward_function.reward_kwargs.calibration_weight=0.3
  +reward.custom_reward_function.reward_kwargs.miss_penalty_weight=1.0
  +reward.custom_reward_function.reward_kwargs.score_scale_factor=1.0
)
TRAINER=(
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  algorithm.norm_adv_by_std_in_grpo=False
  trainer.use_v1=True
  trainer.v1.trainer_mode=sync
  trainer.logger='[console,wandb]'
  trainer.project_name=cep_verl
  trainer.experiment_name=qwen3.5-4b.cep.v1
  trainer.n_gpus_per_node=2
  trainer.nnodes=1
  trainer.val_before_train=True
  trainer.log_val_generations=4
  trainer.save_freq=100
  trainer.test_freq=10
  trainer.resume_mode=auto
  trainer.total_epochs=10
  "trainer.default_local_dir='${DEFAULT_LOCAL_DIR}'"
)

exec "${SCRIPT_DIR}/.venv/bin/python" -u -m verl.trainer.main_ppo \
  "${DATA[@]}" "${ACTOR[@]}" "${ROLLOUT[@]}" "${REWARD[@]}" "${TRAINER[@]}" \
  +ray_kwargs.ray_init.address=local "$@"
