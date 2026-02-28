source /opt/vllm-ascend-venv/bin/activate

# pip install jieba sentence_transformers

set -x

# 环境变量设置
export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export TORCHDYNAMO_VERBOSE=1

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/mnt/bn/zhuzhanbiao1/xushuyang/rl/open_verl/data/presale_grpo_v1.3-full/rl/train.parquet \
    data.val_files=/mnt/bn/zhuzhanbiao1/xushuyang/rl/open_verl/data/presale_grpo_v1.3-full/rl/test.parquet \
    +data.apply_chat_template_kwargs='{enable_thinking:false}' \
    data.train_batch_size=512 \
    data.max_prompt_length=15000 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    actor_rollout_ref.model.path=/mnt/bn/zhuzhanbiao1/baoyaoyao/cpt/checkpoints/SFT_general_27k_presale_3k_cptStage2_hqFeatDialog1.8B+hqEcom1.8B+sftNeog0.2B+pss0.06B+ift1.3B_Qwen3-4B \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=15000 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=8 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32650 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.prompt_length=15000 \
    actor_rollout_ref.rollout.response_length=256 \
    actor_rollout_ref.rollout.max_model_len=16384 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=8 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    algorithm.use_kl_in_reward=False \
    trainer.device=npu \
    trainer.critic_warmup=0 \
    trainer.logger='["console", "wandb"]' \
    trainer.project_name='verl_example' \
    trainer.experiment_name='xsy_test' \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=16 \
    trainer.nnodes=1 \
    trainer.save_freq=2 \
    trainer.test_freq=2 \
    trainer.default_local_dir=/mnt/bn/zhuzhanbiao1/xushuyang/rl/checkpoints/presale-dapo-xsy-test \
    trainer.total_epochs=3 \
    custom_reward_function.path=/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/recipe/scs/presale_agent_v5_without_rank_db1.5_debug.py \
    custom_reward_function.name=group_compute_score \
    reward_model.reward_manager=group_naive_multithread \
    reward_model.use_reward_loop=False