#所有机器 
#更新
pip install --upgrade "volcengine-python-sdk[ark]"
pip install math-verify
pip install bytedes
pip install jieba sentence_transformers
# 更新
# cp /mnt/bn/deepresearch/verl/verl/workers/reward_manager/naive_batch.py verl/workers/reward_manager/naive_batch.py
# cp /mnt/bn/deepresearch4lf/verl/verl/workers/reward_manager/__init__.py verl/workers/reward_manager/__init__.py
# cp /mnt/bn/deepresearch4lf/verl/verl/trainer/ppo/reward.py verl/trainer/ppo/reward.py
# cp /mnt/bn/deepresearch4lf/verl/recipe/dapo/main_dapo.py recipe/dapo/main_dapo.py
# cp /mnt/bn/deepresearch4lf/verl/verl/utils/dataset/rl_dataset.py verl/utils/dataset/rl_dataset.py
source /opt/vllm-ascend-venv/bin/activate
set -x

export VLLM_ASCEND_ENABLE_NZ=0
export VLLM_ATTENTION_BACKEND=XFORMERS

python3 -m recipe.dapo.main_dapo \
    algorithm.adv_estimator=grpo \
    data.train_files=/mnt/bn/zhuzhanbiao1/xushuyang/rl/data/group-anchor_grpo_vars-sp13-1226-fix-markdownanchor/rl_dataset_ratio_0.3_train.parquet \
    data.val_files=/mnt/bn/zhuzhanbiao1/xushuyang/rl/data/group-anchor_grpo_vars-sp13-1226-fix-markdownanchor/rl_dataset_ratio_0.3_test.parquet \
    +data.apply_chat_template_kwargs='{enable_thinking:false}' \
    custom_reward_function.path=/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/verl/utils/reward_score/presale_pairwise_length_grpov3-1226.py \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=naive_batch \
    reward_model.use_reward_loop=False \
    data.max_prompt_length=14000 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    data.gen_batch_size=256 \
    data.train_batch_size=256 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.000 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=16 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.0 \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=10 \
    algorithm.filter_groups.metric=acc_plus_response_length_reward \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.path=/mnt/bn/zhuzhanbiao1/baoyaoyao/cpt/checkpoints/CPTV1.1-1sft_v3_merge_1219_mini_sp-1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode="token-mean" \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=16 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    trainer.logger=['console','wandb'] \
    trainer.resume_mode=auto \
    trainer.n_gpus_per_node=16 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=2 \
    trainer.save_freq=2 \
    trainer.total_epochs=2 \
    trainer.project_name=verl_presale \
    trainer.experiment_name=presale-dapo-zzb-qwen3-32B-v1.1-test \
    trainer.default_local_dir=/mnt/bn/zhuzhanbiao1/xushuyang/rl/checkpoints/presale-dapo-zzb-qwen3-32B-v1.1-test