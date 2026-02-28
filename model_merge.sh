source /opt/vllm-ascend-venv/bin/activate

checkpoint_dir="/mnt/bn/zhuzhanbiao1/xushuyang/rl/checkpoints"
model_name="presale-dapo-zzb-qwen3-4b-M8"
step_fsdp_path="global_step_18"

local_dir="${checkpoint_dir}/${model_name}/${step_fsdp_path}/actor"
target_dir="${checkpoint_dir}/${model_name}/${step_fsdp_path}/actor/huggingface"
echo "local_dir: ${local_dir}"
echo "target_dir: ${target_dir}"

zhtnasyg_path="/mnt/bn/zhtnasyg/baoyaoyao/model/RL/checkpoints/${model_name}/${step_fsdp_path}/actor/"
echo "zhtnasyg_path: ${zhtnasyg_path}"

# requires Python 3.10 or later 否则会报语法错误
python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir ${local_dir} \
    --target_dir ${target_dir}
