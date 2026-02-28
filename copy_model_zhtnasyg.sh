checkpoint_dir="/mnt/bn/zhuzhanbiao1/xushuyang/rl/checkpoints/"
model_name="presale-dapo-zzb-qwen3-4b-M8"
step_fsdp_path="global_step_36"

local_dir="${checkpoint_dir}/${model_name}/${step_fsdp_path}/actor"
target_dir="${checkpoint_dir}/${model_name}/${step_fsdp_path}/actor/huggingface"

zhtnasyg_path="/mnt/bn/zhtnasyg/baoyaoyao/model/RL/checkpoints/${model_name}/${step_fsdp_path}/actor/"

mkdir -p ${zhtnasyg_path}
cp -r ${target_dir} ${zhtnasyg_path}
