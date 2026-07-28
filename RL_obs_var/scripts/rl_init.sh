# 强化学习pd初始化测试

mkdir -p /root/autodl-tmp/tmp
export TMPDIR=/root/autodl-tmp/tmp
for init in "normal" ; do
  echo "===== Running num_samples=${init} ====="
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4  /root/autodl-tmp/prune_sd3/RL_obs/lib/dist_sd_medium.py \
        --model_path  /root/autodl-tmp/modelscope_models/sd3medium \
        --prune_method rl_OBS_Diff_Structured \
        --seed 24432 \
        --sparsity_ratio 0.10 \
        --sparsity_type rl_structured \
        --timestep_weight_strategy log_decrease \
        --timestep_min_weight 0.8 \
        --timestep_max_weight 1.2 \
        --minlayer 0 \
        --maxlayer 23 \
        --dataset gcc3m \
        --num_samples 50 \
        --num_inference_steps 10 \
        --batch_size 5 \
        --height 512 \
        --width 512 \
        --guidance_scale 7.0 \
        --num_pruned_groups 2 \
        --save_model /root/autodl-tmp/prune_sd3/save_model/${init} \
        --demo_evaluate \
        --demo_dir OBS_Diff_Structured_test.png \
        --prune_num 1 \
        --norm_dataset gcc3m \
        --task_dataset task_aware_cat \
        --rl_sample_num 8 \
        --noise_var 0.04 \
        --init ${init} \
        --lambda1 1.0 \
        --lambda2 1.0 \
        --lambda3 1.0 \
        --gamma1 0.2 \
        --gamma2 0.8 \
        
    echo "===== Finished num_samples=${init} ====="

done