mkdir -p /root/autodl-tmp/tmp
export TMPDIR=/root/autodl-tmp/tmp
CUDA_VISIBLE_DEVICES=0,1,2,3,4 torchrun --nproc_per_node=5  prune_sd3/RL_obs/lib/dist_sd_medium.py \
    --model_path  /root/autodl-tmp/prune_total/sd3-medium-diffusers \
    --prune_method rl_OBS_Diff_Structured \
    --seed 24432 \
    --sparsity_ratio 0.80 \
    --sparsity_type rl_structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 \
    --maxlayer 23 \
    --dataset gcc3m \
    --num_samples 50 \
    --num_inference_steps 25 \
    --batch_size 5 \
    --height 512 \
    --width 512 \
    --guidance_scale 7.0 \
    --num_pruned_groups 4 \
    --save_model /root/autodl-tmp/prune_total/save_model \
    --demo_evaluate \
    --demo_dir OBS_Diff_Structured_test.png \
    --prune_num 1 \
    --norm_dataset gcc3m \
    --task_dataset task_aware \
    --rl_sample_num 15 \