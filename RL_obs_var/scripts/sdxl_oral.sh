#!/usr/bin/env bash

# 基础参数（不变的）
BASE_ARGS=(
    --model_path /root/autodl-tmp/modelscope_models/sdxl
    --device cuda:0
    --sparsity_type structured
    --dataset gcc3m
    --minlayer 0
    --num_samples 50
    --num_inference_steps 25
    --guidance_scale 7.0
    --save_model /root/autodl-tmp/prune_sd3/save_model/oral_sdxl
    --num_pruned_groups 4
    --percdamp 0.01
    --timestep_weight_strategy log_decrease
    --timestep_min_weight 0.8
    --timestep_max_weight 1.2
    --batch_size 4
    --seed 24432
    --height 1024
    --width 1024
    --demo_evaluate
)

# 循环 sparsity_ratio: 0.1, 0.2, 0.3, ..., 0.9
for ratio in $(seq 0.1 0.1 0.9); do
    echo "========================================="
    echo "正在运行 sparsity_ratio = $ratio"
    echo "========================================="
    
    python /root/autodl-tmp/prune_sd3/RL_obs/lib/sdxl_oral_main.py \
        "${BASE_ARGS[@]}" \
        --sparsity_ratio "$ratio"
done

echo "全部完成！"