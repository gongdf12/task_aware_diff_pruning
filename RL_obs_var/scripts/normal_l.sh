# 归一化测试，lambda
configs=(
  "1.0 1.0 1.0"
  "2.0 1.0 1.0"
  "1.0 2.0 1.0"
  "1.0 1.0 2.0"
  "0.5 1.0 1.0"
)

for cfg in "${configs[@]}"; do
  read lambda1 lambda2 lambda3 <<< "$cfg"
  tag="l1_${lambda1}_l2_${lambda2}_l3_${lambda3}"

  echo "===== Running lambda1=${lambda1}, lambda2=${lambda2}, lambda3=${lambda3} ====="

  python /root/autodl-tmp/prune_sd3/RL_obs/lib/sd_medium_main.py \
    --model_path /root/autodl-tmp/modelscope_models/sdmedium \
    --model_family sd3 \
    --concept_path /root/autodl-tmp/prune_sd3/save_model/sd3medium \
    --output_dir /root/autodl-tmp/prune_sd3/save_model/sd3medium/${tag} \
    --device cuda:0 \
    --json_path /root/autodl-tmp/prune_sd3/save_model/sd3medium/${tag} \
    --minlayer 0 \
    --maxlayer 23 \
    --norm_dataset gcc3m \
    --task_dataset task_aware_cat \
    --seed 24432 \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --batch_size 4 \
    --height 1024 \
    --width 1024 \
    --num_inference_steps 25 \
    --guidance_scale 7.0 \
    --num_pruned_groups 4 \
    --num_samples 50 \
    --sparsity_ratio 0.1 \
    --sparsity_type rl_structured \
    --save_pipeline \
    --concept_n_est 1 \
    --concept_fused_alpha 0.5 \
    --concept_fused_beta 0.5 \
    --concept_mode both \
    --lambda1 ${lambda1} \
    --lambda2 ${lambda2} \
    --lambda3 ${lambda3}

  echo "===== Finished lambda1=${lambda1}, lambda2=${lambda2}, lambda3=${lambda3} ====="
done