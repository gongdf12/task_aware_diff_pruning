# 归一化测试，alpha,beta
for pair in "0.1 0.9" "0.3 0.7" "0.5 0.5" "0.7 0.3" "0.9 0.1"; do
  read alpha beta <<< "$pair"
  tag="a${alpha}_b${beta}"

  echo "===== Running concept_fused_alpha=${alpha}, concept_fused_beta=${beta} ====="

  python /root/autodl-tmp/prune_sd3/RL_obs/lib/ablaty.py \
    --model_path /root/autodl-tmp/modelscope_models/sdmedium \
    --model_family sd3 \
    --concept_path /root/autodl-tmp/prune_sd3/save_model/sd3medium \
    --output_dir /root/autodl-tmp/prune_sd3/save_model/sd3medium/${tag} \
    --device cuda:0 \
    --json_path /root/autodl-tmp/prune_sd3/save_model/sd3medium \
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
    --num_samples 5 \
    --sparsity_ratio 0.1 \
    --sparsity_type rl_structured \
    --save_pipeline \
    --concept_n_est 1 \
    --concept_fused_alpha ${alpha} \
    --concept_fused_beta ${beta} \
    --concept_mode both

  echo "===== Finished alpha=${alpha}, beta=${beta} ====="
done