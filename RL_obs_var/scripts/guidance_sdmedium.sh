# 这个用来进行guidance的超参数消融实验
for guidance in 7.0 5.0 7.0 9.0; do
  echo "===== Running guidance_scale=${guidance} ====="

  python /root/autodl-tmp/prune_sd3/RL_obs/lib/ablaty.py \
    --model_path /root/autodl-tmp/modelscope_models/sd3medium \
    --model_family sd3 \
    --concept_path /root/autodl-tmp/prune_sd3/save_model/sd3medium \
    --output_dir /root/autodl-tmp/prune_sd3/save_model/sd3medium/guidance_${guidance} \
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
    --guidance_scale ${guidance} \
    --num_pruned_groups 4 \
    --num_samples 50 \
    --sparsity_ratio 0.1 \
    --sparsity_type rl_structured \
    --save_pipeline \
    --concept_n_est 1 \
    --concept_fused_alpha 0.5 \
    --concept_fused_beta 0.5 \
    --concept_mode both \
     --lambda1 1.0 \
    --lambda2 1.0 \
    --lambda3 1.0

  echo "===== Finished guidance_scale=${guidance} ====="
done