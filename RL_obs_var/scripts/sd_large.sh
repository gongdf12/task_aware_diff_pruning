
python  /root/autodl-tmp/prune_sd3/RL_obs/lib/sd_large_main.py \
    --model_path /root/autodl-tmp/modelscope_models/sd35_large \
    --model_family "sd3" \
    --concept_path "/root/autodl-tmp/prune_sd3/save_model/sdlarge" \
    --output_dir "/root/autodl-tmp/prune_sd3/save_model/sdlarge" \
    --device "cuda:0" \
    --json_path /root/autodl-tmp/prune_sd3/save_model/sdlarge \
    --minlayer 0 \
    --maxlayer 36 \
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
    --save_pipeline  \
    --concept_n_est 1 \
    --concept_fused_alpha 0.5 \
    --concept_fused_beta  0.5 \
    --concept_mode both \
   

  

