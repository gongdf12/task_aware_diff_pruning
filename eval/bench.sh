# MODEL_PATH="/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_1.pt"
OUTPUT_JSON="/root/autodl-tmp/prune_sd3/eval/benchmark_latency_summary.json"
out="/root/autodl-tmp/prune_sd3/eval"
PIPE_PATH="/root/autodl-tmp/modelscope_models/sdxl"
PROMPT="A photo of a cat sitting on a chair"
NEGATIVE_PROMPT=""
BATCH_SIZE=4
HEIGHT=1024
WIDTH=1024
GUIDANCE_SCALE=7.0
NUM_INFERENCE_STEPS=25
WARMUP_RUNS=3
BENCHMARK_RUNS=20
SEED=24432
DEVICE="cuda"
DTYPE="auto"
bench="bench"
MODELS=(
    None
    "/root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.1.pt"
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.2.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.3.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.4.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.5.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.6.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.7.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.8.pt
    /root/autodl-tmp/prune_sd3/save_model/sdxl_cat/pruned_unet_0.9.pt
    # "/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_3.pt"
    # "/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_1.pt"
    # "/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_2.pt"
    # "/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_3.pt"
    
)

# ====== 轮换评估 ======
for MODEL_PATH in "${MODELS[@]}"; do
    # 提取模型名（不含路径和扩展名）作为输出子目录
    
    OUTPUT_DIR="${out}/${bench}"
    echo "========================================="
    echo "正在评估模型: $MODEL_PATH"
    echo "输出目录: $OUTPUT_DIR"
    echo "========================================="
    # 是否加入generated_image_dir取决于如何评估
    # 构建命令
    CMD=(
  python /root/autodl-tmp/prune_sd3/eval/bench.py
  --model_path "$MODEL_PATH"
  --pipe_path "$PIPE_PATH"
  --output_json "$OUTPUT_JSON"
  --prompt "$PROMPT"
  --batch_size "$BATCH_SIZE"
  --height "$HEIGHT"
  --width "$WIDTH"
  --guidance_scale "$GUIDANCE_SCALE"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --warmup_runs "$WARMUP_RUNS"
  --benchmark_runs "$BENCHMARK_RUNS"
  --seed "$SEED"
  --device "$DEVICE"
  --dtype "$DTYPE"
)

if [[ -n "$NEGATIVE_PROMPT" ]]; then
  CMD+=(--negative_prompt "$NEGATIVE_PROMPT")
fi

"${CMD[@]}"
done
