#!/usr/bin/env bash
set -euo pipefail

# ====== 基础配置（所有模型共用） ======
PIPE_PATH="/root/autodl-tmp/modelscope_models/sd3medium"   # 原始完整 pipeline
DATASET_PATH="/root/autodl-tmp/prune_sd3/local_dataset/train/cat_prompts_top5000_dedup_diff.tsv"
FID_REF_PATH="/root/autodl-tmp/data/cat"
OUTPUT_BASE="/root/autodl-tmp/prune_sd3/eval"                 # 每个模型的结果会放在其子目录下

BATCH_SIZE=20
NUM_SAMPLES=5000     
HEIGHT=1024
WIDTH=1024
GUIDANCE_SCALE=7.0
NUM_INFERENCE_STEPS=25
SEED=24432
DEVICE="cuda:0"
DTYPE="auto"
NEGATIVE_PROMPT=""
CLIP_MODEL_ID="/root/autodl-tmp/modelscope_models/clip_vit_b16"
IMAGEREWARD_MODEL="ImageReward-v1.0"
FLOPS_PROMPT="A photo of a cute cat sitting on a chair"
FLOPS_NUM_IMAGES=1
FID_NUM_REAL_IMAGES=8000
# GENERATED_IMAGE_DIR="/root/autodl-tmp/prune_sd3/eval/pruned_transformer_0/generated"
# ====== 待评估的模型列表（8个模型路径） ======
MODELS=(
   /root/autodl-tmp/prune_sd3/save_model/sd3medium/samples_10/pruned_transformer_0.pt
   /root/autodl-tmp/prune_sd3/save_model/sd3medium/samples_30/pruned_transformer_1.pt
   /root/autodl-tmp/prune_sd3/save_model/sd3medium/samples_50/pruned_transformer_2.pt
   /root/autodl-tmp/prune_sd3/save_model/sd3medium/samples_100/pruned_transformer_3.pt
   /root/autodl-tmp/prune_sd3/save_model/sd3medium/samples_150/pruned_transformer_4.pt
    
)

# ====== 轮换评估 ======
for MODEL_PATH in "${MODELS[@]}"; do
    # 提取模型名（不含路径和扩展名）作为输出子目录
    MODEL_NAME=$(basename "$MODEL_PATH" .pt)
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_NAME}"

    echo "========================================="
    echo "正在评估模型: $MODEL_PATH"
    echo "输出目录: $OUTPUT_DIR"
    echo "========================================="
    # 是否加入generated_image_dir取决于如何评估
    # 构建命令
    cmd=(
        python /root/autodl-tmp/prune_sd3/eval/eval.py
        --pipe_path "$PIPE_PATH"          # 新增参数：基础 pipeline 路径
        --model_path "$MODEL_PATH"        # 当前要替换的核心模块（.pt 文件）
        --dataset_path "$DATASET_PATH"
        --fid_ref_path "$FID_REF_PATH"
        --fid_num_real_images "$FID_NUM_REAL_IMAGES"
        --output_dir "$OUTPUT_DIR"
        --batch_size "$BATCH_SIZE"
        --num_samples "$NUM_SAMPLES"
        --height "$HEIGHT"
        --width "$WIDTH"
        --guidance_scale "$GUIDANCE_SCALE"
        --num_inference_steps "$NUM_INFERENCE_STEPS"
        --seed "$SEED"
        --device "$DEVICE"
        --dtype "$DTYPE"
        --clip_model_id "$CLIP_MODEL_ID"
        --imagereward_model "$IMAGEREWARD_MODEL"
        --flops_prompt "$FLOPS_PROMPT"
        --flops_num_images "$FLOPS_NUM_IMAGES"
        # --generated_images_dir "$GENERATED_IMAGE_DIR"
    )

    # 如果负向提示词非空则添加
    if [[ -n "$NEGATIVE_PROMPT" ]]; then
        cmd+=(--negative_prompt "$NEGATIVE_PROMPT")
    fi

    # 设置 CUDA_VISIBLE_DEVICES，使 cuda:1 成为可见的 cuda:0
    # 因为 DEVICE="cuda:1"，所以只暴露第 2 张卡
    export CUDA_VISIBLE_DEVICES=0

    # 执行评估
    "${cmd[@]}"
done

echo "全部 8 个模型评估完成！结果保存在 ${OUTPUT_BASE} 下各自的子目录中。"