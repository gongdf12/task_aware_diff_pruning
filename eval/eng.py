import pandas as pd
import torch
from pathlib import Path
from eval import load_pipeline, resolve_dtype,get_pipeline_device
# 这个文件用于中断后继续生成图片

PIPE_PATH="/root/autodl-tmp/modelscope_models/sdmedium"   # 原始完整 pipeline
DATASET_PATH="/root/autodl-tmp/prune_sd3/local_dataset/train/cat_prompts_top5000_dedup_diff.tsv"
model_path = "/root/autodl-tmp/prune_sd3/save_model/sd3medium/pruned_transformer_0.pt"
df = pd.read_csv(DATASET_PATH, sep="\t")
device = torch.device("cuda:0")
dtype = resolve_dtype(dtype_arg="auto", device=device)
# 最后120条
prompts = df["caption"].iloc[-120:].tolist()

save_dir = Path("/root/autodl-tmp/prune_sd3/eval/eng")
save_dir.mkdir(exist_ok=True, parents=True)
pipe = load_pipeline(
    pipe_path=PIPE_PATH,  # 原始SD3 pipeline
    model_path=model_path,   # 你的剪枝模型
    device=device,
    dtype=dtype,
)
start_idx = 4880
ex_device = get_pipeline_device(pipe=pipe)
generator = torch.Generator(device=ex_device).manual_seed(24432)

batch_size = 20

for i in range(0, len(prompts), batch_size):

    batch_prompts = prompts[i:i + batch_size]

    result = pipe(
        prompt=batch_prompts,
        height=1024,
        width=1024,
        guidance_scale=7.0,
        num_inference_steps=25,
        generator=generator,
    )

    for j, image in enumerate(result.images):

        img_id = start_idx + i + j

        save_path = save_dir / f"{img_id:05d}.png"

        image.save(save_path)

        print(f"saved -> {save_path}")