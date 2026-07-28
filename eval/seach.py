import torch
import pandas as pd
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm

# ---------- 配置 ----------
CLIP_ID = "/home/gdf/.cache/modelscope/hub/models/openai-mirror/clip-vit-base-patch16"
TSV_PATH = "/home/gdf/prune_sd3/GCC3/Train_GCC-training_with_header.tsv"
OUTPUT_PATH = "/home/gdf/prune_sd3/local_dataset/train/cat_prompts_top5000_dedup_diff.tsv"
BATCH_SIZE = 128
TOP_K = 5000

# ---------- 1. 加载模型与快速 tokenizer ----------
model = CLIPModel.from_pretrained(CLIP_ID)
processor = CLIPProcessor.from_pretrained(CLIP_ID)

# 强制使用快速 tokenizer，并设定最大长度
processor.tokenizer = processor.tokenizer.__class__.from_pretrained(
    CLIP_ID, use_fast=True
)
processor.tokenizer.model_max_length = 77

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ---------- 2. 读取数据 ----------
df = pd.read_csv(TSV_PATH, sep="\t")
print(f"总样本数: {len(df)}")
prompts = df["caption"].tolist()

# ---------- 3. 定义目标文本并计算特征 ----------
def encode_targets(texts, device):
    """将目标文本列表编码为归一化的平均特征向量，返回 (1, 512) 的张量"""
    tok = processor.tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)
    with torch.no_grad():
        feat = model.get_text_features(**tok)
        feat = feat.mean(dim=0, keepdim=True)          # 取平均作为该目标的表示
        feat = feat / feat.norm(dim=-1, keepdim=True)  # 归一化
    return feat

cat_target_texts = [
    "a photo of a cat",
    "a cute cat",
    "a cat sitting on a chair",
    "a fluffy kitten",
    "a photo of a cat with whiskers and pointed ears",
    "a cat sitting or sleeping",
    "a cute kitten with big eyes",
    "a domestic cat with a long tail"
]
dog_target_texts = [
    "a photo of a dog",
    "a cute dog",
    "a dog running in a park",
    "a fluffy puppy",
]

cat_feature = encode_targets(cat_target_texts, device)
dog_feature = encode_targets(dog_target_texts, device)

# ---------- 4. 分批计算 prompt 与两个目标的相似度，并取差值 ----------
scores_diff = []   # 存储差值 (cat_sim - dog_sim)

for i in tqdm(range(0, len(prompts), BATCH_SIZE), desc="计算相似度差值"):
    batch = [p for p in prompts[i:i + BATCH_SIZE] if isinstance(p, str)]
    if not batch:
        continue

    tok_batch = processor.tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)

    with torch.no_grad():
        text_features = model.get_text_features(**tok_batch)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # 分别计算与 cat 和 dog 的余弦相似度
        sim_cat = (text_features @ cat_feature.T).squeeze(-1)   # (batch_size,)
        sim_dog = (text_features @ dog_feature.T).squeeze(-1)
        diff = sim_cat - sim_dog

    scores_diff.extend(diff.cpu().tolist())

# ---------- 5. 绑定分数，去重并取 top K ----------
df = df.copy()
df["score"] = scores_diff

# 对相同 caption 仅保留分数（差值）最高的那条
idx_to_keep = df.groupby("caption")["score"].idxmax()
df_dedup = df.loc[idx_to_keep].copy()
print(f"去重后唯一 prompt 数量: {len(df_dedup)}")

# 取差值最大的 top K 条
actual_k = min(TOP_K, len(df_dedup))
top_indices = df_dedup["score"].nlargest(actual_k).index
result = df_dedup.loc[top_indices].drop(columns=["score"])

# ---------- 6. 保存结果 ----------
result.to_csv(OUTPUT_PATH, sep="\t", index=False)
print(f"已保存 {len(result)} 条去重且猫狗差值最大的 prompt 至 {OUTPUT_PATH}")