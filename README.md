<div align="center">

# TA-Diff

**Task-Aware Structured Pruning for Text-to-Image Diffusion Models via Reinforcement-Learned Budget Allocation**

在 [OBS-Diff](https://github.com/alrightlone/OBS-Diff) 的基础上，引入**任务感知显著性打分**与
**强化学习驱动的层级剪枝预算搜索**，实现一次性的、免训练的结构化剪枝。

</div>

## 简介

大规模文生图扩散模型（SD3-Medium / SD3.5-Large / SDXL）推理代价高昂。一次性结构化剪枝要在
**不重训练**的前提下决定「每个 block、每种模块该剪多少」，这是一个高维、强耦合的预算分配问题。
TA-Diff 在 OBS-Diff 的框架上做了三件事：

1. **保留 OBS-Diff 的核心机制**：timestep-aware Hessian 构造（`log_decrease` 时间步加权）、
   误差补偿，以及 group-wise 串行剪枝（把目标模块切成若干包依次校准，摊销昂贵的 Hessian 计算）。
2. **任务感知打分（TA）**：在 Hessian / 激活显著性的基础上融合任务概念归因，得到
   `Score = λ1 * err_norm − λ2 * S_norm + λ3 * concept_norm`，并用双 Hessian 差异信号
   `Δ = γ1 * ||H_G||²_F − γ2 * ||H_T||²_F` 区分「通用知识」与「任务知识」的重要性。
3. **RL 预算搜索**：把「每个 (block, module) 的剪枝比例」视为动作分布 `pd`，用 REINFORCE + PPO
   优化，奖励由 ImageReward / SSIM 给出；搜索得到的预算以 `prune_num{n}.json` 落盘，
   可直接复用于后续各代剪枝。

> **English abstract.** TA-Diff extends one-shot structured pruning of large text-to-image diffusion
> models with (i) task-aware saliency that fuses OBS/Hessian error with task-concept attribution, and
> (ii) a reinforcement-learning search over per-block, per-module pruning budgets, rewarded by
> ImageReward / SSIM. The searched budgets are stored as `prune_num*.json` and can be replayed to
> prune SD3-Medium, SD3.5-Large and SDXL without any retraining.

## 仓库结构

```text
TA-Diff/
├── RL_obs_var/                     # 主实验代码
│   ├── main.py                     # 单卡入口（SD3）：OBS-Diff / OBS-Diff-Structured / rl_OBS_Diff_Structured
│   ├── test.py                     # 测试 / 调试入口
│   ├── rl_agent_structured.py      # RL agent 的独立轻量副本
│   ├── requirements.txt
│   ├── lib/
│   │   ├── prune.py                # 核心剪枝流程：task_aware_prune / prune_OBS_Diff* / rl_prune_OBS_Diff_Structured
│   │   ├── OBS_Diff.py             # 非结构化 / N:M 的 OBS 权重更新
│   │   ├── OBS_Diff_Structured.py  # 结构化（MHA head / FFN neuron）OBS 更新
│   │   ├── Diff_Structure.py       # 结构化剪枝显著性打分（λ / γ 融合）
│   │   ├── rl.py                   # RLSearchConfig / RLStructuredOBSPruner / ReplayEntry / 奖励估计
│   │   ├── dist_sd_medium.py       # 多卡（torchrun）RL 搜索 —— SD3-Medium
│   │   ├── dist_sd_large.py        # 多卡 RL 搜索 —— SD3.5-Large
│   │   ├── dist_sdxl.py            # 多卡 RL 搜索 —— SDXL
│   │   ├── sd_medium_main.py / sd_large_main.py / sdxl_main.py / sdxl_oral_main.py
│   │   │                           # 各模型族主程序（单卡，参数集最完整）
│   │   ├── ablaty.py               # 消融：校准数据量 / λ / α,β / guidance；支持按预算表剪枝
│   │   ├── concept_main.py         # 概念归因入口
│   │   ├── concept.py              # 任务概念归因实现
│   │   ├── wanda_main_sd3.py       # Wanda 基线
│   │   ├── diff_pruning.py / diff_pruning_main.py   # Diff-Pruning 基线
│   │   ├── dataloader.py           # 校准数据：gcc3m / task_aware / task_aware_cat
│   │   └── compression_utils.py, test_main.py, test_rl.py
│   ├── data/                       # 示例预算文件
│   │   ├── prune_num0..3.json
│   │   └── rl_budget_example.json  # keep_heads / keep_ffn_img / keep_ffn_ctx
│   └── scripts/                    # 全部复现脚本（见「脚本索引」）
├── eval/                           # 评测：FID / CLIPScore / SSIM / ImageReward / FLOPs + 延迟基准
│   ├── eval.py, eval.sh            # 全指标评测
│   ├── bench.py, bench.sh          # 推理延迟 / 吞吐基准
│   ├── seach.py                    # 用 CLIP 从 GCC3M 筛出任务相关 prompt（top-k）
│   ├── extra.py                    # 数据集图片整理工具
│   ├── eng.py                      # 断点续跑生成
│   └── metrics_summary.json, per_sample_metrics.csv, sdmedium/, sdxl_cat/
└── sd3medium/ sdlarge/ sdxl_cat/ sdxl_fruit/
                                    # 各模型 / 各任务搜索得到的预算（每代 prune_num0..7.json）
```

## 1. 环境安装

- Python ≥ 3.10（开发环境 Python 3.12 + `torch 2.7.0`）
- 单卡显存建议：SD3-Medium ≥ 24 GB，SD3.5-Large / SDXL ≥ 40 GB（RL 搜索按 `nproc_per_node` 分组并行）

```bash
git clone https://github.com/gongdf12/task_aware_diff_pruning.git
cd task_aware_diff_pruning/TA-Diff
pip install -r RL_obs_var/requirements.txt
```

`requirements.txt` 只固定了最核心的 8 个包，代码里还额外用到了以下依赖（未被固定，请按需安装）：

```bash
pip install modelscope huggingface_hub scikit-image cleanfid tqdm accelerate
pip install git+https://github.com/THUDM/ImageReward.git   # 奖励模型 / 评测指标
```

模型与权重（二选一：Hugging Face 或 ModelScope 镜像）：

| 模型 | Hugging Face | ModelScope |
| --- | --- | --- |
| SD3-Medium | `stabilityai/stable-diffusion-3-medium` | `AI-ModelScope/stable-diffusion-3-medium` |
| SD3.5-Large | `stabilityai/stable-diffusion-3.5-large` | — |
| SDXL | `stabilityai/stable-diffusion-xl-base-1.0` | — |
| ImageReward | `THUDM/ImageReward` | `AI-ModelScope/ImageReward` |
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` | `openai-mirror/clip-vit-base-patch16` |

> 代码内部默认使用 `modelscope.snapshot_download` 拉取 ImageReward / BERT / CLIP，并把
> `hf_hub_download` 重定向到本地快照（见 `lib/rl.py`、`eval/eval.py`）。若改用 Hugging Face，
> 直接修改 `download_root` / 模型 id 即可。

## 2. 数据准备

校准数据分两类，由 `--norm_dataset` / `--task_dataset` 指定：

- **通用校准集**：`gcc3m` —— GCC3M（Conceptual Captions）训练集 TSV。
- **任务校准集**：`task_aware` / `task_aware_cat` / `task_aware_fruit` —— 目标任务（如「猫」「水果」）
  的 prompt 集合，用于概念归因与任务感知打分。

**所有数据路径都硬编码在 `RL_obs_var/lib/dataloader.py` 顶部**，运行前必须改成你机器上的路径：

```python
# RL_obs_var/lib/dataloader.py
TSV_FILE_PATH   = ".../Train_GCC-training_with_header.tsv"      # GCC3M
TASK_PATH       = ".../final_pure_cat_prompts.jsonl"            # 任务 prompt
TASK_CAT_PATH   = ".../labels.csv"                              # 任务参考图 / 标注
TASK_F_PATH     = ".../fruit.csv"
```

脚本里的 `--model_path` / `--save_model` / `--concept_path` 等同样是原实验机器的绝对路径
（`/root/autodl-tmp/...`、`/home/gdf/...`），请统一替换。

**从 GCC3M 筛选任务相关 prompt**（可选，用于构造 `task_aware_*` 数据集）：

```bash
python eval/seach.py     # 用 CLIP 计算与任务 prompt 的相似度，输出 top-k（默认 5000）TSV
```

## 3. 快速开始

### 3.1 单卡：结构化剪枝（OBS-Diff-Structured，SD3-Medium）

```bash
python RL_obs_var/main.py \
    --model_path /path/to/sd3-medium-diffusers \
    --prune_method OBS-Diff-Structured \
    --sparsity_type structured \
    --sparsity_ratio 0.50 \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 --maxlayer 23 \
    --dataset gcc3m --num_samples 100 \
    --num_pruned_groups 4 \
    --num_inference_steps 25 --batch_size 4 \
    --height 512 --width 512 --guidance_scale 7.0 \
    --save_model /path/to/save_model \
    --demo_evaluate --demo_dir demo.png
```

> `RL_obs_var/main.py` 第 7 行是包内相对导入（`from .rl import ...`），直接 `python main.py`
> 会报 `attempted relative import with no known parent package`。最简单的处理是把该行改为
> `from lib.rl import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry`，然后在 `RL_obs_var/`
> 目录下执行 `python main.py ...`；或用参数更完整的 `lib/sd_medium_main.py`
> （需 `cd RL_obs_var/lib`）。

### 3.2 多卡：RL 预算搜索（SD3-Medium）

```bash
cd RL_obs_var/lib
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 dist_sd_medium.py \
    --model_path /path/to/sd3-medium-diffusers \
    --prune_method rl_OBS_Diff_Structured \
    --sparsity_type rl_structured \
    --sparsity_ratio 0.10 \
    --minlayer 0 --maxlayer 23 \
    --norm_dataset gcc3m \
    --task_dataset task_aware_cat \
    --lambda1 1.0 --lambda2 1.0 --lambda3 1.0 \
    --gamma1 0.2 --gamma2 0.8 \
    --rl_sample_num 8 --noise_var 0.04 --init uniform \
    --prune_num 1 \
    --num_samples 50 --batch_size 5 \
    --num_inference_steps 10 --height 512 --width 512 \
    --num_pruned_groups 2 \
    --save_model /path/to/save_model
```

搜索完成后，最优动作会写为 `prune_num{n}.json`（`prune_num` 由 `--prune_num` 指定），
可直接用于同一模型的下一次剪枝或作为最终预算。

> 注意：脚本需要 `cd RL_obs_var/lib` 后运行，因为 `dist_*.py` 使用 `from prune import ...`、
> `from rl import ...` 这类同目录导入。

### 3.3 其他模型 / 平台

- SD3.5-Large：`lib/dist_sd_large.py`（脚本 `scripts/dist_sd_large.sh`、`scripts/sd_large.sh`）
- SDXL：`lib/dist_sdxl.py`（脚本 `scripts/dist_sdxl.sh`、`scripts/sdxl.sh`、`scripts/sdxl_oral.sh`）
- Wanda 基线：`lib/wanda_main_sd3.py`（`scripts/wanda_sd3.sh`、`scripts/wanda_sdxl.sh`）
- Diff-Pruning 基线：`lib/diff_pruning_main.py`（`scripts/diff_pruning_sd3medium.sh`）

> SD3 的结构化剪枝目标是 `ff.net.2` / `ff_context.net.2` / `attn.to_out.0` 三个锚点模块，
> 其余 head 与 FFN 通道由锚点比例推导（见 `RL_obs_var/main.py` 的 `target_modules` 与
> `lib/rl.py` 的 `get_model_adapter`、`_adjust_sparsity_sd3`）。

## 4. 关键参数

### 4.1 剪枝与校准

| 参数 | 说明 |
| --- | --- |
| `--model_path` | diffusers 格式模型目录（SD3 / SD3.5 / SDXL） |
| `--prune_method` | `OBS-Diff`（非结构化 / N:M）、`OBS-Diff-Structured`、`rl_OBS_Diff_Structured`、`wanda`、`magnitude`、`dsnot`、`magnitude_structured` |
| `--sparsity_type` | `unstructured`、`4:8`、`2:4`、`structured`、`rl_structured` |
| `--sparsity_ratio` | 目标稀疏度（0~1）；N:M 半结构化时固定为 `0.5` |
| `--num_pruned_groups` | 目标模块切分成几组串行校准（越大越省显存/Hessian 时间，但误差传递略增） |
| `--timestep_weight_strategy` | `uniform` / `linear_increase` / `linear_decrease` / `log_increase` / `log_decrease`（论文推荐 `log_decrease`：早期时间步权重更高） |
| `--timestep_min_weight` / `--timestep_max_weight` | 时间步加权区间，默认 `0.8` / `1.2` |
| `--minlayer` / `--maxlayer` | 参与剪枝的 transformer block 区间（SD3-Medium 共 24 层，常用 `0 23`） |
| `--dataset` / `--num_samples` | 单数据集校准（`main.py`）；`--norm_dataset` + `--task_dataset`（`dist_*` / `ablaty` / `sd_*_main`） |
| `--num_inference_steps` / `--batch_size` / `--height` / `--width` / `--guidance_scale` | 校准前向与 demo 生成配置 |
| `--percdamp` / `--no_compensate` | Hessian 阻尼系数（默认 `0.01`）/ 关闭 OBS 误差补偿 |
| `--save_model` | 保存剪枝后核心模块（`pruned_model.pth` / `pruned_transformer_*.pt` / `pruned_unet_*.pt`） |

### 4.2 任务感知打分

| 参数 | 说明 |
| --- | --- |
| `--lambda1` | OBS 误差项权重（`err_norm`），越大越偏向「重建误差最小」 |
| `--lambda2` | 激活/结构显著性项权重（`S_norm`），以负号进入打分 |
| `--lambda3` | 任务概念归因权重（`concept_norm`） |
| `--gamma1` / `--gamma2` | 双 Hessian 差异信号：`γ1·‖H_G‖²_F − γ2·‖H_T‖²_F`（通用 vs. 任务 Hessian） |
| `--concept_path` / `--concept_*` | 概念归因缓存的读取路径与融合方式（`concept_mode`、`concept_fused_alpha/beta`、`concept_n_est`） |

打分逻辑位于 `lib/OBS_Diff_Structured.py` 与 `lib/Diff_Structure.py`：

```python
# 单锚点 / 双锚点两处实现，形式一致
Score = lambda1 * err_norm - lambda2 * S_norm + lambda3 * concept_norm
# 双 Hessian 差异（分块计算）
delta_k = gamma1 * ||H_G[start:end, start:end]||_F ** 2 - gamma2 * ||H_T[start:end, start:end]||_F ** 2
```

### 4.3 RL 搜索

| 参数 | 说明 |
| --- | --- |
| `--rl_sample_num` | 每轮采样的候选动作数（覆盖 `RLSearchConfig.sample_num`） |
| `--noise_var` | 动作扰动方差（探索强度） |
| `--init` | 初始分布 `pd`：`uniform` / `weights` / `u_shaped` / `normal` |
| `--prune_num` | 当前是第几代剪枝，决定读取/写出 `prune_num{n}.json` |
| `--prune_method` + `--sparsity_type` | 必须成对使用 `rl_OBS_Diff_Structured` + `rl_structured` |

`RLSearchConfig`（`lib/rl.py`）默认超参：

```python
iters=1, sample_num=3, step_length=0.5, noise_var=0.09,
probability_lower_bound=1e-5, greedy_epsilon=0.4,
ppo_enable=True, ppo_clip=0.25, rl_epoch=2, sample_step=3,
num_prune_ratio=0.1, discount_factor=0.9,
eval_num_prompts=32, eval_size=4, eval_num_inference_steps=25,
eval_guidance_scale=7.0, imagereward_model="ImageReward-v1.0", eval_seed=0
```

机制要点：

1. **状态/动作**：动作是 `pd = {(block_idx, module_name): sparsity}`，按各模块参数量归一化到
   全局目标稀疏度；`sample_trajectory` 在 `pd` 上采样并投影到合法范围（`total` 参数预算守恒）。
2. **奖励**：`q_from_imagereward`（ImageReward 均值）或 `q_from_ssim`（与未剪枝模型生成图的 SSIM），
   可在同一 pipeline 上批量评估（`eval_size`、`eval_num_prompts`）。
3. **优化**：`ReplayEntry(q_value, prune_num, pd_action, pd_project)` 组成 replay buffer，
   `save_replay_to_json` / `load_replay_from_json` 支持续跑与预算复用；
   `ppo_enable=True` 时启用带裁剪的 PPO 更新（`ppo_clip`）。
4. **分布式**：`dist_sd_medium.py` 用 `torchrun` 把候选动作 / 模块包分到各 rank，
   汇总奖励后统一更新策略，最后仅 rank0 落盘 JSON。

## 5. 预算文件格式

搜索得到的预算（`sd3medium/prune_num*.json`、`sdlarge/`、`sdxl_cat/`、`sdxl_fruit/`）为：

```json
[
  {
    "prune_num": 0,
    "q_value": 3.5010757446289062,
    "pd_action": [
      {"block_idx": 22, "module_name": "ff_context.net.2", "value": 0.02032664604485035},
      {"block_idx": 22, "module_name": "ff.net.2",        "value": 0.01904263347387314}
    ],
    "pd_project": [
      {"block_idx": 22, "module_name": "ff_context.net.2", "value": 0.02032664604485035}
    ]
  }
]
```

- `pd_action`：策略采样出的原始动作（各模块剪枝 **比例**）。
- `pd_project`：投影到合法/守恒预算后的动作，**实际剪枝请使用它**。
- `q_value`：该动作对应的奖励（ImageReward 或 SSIM 均值），越大越好。

加载方式（`lib/rl.py`）：

```python
agent.load_replay_from_json("prune_num1.json", prune_num=1)   # 按 q_value 选最优动作并写入 agent.pd
```

`RL_obs_var/data/rl_budget_example.json` 则给出另一种紧凑形式：直接指定各锚点保留量
（`keep_heads` / `keep_ffn_img` / `keep_ffn_ctx`），供 `ablaty.py` 按预算直接剪枝。

## 6. 评测

### 6.1 全指标评测 `eval/eval.py`

一次性计算 **FID（`cleanfid`）**、**CLIPScore（ViT-B/16）**、**SSIM（与参考图）**、
**ImageReward（v1.0）**、**每次生成的理论 FLOPs**，输出到 `--output_dir`：

- `metrics_summary.json`：整体指标（示例见仓库内 `eval/metrics_summary.json`）
- `per_sample_metrics.csv`：每条 prompt 的 `clip_score / ssim / imagereward`
- `generated/`：生成图像

```bash
python eval/eval.py \
    --pipe_path  /path/to/original_pipeline \
    --model_path /path/to/pruned_transformer_1.pt \
    --dataset_path /path/to/prompts.tsv \
    --fid_ref_path /path/to/real_images \
    --fid_num_real_images 8000 \
    --output_dir results/sd3medium_0.5 \
    --batch_size 20 --num_samples 5000 \
    --height 1024 --width 1024 \
    --guidance_scale 7.0 --num_inference_steps 25 --seed 24432 \
    --clip_model_id /path/to/clip-vit-base-patch16 \
    --imagereward_model ImageReward-v1.0
```

批量评估多个权重：编辑 `eval/eval.sh` 顶部的 `PIPE_PATH` / `DATASET_PATH` / `FID_REF_PATH` /
`MODELS` 后执行 `bash eval/eval.sh`。`--generated_images_dir` 可复用已生成图像，跳过采样只算指标；
`eval/eng.py` 用于中断后从指定 `start_idx` 续跑。

### 6.2 延迟 / 吞吐基准 `eval/bench.py`

```bash
python eval/bench.py \
    --pipe_path /path/to/pipeline \
    --model_path /path/to/pruned_unet_0.5.pt \
    --output_json results/latency.json \
    --batch_size 4 --height 1024 --width 1024 \
    --num_inference_steps 25 --warmup_runs 3 --benchmark_runs 20
```

对 `MODELS` 中的每个权重（含 `None` 表示未剪枝基线）测量端到端延迟，汇总写入 `bench.sh` 指定的
`OUTPUT_JSON`。

## 7. 脚本索引

| 脚本 | 作用 |
| --- | --- |
| `scripts/OBS_Diff_Unstructured.sh` | 非结构化剪枝（`main.py`，`--prune_method OBS-Diff`） |
| `scripts/OBS_Diff_Semi.sh` | N:M 半结构化剪枝（`4:8` / `2:4`） |
| `scripts/OBS_Diff_Structured.sh` | 结构化剪枝（`OBS-Diff-Structured`） |
| `scripts/rl_var.sh` | RL 预算搜索（变体配置，`log_decrease` + `uniform` 初始化） |
| `scripts/rl_init.sh` | RL 初始分布对比（`--init normal` 等） |
| `scripts/dist_sd_medium.sh` | 多卡 RL 搜索，SD3-Medium，`sparsity_ratio 0.8` |
| `scripts/dist_sd_large.sh` | 多卡 RL 搜索，SD3.5-Large |
| `scripts/dist_sdxl.sh` | 多卡 RL 搜索，SDXL |
| `scripts/sd_medium.sh` / `scripts/sd_large.sh` | SD3 / SD3.5 单卡主程序（`sd_*_main.py`） |
| `scripts/sdxl.sh` / `scripts/sdxl_oral.sh` | SDXL 单卡主程序 |
| `scripts/datanum_sdmedium.sh` | 校准数据量消融（10/30/50/100/150），跑完自动调用 `eval/eval.sh` |
| `scripts/normal_l.sh` | λ1/λ2/λ3 权重消融 |
| `scripts/normal_a.sh` | 概念融合 α/β 消融 |
| `scripts/guidance_sdmedium.sh` | guidance scale 消融 |
| `scripts/concept_main.sh` | 概念归因（`concept_main.py`） |
| `scripts/wanda_sd3.sh` / `scripts/wanda_sdxl.sh` | Wanda 基线 |
| `scripts/diff_pruning_sd3medium.sh` / `scripts/diff_pruning_sdxl.sh` | Diff-Pruning 基线 |
| `scripts/test_main.sh` / `scripts/test.sh` | 测试 / 调试入口 |

## 8. 复现建议

1. 先把 `RL_obs_var/lib/dataloader.py` 的数据路径与各脚本的模型路径改成本机路径。
2. 校准量：`--num_samples 50`（RL 搜索）/ `100`（终剪），`--batch_size` 按显存调整；
   `--num_pruned_groups` 越大显存越省。
3. 稀疏度建议从 `0.10` 逐代递进（`--prune_num 0,1,2,...`，对应 `prune_num{n}.json`），
   避免一次剪到高稀疏度导致 Hessian 估计失准。
4. 复现论文表格时保持 `--seed 24432`、`--timestep_weight_strategy log_decrease`、
   `--timestep_min_weight 0.8 --timestep_max_weight 1.2`。

## 9. 已知限制 / 注意事项

- **路径全部硬编码**：`lib/dataloader.py`、各 `scripts/*.sh`、`eval/eval.sh`、`eval/bench.sh`
  都是原实验机器的绝对路径，必须替换；`dist_*.py` 里还有 `TMPDIR=/root/autodl-tmp/tmp` 的临时目录设置。
- **同目录导入**：`dist_*.py` / `ablaty.py` / `sd_*_main.py` 使用 `from prune import ...`，
  需在 `RL_obs_var/lib/` 目录下执行；`RL_obs_var/main.py` 则使用包内相对导入（`from .rl import ...`），
  不适合直接 `python main.py`，建议改用 `sd_medium_main.py` 或 `dist_sd_medium.py`。
- **奖励模型依赖**：`rl.py` 通过 monkey-patch 把 Hugging Face 下载重定向到 ModelScope 快照，
  首次运行会联网下载 ImageReward / BERT / CLIP；离线环境请预先准备好并改成本地路径。
- **显存与时间**：结构化剪枝需缓存 Hessian（`headsize` 分块），SD3.5-Large 建议 ≥ 40 GB 单卡
  并配合 `--num_pruned_groups` 调大；RL 搜索每步都要完整采样生成图像，代价最高。
- **仓库内含实验结果**：`eval/` 下的 `metrics_summary.json`、`per_sample_metrics.csv`、`sdmedium/`、
  `sdxl_cat/` 以及顶层 `sd3medium/ sdlarge/ sdxl_cat/ sdxl_fruit/` 的 `prune_num*.json`
  均为实验记录（部分为未发表数据），如需公开请自行确认。

## 10. 引用

本项目基于 **OBS-Diff**，若使用本仓库代码请同时引用：

```bibtex
@article{zhu2025obs,
  title={OBS-Diff: Accurate Pruning For Diffusion Models in One-Shot},
  author={Zhu, Junhan and Wang, Hesong and Su, Mingluo and Wang, Zefang and Wang, Huan},
  journal={arXiv preprint arXiv:2510.06751},
  year={2025}
}
```

## 11. 致谢

感谢以下开源工作：[OBS-Diff](https://github.com/alrightlone/OBS-Diff)、
[SparseGPT](https://github.com/IST-DASLab/sparsegpt)、
[Wanda](https://github.com/locuslab/wanda)、
[DSnoT](https://github.com/zyxxmu/DSnoT)、
[EcoDiff](https://github.com/YaNgZhAnG-V5/EcoDiff)、
[SlimGPT](https://openreview.net/forum?id=MxF0IKJtKW)、
[DepGraph / Torch-Pruning](https://github.com/VainF/Torch-Pruning)、
[Diff-Pruning](https://github.com/VainF/Diff-Pruning)、
[ImageReward](https://github.com/THUDM/ImageReward)、
[clean-fid](https://github.com/GaParmar/clean-fid)。

## 12. License

上游 OBS-Diff 采用 **Apache-2.0** 许可；本仓库默认沿用该许可，使用与再分发时请保留原始版权声明。
如需更明确的授权条款，请在本仓库补充 `LICENSE` 文件。

## 13. 联系方式

问题与建议请提交 Issue，或联系仓库维护者。


