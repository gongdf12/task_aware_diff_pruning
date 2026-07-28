# a=[1,2]
# b=[1,3]
# c=a+b
# print(c)
# from collections import defaultdict
# modules_by_block = defaultdict(list)  # 创建一个字典
# modules_by_block[1].append('111')
# print(modules_by_block)
# a=[[(0,'attn.0'),(0,"attn.1")],[(1,'ff.2'),(1,'ff.3')]]
# for g_idx, group in enumerate(a):
#         print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
# import numpy as np
# a={1:1,2:2}
# c=[1,2]
# a.values()*2
# print(a)
# # d=a.values()+c
# # print (d)
# import torch
# m=torch.tensor([1.0,2.0,3.0])
# print(float(m[1]))
# import os 
# print(os.path.isdir('/home/gdf/prune_sd3/save_model'))
# import torch
# import torch.nn as nn

# class Dispatcher:
#     def __init__(self):
#         self.mode = 'normal'   # 'normal' or 'task'

#     def set_mode(self, mode):
#         self.mode = mode

#     def hook(self, module, input, output):
#         if self.mode == 'normal':
#             return self._normal_hook(module, input, output)
#         elif self.mode == 'task':
#             return self._task_hook(module, input, output)
#         # 其他情况不执行任何操作

#     def _normal_hook(self, module, input, output):
#         print("Normal hook logic")
#         return output

#     def _task_hook(self, module, input, output):
#         print("Task hook logic")
#         # 修改输出示例
#         return output * 2

# model = nn.Linear(10, 5)
# dispatcher = Dispatcher()

# # 只注册一个钩子
# model.register_forward_hook(dispatcher.hook)

# # 测试
# x = torch.randn(1, 10)
# dispatcher.set_mode('normal')
# out = model(x)          # 打印 "Normal hook logic"

# dispatcher.set_mode('task')
# out = model(x)          # 打印 "Task hook logic"
# import torch 
# a=torch.inf
# b=0.9
# c=a+b
# print(1/2 * c)
# import os
# from pathlib import Path
# from modelscope import snapshot_download

# # 先在线下载到 ModelScope 缓存
# ms_image_reward_dir = snapshot_download("openai-mirror/clip-vit-base-patch16")
# ms_bert_dir = snapshot_download("AI-ModelScope/bert-base-uncased")

# # 给 bert 补一个可选空文件（防止 transformers 请求它时报错）
# added = Path(ms_bert_dir) / "added_tokens.json"
# if not added.exists():
#     added.write_text("{}", encoding="utf-8")

# repo_to_dir = {
#     "THUDM/ImageReward": Path(ms_image_reward_dir),
#     "bert-base-uncased": Path(ms_bert_dir),
# }

# import huggingface_hub
# import huggingface_hub.file_download as fd
# import transformers.utils.hub as tfhub

# def _ms_hf_hub_download(repo_id, filename, *args, **kwargs):
#     rid = repo_id.split("@")[0]
#     if rid in repo_to_dir:
#         p = repo_to_dir[rid] / filename.replace("\\", "/")
#         if p.is_file():
#             print(f"[ms-hit] {rid}/{filename} -> {p}")
#             return str(p)
#         # 可选文件兜底
#         if rid == "bert-base-uncased" and filename == "added_tokens.json":
#             return str(added)
#         raise FileNotFoundError(f"Missing {rid}/{filename} in {repo_to_dir[rid]}")
#     raise FileNotFoundError(f"Repo {rid} is not mapped to ModelScope")

# huggingface_hub.hf_hub_download = _ms_hf_hub_download
# fd.hf_hub_download = _ms_hf_hub_download
# tfhub.hf_hub_download = _ms_hf_hub_download

# # 关键：同时 patch 两个模块
# import ImageReward.models.BLIP.blip as blip_mod
# import ImageReward.models.BLIP.blip_pretrain as blip_pretrain_mod
# from transformers import BertTokenizer

# def init_tokenizer_local():
#     tok = BertTokenizer.from_pretrained(ms_bert_dir, local_files_only=True)
#     tok.add_special_tokens({'bos_token': '[DEC]'})
#     tok.add_special_tokens({'additional_special_tokens': ['[ENC]']})
#     tok.enc_token_id = tok.additional_special_tokens_ids[0]
#     return tok

# blip_mod.init_tokenizer = init_tokenizer_local
# blip_pretrain_mod.init_tokenizer = init_tokenizer_local

# # 再加载
# import os
# import torch
# import ImageReward as RM
# import ImageReward.utils as IRU
# IRU.hf_hub_download = _ms_hf_hub_download
# prompt = "a painting of an ocean with clouds and birds, day time, low depth field effect"
# prompts = ["a painting of an ocean with clouds and birds, day time, low depth field effect","a serene seascape painting with drifting clouds and birds in the sky, bright daytime lighting, and a shallow depth-of-field effect"]
# img_prefix = "assets/images"
# generations = [f"{pic_id}.webp" for pic_id in range(1, 3)]
# img_list = [os.path.join(img_prefix, img) for img in generations]
# model = RM.load("ImageReward-v1.0")
# # with torch.no_grad():
# #     ranking, rewards = model.inference_rank(prompt, img_list)
# #     # Print the result
# #     print("\nPreference predictions:\n")
# #     print(f"ranking = {ranking}")
# #     print(f"rewards = {rewards}")
# #     for index in range(len(img_list)):
# #         score = model.score(prompt, img_list[index])
# #         print(f"{generations[index]:>16s}: {score:.2f}")
# rewds =  model.score(prompts,img_list)
# print(rewds)
# import json
# import torch
# import numpy as np
# from pathlib import Path
# def _to_jsonable(obj):
#     if isinstance(obj, torch.Tensor):
#         obj = obj.detach().cpu()
#         return obj.item() if obj.numel() == 1 else obj.tolist()
#     if isinstance(obj, np.ndarray):
#         return obj.tolist()
#     if isinstance(obj, np.generic):
#         return obj.item()
#     if isinstance(obj, dict):
#         # 关键：把 key 转成 str，避免 tuple key 报错
#         return {str(k): _to_jsonable(v) for k, v in obj.items()}
#     if isinstance(obj, (list, tuple, set)):
#         return [_to_jsonable(v) for v in obj]
#     if obj is None or isinstance(obj, (str, int, float, bool)):
#         return obj
#     return str(obj)
# payload = {"1": 1, "2": {(0,0): 0}}
# out = Path("/home/gdf/prune_sd3/save_model/replay0.json")
# out.parent.mkdir(parents=True, exist_ok=True)
# payload = _to_jsonable(payload)
# with out.open("w", encoding="utf-8") as f:
#     json.dump(payload, f, ensure_ascii=False, indent=2)
# import os 
# p = os.path.join('/home/gdf/prune_sd3/save_model'+"/111")
# print(p)
# if  os.path.exists(p): # 如果存在这个路径进入，否则不进入
#     print(111)
# import torch 
# noise = torch.randn(23) * float(0.004) * torch.rand(0.1).item()
# print(noise)
# import pandas as pd
# TSV_FILE_PATH = "/home/gdf/prune_sd3/GCC3/Train_GCC-training_with_header.tsv"
# def get_gcc3m(num_samples):
#     try:
#         df = pd.read_csv(TSV_FILE_PATH, sep='\t', encoding='utf-8')
#         print(f"Successfully read TSV file: {TSV_FILE_PATH}")
#         print(f"Total number of rows: {len(df)}")
#         print(f"Column names: {list(df.columns)}")

#         if 'caption' not in df.columns:
#             raise KeyError("Column 'caption' not found in TSV.")

#         n = num_samples
#         prompts = df['caption'].dropna().sample(n=n, random_state=None).tolist()
#         print(f"Randomly extracted {len(prompts)} prompts from GCC3M")

#         return prompts

#     except FileNotFoundError:
#         print(f"Error: File {TSV_FILE_PATH} does not exist.")
#         return []
#     except Exception as e:
#         print(f"Error occurred while reading the file: {str(e)}")
#         return []
# a = get_gcc3m(num_samples=50)
# print(a)
# def payload_to_pd(payload_item) :
#     return {(int(x["block_idx"]), str(x["module_name"])): float(x["value"]) for x in payload_item["pd_action"]}

# z= {
#     "q_value": 0.8231,
#     "pd_action": [
#       {"block_idx": 0, "module_name": "attn.to_out.0", "value": 0.12},
#       {"block_idx": 0, "module_name": "ff.net.2", "value": 0.08},
#       {"block_idx": 0, "module_name": "ff_context.net.2", "value": 0.10},
#     ]
#   }
# d= payload_to_pd(z)
# print(d)
# a= {1:2,3:4}
# print(sum(a.values()))
# import argparse
# import os 
# import numpy as np
# import torch
# import tempfile
# import os
# import sys
# from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

# from dataloader import get_loaders
# from prune import task_aware_prune
# from diffusers import StableDiffusion3Pipeline
# from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
# import tqdm
# import torch.nn as nn
# from typing import Callable, List, Optional, Tuple,Dict
# import copy
# from pathlib import Path

# # 导入模型
# #初始化


# cfg = 
# agent = 
# import torch
# a= torch.tensor([[]])
# import kagglehub

# # Download latest version
# path = kagglehub.dataset_download("mhassansaboor/ai-generated-cats-high-res-images-and-prompts")

# print("Path to dataset files:", path)
# import zipfile

# with zipfile.ZipFile("/home/gdf/prune_sd3/local_dataset/test2017 (1).zip", "r") as zf:
#     zf.extractall("/home/gdf/prune_sd3/local_dataset")
# import torch 
# concept = torch.load("/home/gdf/prune_sd3/save_model/concept_attribution.pt")["fused_score"]
# print(list(concept.keys())[1])   # Get the second key (index 1)
# import copy
# import argparse
# import json
# import torch

# try:
#     from prune import (
#         get_module_by_name,
#         _apply_sdxl_attention_pruning,
#         _infer_attention_headsize,
#         iter_sdxl_transformer_blocks,
#     )
# except ImportError:
#     from prune import (  # type: ignore
#         get_module_by_name,
#         _apply_sdxl_attention_pruning,
#         _infer_attention_headsize,
#         iter_sdxl_transformer_blocks,
#     )


# def debug_sdxl_attn2_prune_one_idx(block, idx=[0,1], headsize=None, clone_block=True, verbose=True):
#     """
#     Prune one index on attn2 (to_out + q/k/v linked pruning) and report parameter deltas.

#     Args:
#         block: SDXL BasicTransformerBlock.
#         idx: single channel index (int) or multiple indices (list/tuple[int]) to prune.
#         headsize: optional headsize override.
#         clone_block: if True, run on a deepcopy and do not mutate original block.
#         verbose: print a short summary.

#     Returns:
#         dict containing expected/actual removed params for to_out, to_q, to_k, to_v.
#     """

#     def _param_count(module):
#         return int(sum(p.numel() for p in module.parameters(recurse=False)))

#     work_block = copy.deepcopy(block) if clone_block else block
#     attn_name = "attn2"

#     attn_module = get_module_by_name(work_block, attn_name)
#     to_out = get_module_by_name(work_block, f"{attn_name}.to_out.0")
#     to_q = get_module_by_name(work_block, f"{attn_name}.to_q")
#     to_k = get_module_by_name(work_block, f"{attn_name}.to_k")
#     to_v = get_module_by_name(work_block, f"{attn_name}.to_v")

#     inner_dim = int(getattr(to_out, "in_features", 0))
#     if inner_dim <= 0:
#         raise ValueError("attn2.to_out.0 has invalid in_features.")
#     if isinstance(idx, int):
#         idx_list = [int(idx)]
#     else:
#         idx_list = [int(i) for i in idx]
#     if len(idx_list) == 0:
#         raise ValueError("idx list is empty.")
#     idx_list = sorted(set(idx_list))
#     for i in idx_list:
#         if i < 0 or i >= inner_dim:
#             raise ValueError(f"idx out of range: {i}, valid range is [0, {inner_dim - 1}]")

#     hs = int(headsize) if headsize is not None else _infer_attention_headsize(attn_module, to_out)
#     hs = max(1, hs)

#     before = {
#         "to_out": _param_count(to_out),
#         "to_q": _param_count(to_q),
#         "to_k": _param_count(to_k),
#         "to_v": _param_count(to_v),
#     }

#     m = len(idx_list)
#     expected = {
#         "to_out": m * int(getattr(to_out, "out_features", 0)),
#         "to_q": m * (int(getattr(to_q, "in_features", 0)) + (1 if getattr(to_q, "bias", None) is not None else 0)),
#         "to_k": m * (int(getattr(to_k, "in_features", 0)) + (1 if getattr(to_k, "bias", None) is not None else 0)),
#         "to_v": m * (int(getattr(to_v, "in_features", 0)) + (1 if getattr(to_v, "bias", None) is not None else 0)),
#     }

#     prune_idx = torch.tensor(idx_list, device=to_out.weight.device, dtype=torch.long)
#     _apply_sdxl_attention_pruning(work_block, attn_name=attn_name, pruned_idx=prune_idx, headsize=hs)

#     to_out2 = get_module_by_name(work_block, f"{attn_name}.to_out.0")
#     to_q2 = get_module_by_name(work_block, f"{attn_name}.to_q")
#     to_k2 = get_module_by_name(work_block, f"{attn_name}.to_k")
#     to_v2 = get_module_by_name(work_block, f"{attn_name}.to_v")
#     after = {
#         "to_out": _param_count(to_out2),
#         "to_q": _param_count(to_q2),
#         "to_k": _param_count(to_k2),
#         "to_v": _param_count(to_v2),
#     }

#     actual = {k: before[k] - after[k] for k in before}
#     result = {
#         "idx": idx_list[0] if len(idx_list) == 1 else idx_list,
#         "num_idx": m,
#         "headsize": hs,
#         "expected": expected,
#         "actual": actual,
#         "qkv_expected_total": expected["to_q"] + expected["to_k"] + expected["to_v"],
#         "qkv_actual_total": actual["to_q"] + actual["to_k"] + actual["to_v"],
#         "total_expected": expected["to_out"] + expected["to_q"] + expected["to_k"] + expected["to_v"],
#         "total_actual": actual["to_out"] + actual["to_q"] + actual["to_k"] + actual["to_v"],
#     }

#     if verbose:
#         print(f"[attn2 prune idx={idx_list}] expected={result['expected']}, actual={result['actual']}")
#         print(
#             f"[attn2 prune idx={idx_list}] qkv expected/actual: {result['qkv_expected_total']}/{result['qkv_actual_total']}, "
#             f"total expected/actual: {result['total_expected']}/{result['total_actual']}"
#         )

#     return result


# def main():
#     parser = argparse.ArgumentParser(description="Debug SDXL attn2 linked pruning parameter deltas.")
#     parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
#     parser.add_argument("--block_idx", type=int, default=0)
#     parser.add_argument("--idx", type=int, nargs="+", default=[0,1], help="one or more channel indices to prune")
#     parser.add_argument("--headsize", type=int, default=None)
#     parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
#     parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32", "bfloat16"])
#     parser.add_argument("--local_files_only", action="store_true")
#     parser.add_argument("--no_clone", action="store_true")
#     parser.add_argument("--save_json", type=str, default=None)
#     args = parser.parse_args()

#     from diffusers import StableDiffusionXLPipeline

#     dtype_map = {
#         "float16": torch.float16,
#         "float32": torch.float32,
#         "bfloat16": torch.bfloat16,
#     }
#     torch_dtype = dtype_map[args.dtype]
#     if args.device == "cpu" and torch_dtype == torch.float16:
#         torch_dtype = torch.float32

#     pipe = StableDiffusionXLPipeline.from_pretrained(
#         args.model_id,
#         torch_dtype=torch_dtype,
#         local_files_only=bool(args.local_files_only),
#     )
#     pipe = pipe.to(args.device)

#     block_records = iter_sdxl_transformer_blocks(pipe.unet)
#     if not block_records:
#         raise RuntimeError("No SDXL transformer blocks found in this pipeline.")
#     if args.block_idx < 0 or args.block_idx >= len(block_records):
#         raise ValueError(f"block_idx out of range: {args.block_idx}, valid [0, {len(block_records)-1}]")

#     flat_idx, block_path, block = block_records[args.block_idx]
#     print(f"Using block_idx={flat_idx}, path={block_path}")
#     result = debug_sdxl_attn2_prune_one_idx(
#         block=block,
#         idx=list(args.idx),
#         headsize=args.headsize,
#         clone_block=(not args.no_clone),
#         verbose=True,
#     )
#     result["block_idx"] = int(flat_idx)
#     result["block_path"] = str(block_path)
#     print(json.dumps(result, ensure_ascii=False, indent=2))

#     if args.save_json:
#         with open(args.save_json, "w", encoding="utf-8") as f:
#             json.dump(result, f, ensure_ascii=False, indent=2)
#         print(f"saved: {args.save_json}")


# if __name__ == "__main__":
#     main()
# s = {"k":1,"l":2}
# for k,v in s.items():
#     print(k)
# import sd_medium_main as sd
# import torch
# from prune import find_layers
# target_modules= [
#             "ff.net.2",
#             "ff_context.net.2",
#             "attn.to_out.0",
#         ]
# pipe,family= sd._load_pipeline(model_path="/home/gdf/prune_sd3/sd3-medium-diffusers",
#                       model_family="sd3", device="cuda:1", 
#                       torch_dtype=torch.float16, local_files_only=True   )
# task_totals,total,W_num,total_num=sd.collect_target_param_nums_sdxl(pipe=pipe,model_family="sd3", 
#                                                                     minlayer=0, maxlayer=23, 
#                                                                     target_modules=target_modules)
# print(total,"total_num ======================")

# now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
# blocks = pipe.transformer.transformer_blocks
# target_modules = ["attn.to_out.0", "ff.net.2", "ff_context.net.2"]
# for i in range(0, 23):
#     block = blocks[i]
#     all_module_dict = find_layers(block)
#     for name in target_modules:
#         if name in all_module_dict:
#             if name == "attn.to_out.0":
#                 m = all_module_dict[name]
#                 # 该模块自身参数量（weight + bias 等）
#                 param_num = sum(p.numel() for p in m.parameters(recurse=False))
#                 now_param_nums[(i, name)] = param_num
#                 # now_param_nums[(i, name)] = param_num*8
#             else:
#                 m = all_module_dict[name]
#                 # 该模块自身参数量（weight + bias 等）
#                 param_num = sum(p.numel() for p in m.parameters(recurse=False))
#                 now_param_nums[(i, name)] = param_num
#                 # now_param_nums[(i, name)] = param_num*2

# print(now_param_nums,"now_param===============")

# transf = torch.load("/home/gdf/prune_sd3/save_model/sd3medium/pruned_transformer_0.pt",map_location="cpu",weights_only=False)
# pipe.transformer = transf
# task_totals,total,W_num,total_num=sd.collect_target_param_nums_sdxl(pipe=pipe,model_family="sd3", 
#                                                                     minlayer=0, maxlayer=23, 
#                                                                     target_modules=target_modules)
# print(total,"total_num")

# import torch 


# def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
#     finite_mask = torch.isfinite(x)
    
#     if finite_mask.sum() == 0:
#         return x
    
#     # 用布尔索引取视图，不创建新 tensor
#     x_finite = x[finite_mask]
#     x_min = x_finite.min()
#     x_max = x_finite.max()
    
#     if x_max - x_min < eps:
#         x[finite_mask] = 0.0
#         return x
    
#     # in-place 归一化
#     x[finite_mask] -= x_min
#     x[finite_mask] /= (x_max - x_min + eps)
    
#     return x
# t = torch.tensor([0.9,0.8,0.7,0.71,0.85,torch.inf])
# x= normalize(t)
# print(x)

from pathlib import Path
from modelscope.hub.snapshot_download import snapshot_download

MODELS = {
    "sdxl": {
        "repo_id": "AI-ModelScope/stable-diffusion-xl-base-1.0",
        "allow_patterns": [
            "model_index.json",
            "scheduler/**",
            "tokenizer/**",
            "tokenizer_2/**",
            "text_encoder/**",
            "text_encoder_2/**",
            "unet/**",
            "vae/**",
        ],
        "ignore_patterns": [
            "*.bin",
            "*.ckpt",
            "*.pt",
            "*fp32*",
            "*float32*",
            "*bf16*",
            "*fp8*",
            "*int8*",
        ],
    },
    "sd35_large": {
        "repo_id": "AI-ModelScope/stable-diffusion-3.5-large",
        "allow_patterns": [
            "model_index.json",
            "scheduler/**",
            "tokenizer/**",
            "tokenizer_2/**",
            "tokenizer_3/**",
            "text_encoder/**",
            "text_encoder_2/**",
            "text_encoder_3/**",
            "transformer/**",
            "vae/**",
            "text_encoders/t5xxl_fp16.safetensors",
            "text_encoders/clip_g.safetensors",
            "text_encoders/clip_l.safetensors",
            "sd3_large.safetensors",
        ],
        "ignore_patterns": [
            "*.bin",
            "*.ckpt",
            "*.pt",
            "*fp32*",
            "*float32*",
            "*bf16*",
            "*fp8*",
            "*int8*",
            "text_encoders/t5xxl_fp8_e4m3fn.safetensors",
        ],
    },
}

def download_model(name: str, root: str = "./modelscope_models"):
    cfg = MODELS[name]
    local_dir = Path(root) / name
    local_dir.mkdir(parents=True, exist_ok=True)

    out = snapshot_download(
        model_id=cfg["repo_id"],
        local_dir=str(local_dir),
        allow_patterns=cfg["allow_patterns"],
        ignore_patterns=cfg["ignore_patterns"],
    )
    print(f"downloaded: {out}")
    return out

if __name__ == "__main__":
    download_model("sdxl")
    download_model("sd35_large")