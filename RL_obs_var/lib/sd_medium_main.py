# 裁剪出最后的模型
import argparse
import copy
import json
import os
from pathlib import Path
import numpy as np
import torch
from diffusers import DiffusionPipeline, StableDiffusion3Pipeline, StableDiffusionXLPipeline
from dataloader import get_loaders
try:
    from prune import (
        _apply_sd3_attention_pruning,
        _apply_sd3_ffn_pruning,
        _apply_sdxl_attention_pruning,
        _apply_sdxl_ffn_pruning,
        _infer_attention_headsize,
        get_module_by_name,
        prune_OBS_Diff_Structured_sdxl,
        task_aware_prune,
        iter_prunable_blocks,
        iter_sdxl_transformer_blocks,
        resolve_model_family_from_pipe,
        get_prunable_root,
        find_layers,
        apply_concept,
    )
    from rl import RLSearchConfig, RLStructuredOBSPruner
except ImportError:
    from prune import (  # type: ignore
        _apply_sd3_attention_pruning,
        _apply_sd3_ffn_pruning,
        _apply_sdxl_attention_pruning,
        _apply_sdxl_ffn_pruning,
        _infer_attention_headsize,
        prune_OBS_Diff_Structured_sdxl,
        task_aware_prune,
        get_module_by_name,
        iter_prunable_blocks,
        iter_sdxl_transformer_blocks,
        resolve_model_family_from_pipe,
    )
    from rl import RLSearchConfig, RLStructuredOBSPruner  # type: ignore



def _load_pipeline(model_path, model_family, device, torch_dtype, local_files_only=True):
    if model_family == "sd3":
        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path, torch_dtype=torch_dtype, local_files_only=bool(local_files_only)
        )
        return pipe.to(device), "sd3"
    if model_family == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_path, torch_dtype=torch_dtype, local_files_only=bool(local_files_only)
        )
        return pipe.to(device), "sdxl"

    pipe = DiffusionPipeline.from_pretrained(model_path, torch_dtype=torch_dtype, local_files_only=bool(local_files_only))
    pipe = pipe.to(device)
    return pipe, resolve_model_family_from_pipe(pipe)



def project(pd,totals ,total_num,sparsity,now_param_nums,model_family):
    
    if model_family == "sdxl":
        all_keys = sorted(pd.keys())
        anchor_names = {"attn1.to_out.0", "attn2.to_out.0", "ff.net.2"}
        anchor_keys = [k for k in all_keys if isinstance(k, tuple) and len(k) >= 2 and k[1] in anchor_names]
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * total_num * sparsity for (b, n), v in pd.items()} # 应当裁剪的量
        num_max={}  # 这个应当是聚合产生的
        for k,v in num.items():

            if k[1] == "attn1.to_out.0":
                num_max[k]=now_param_nums[k]*0.8*4
            elif k[1]=="attn2.to_out.0":
                num_max[k]=now_param_nums[k]*0.8*8
            else :
                num_max[k]=now_param_nums[k]*0.8*3
        
        # 计算容器量,（现有参数-num）后的 
        ves = {}  # 容量
        out_d = {} # 溢出
        ves_num = 0
        out_num = 0
        for key in anchor_keys:
            n = max(0.0, float(num.get(key, 0.0)))
            m = max(0.0, float(num_max.get(key, 0.0)))
            if n>m : # 应当裁剪的大于最大裁剪，没有容量，只有溢出
                v=0
                out = n-m
                out_num+=out
            else:
                out = 0
                v = m-n
                ves_num+=v
            ves[key] = v
            out_d[key] = out

        # 计算每层应剪与最大剪之间的差，如果为正，需要调整裁剪量,重分配按照比重
        r = out_num/ves_num  # 溢出与容量的比为比例
        n= sparsity *total_num
        pd_num = {}
        pd_action = {}  # 映射
        
        for key in anchor_keys[::-1]:

            if num_max[key] >= num[key]:  # 说明这一层有余量
                pd_num[key]=num[key] + int(r*(num_max[key]-num[key])) # 当最大裁剪大于分配时
                
            else :   # 没有余量
                pd_num[key]= num_max[key] # 如果超出，直接最大
            
        for k,v in num.items():  # 如果分布只用来计算v*n*s 那么不需要除
            if k[1] == "attn1.to_out.0":
                pd_action[k] = pd_num[k]/(now_param_nums[k]*4)
            elif k[1]=="attn2.to_out.0":
                pd_action[k] = pd_num[k]/(now_param_nums[k]*8)
            else :
                pd_action[k] = pd_num[k]/(now_param_nums[k]*3)
    if model_family == "sd3":
        all_keys = sorted(pd.keys())
        anchor_names = {"attn.to_out.0", "ff.net.2", "ff_context.net.2"}
        anchor_keys = [k for k in all_keys if isinstance(k, tuple) and len(k) >= 2 and k[1] in anchor_names]
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * total_num * sparsity for (b, n), v in pd.items()} # 应当裁剪的量
        # num 要根据模块处理，或处理now_param_nums
        num_max={}  # 这个应当是聚合产生的
        for k,v in num.items():

            if k[1] == "attn.to_out.0":
                num_max[k]=now_param_nums[k]*0.8*8
            else :
                num_max[k]=now_param_nums[k]*0.8*2
        # 计算容器量,（现有参数-num）后的 
        ves = {}
        out_d = {}
        ves_num = 0
        out_num = 0
        for key in anchor_keys:
            n = max(0.0, float(num.get(key, 0.0)))
            m = max(0.0, float(num_max.get(key, 0.0)))

            if n>m : # 应当裁剪的大于最大裁剪，没有容量，只有溢出
                v=0
                out = n-m
                out_num+=out
            else:
                out = 0
                v = m-n
                ves_num+=v
            ves[key] = v
            out_d[key] = out

        r = out_num/ves_num  # 溢出与容量的比为比例
        n= sparsity *total_num
        pd_num = {}
        pd_action = {}
        pd_finally = {}
        for key in anchor_keys[::-1]:

            if num_max[key] >= num[key]:
                pd_num[key]=num[key] + int(r*(num_max[key]-num[key])) # 当最大裁剪大于分配时
                
            else :
                pd_num[key]= num_max[key] # 如果超出，直接最大

        
        for k,v in num.items():
            if k[1] == "attn.to_out.0":
                pd_action[k] = pd_num[k]/(now_param_nums[k]*8)
            else :
                pd_action[k] = pd_num[k]/(now_param_nums[k]*2)
            # 统计

        
    return pd_action

def build_timestep_weight(args):
    if args.timestep_weight_strategy == "linear_increase":
        return np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
    if args.timestep_weight_strategy == "linear_decrease":
        return np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
    if args.timestep_weight_strategy == "uniform":
        return np.ones(args.num_inference_steps)

    linear_space = np.arange(0, args.num_inference_steps)
    timestep_weight = args.timestep_min_weight + (
        args.timestep_max_weight - args.timestep_min_weight
    ) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
    if args.timestep_weight_strategy == "log_decrease":
        timestep_weight = timestep_weight[::-1]
    return timestep_weight

def resolve_target_modules(args, model_family):
    # SDXL 的 structured 路径对齐 Diff-ES：只剪 transformer block 里的
    # FFN 输出投影和两路 attention 输出投影，再把依赖层一起做通道裁剪。
    if args.sparsity_type in {"structured", "rl_structured"}:
        if model_family == "sdxl":
            return [
                "ff.net.2",
                "attn1.to_out.0",
                "attn2.to_out.0",
            ]
        return [
            "ff.net.2",
            "ff_context.net.2",
            "attn.to_out.0",
        ]

    if model_family == "sdxl":
        raise ValueError("SDXL support currently covers structured OBS-Diff pruning only.")

    return [
        "ff.net.2",
        "ff_context.net.2",
        "ff_context.net.0.proj",
        "ff.net.0.proj",
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_k_proj",
        "attn.add_q_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    ]


def check_num(args,pipe,model_family):

    if model_family == "sdxl":
        now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
        target_modules = ["attn1.to_out.0", "attn2.to_out.0", "ff.net.2"]
        
        # print(iter_sdxl_transformer_blocks(pipe.unet))
        for i,_, block in iter_sdxl_transformer_blocks(pipe.unet):
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    if name == "attn1.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num
                        # now_param_nums[(i, name)] = param_num*4
                    elif name == "attn2.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num
                        # now_param_nums[(i, name)] = param_num*8  # 这个文本注意力的参数比例大约是1:3
                    else:
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num
                        # now_param_nums[(i, name)] = param_num*3
    if model_family == "sd3":
        # ---------- 2) 统计当前每层参数量和可裁单位 ----------
        now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
        blocks = pipe.transformer.transformer_blocks
        target_modules = ["attn.to_out.0", "ff.net.2", "ff_context.net.2"]
        for i in range(0, args.maxlayer):
            block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    if name == "attn.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num
                        # now_param_nums[(i, name)] = param_num*8
                    else:
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num
                        # now_param_nums[(i, name)] = param_num*2

    return now_param_nums

def resolve_layer_range(args, model_root, model_family):
    # SD3 直接按 transformer block 计数；SDXL 需要先把 UNet 内部的
    # BasicTransformerBlock 展平成一个线性索引空间，方便复用现有 layer-range CLI。
    num_layers = len(iter_prunable_blocks(model_root, model_family))
    if args.minlayer is not None and args.maxlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = min(args.maxlayer, num_layers)
    elif args.minlayer is not None:
        args.minlayer = max(args.minlayer, 0)
        args.maxlayer = num_layers
    elif args.maxlayer is not None:
        args.maxlayer = min(args.maxlayer, num_layers)
        args.minlayer = 0
    else:
        args.minlayer = 0
        args.maxlayer = num_layers

    if model_family == "sd3" and args.sparsity_type == "structured" and args.maxlayer == num_layers:
        args.maxlayer = num_layers - 1

def collect_target_param_nums_sdxl(pipe,model_family, minlayer: int, maxlayer: int, target_modules):  # 收集参数的权重
    if model_family == "sd3":
        block_map =   pipe.transformer.transformer_blocks

        task_totals = {}
        all_totals = {}  # 所有线性层
        target_param_sum = 0
        total_param_sum = 0

        for i in range(minlayer, maxlayer):
            block = block_map[i]
            all_module_dict = find_layers(block)

            for name in target_modules:
                if name in all_module_dict:
                    m = all_module_dict[name]
                    param_num = sum(p.numel() for p in m.parameters(recurse=False))
                    task_totals[(i, name)] = param_num
                    target_param_sum += param_num

            for name, m in all_module_dict.items():
                param_num = sum(p.numel() for p in m.parameters(recurse=False))
                all_totals[(i, name)] = param_num
                total_param_sum += param_num
        # print(total_param_sum,"total",target_param_sum,"target",task_totals,"====",all_totals)
        # assert False
        return task_totals, all_totals, target_param_sum, total_param_sum
    if model_family == "sdxl":
        block_records = iter_sdxl_transformer_blocks(pipe.unet)
        block_map = {idx: block for idx, _, block in block_records}

        task_totals = {}
        all_totals = {}
        target_param_sum = 0
        total_param_sum = 0

        for i in range(minlayer, maxlayer):
            block = block_map[i]
            all_module_dict = find_layers(block)

            for name in target_modules:
                if name in all_module_dict:
                    m = all_module_dict[name]
                    param_num = sum(p.numel() for p in m.parameters(recurse=False))
                    task_totals[(i, name)] = param_num
                    target_param_sum += param_num

            for name, m in all_module_dict.items():
                param_num = sum(p.numel() for p in m.parameters(recurse=False))
                all_totals[(i, name)] = param_num
                total_param_sum += param_num
        return task_totals, all_totals, target_param_sum, total_param_sum

@torch.no_grad()
def apply_distribution_with_concept(args):
    dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
    device = torch.device(args.device)
    torch_dtype = dtype_map[args.dtype]
    if device.type == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    pipe, family = _load_pipeline(
        model_path=args.model_path,
        model_family=args.model_family,
        device=device,
        torch_dtype=torch_dtype,
        
    )
    if family not in {"sd3", "sdxl"}:
        raise ValueError(f"Unsupported family for this script: {family}")
    
    
    task_prompt = get_loaders(
        args.task_dataset,
        num_samples=args.num_samples
     )
    # 确定target_module,timestep
    model_root = get_prunable_root(pipe, family)
    model_root.eval()
    resolve_layer_range(args=args,model_root=model_root,model_family=args.model_family)
    target_modules = resolve_target_modules(args=args,model_family=args.model_family)
    timestep_weight = build_timestep_weight(args=args)
    
    # 统计相应的信息进行rl对象初始化
    task_totals,total,W_num,total_num = collect_target_param_nums_sdxl(pipe=pipe, model_family=args.model_family,
                                    minlayer=args.minlayer, maxlayer=args.maxlayer,target_modules=target_modules) # 统计层参数
    # total 是所有线性层
    cfg = RLSearchConfig()
    
    cfg.sample_num = 4096
    agent = RLStructuredOBSPruner(
        cfg=cfg,
        totals=total,
        target_global_sparsity=float(args.sparsity_ratio),
        device=device,
        W_num=W_num,
        total_num=total_num,
        pipe=pipe,
        arg=args,
    )
    base_path = Path (args.json_path)
    for i in range(0,8):  # 进行8次裁剪
        json_path=base_path/f"prune_num{i}.json"
        print(json_path)
        
        agent.load_replay_from_json(json_path=json_path)   # 导入json
        
        # block_records = iter_prunable_blocks(pipe.transformer if family == "sd3" else pipe.unet, family)
        # block_map = {idx: (path, block) for idx, path, block in block_records}
        # minlayer = 0 if args.minlayer is None else int(args.minlayer)
        # maxlayer = len(block_map) if args.maxlayer is None else int(args.maxlayer)
        # args.minlayer = minlayer
        # args.maxlayer = maxlayer
        now_num = check_num(args=args, pipe=pipe,model_family=args.model_family)
        pd_project = project(pd=agent.pd,totals=total,total_num=total_num,
                              sparsity=args.sparsity_ratio,
                              now_param_nums=now_num,
                              model_family=args.model_family) # 进行合理的投影

        block_records = iter_prunable_blocks(pipe.transformer if family == "sd3" else pipe.unet, family)
        block_map = {idx: (path, block) for idx, path, block in block_records}
        minlayer = 0 if args.minlayer is None else int(args.minlayer)
        maxlayer = len(block_map) if args.maxlayer is None else int(args.maxlayer)
        concept_path=apply_concept(args=args,pipe=pipe,prompts=task_prompt)
        args.concept_path = concept_path
        # 开始裁剪
        pipe = task_aware_prune(args=args,pipe=pipe,
                        sparsity=pd_project,target_modules=target_modules,
                        dev=agent.device,timestep_weight=timestep_weight,
                        agent=agent)
        # 开始保存
        os.makedirs(args.output_dir, exist_ok=True)
        if args.save_pipeline:
            model_path = str(Path(args.output_dir).resolve())
            core_name = f"pruned_transformer_{i}.pt" if family == "sd3" else f"pruned_unet_{i}.pt"
            core_path = Path(args.output_dir) / core_name
            core_obj = pipe.transformer if family == "sd3" else pipe.unet
            torch.save(core_obj, core_path)
            

       
    


def main():
    parser = argparse.ArgumentParser() 
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_family", type=str, default="sd3", choices=[ "sd3", "sdxl"])
    parser.add_argument("--concept_path", type=str, required=True, help="concept score .pt from concept.py")
    parser.add_argument("--minlayer", type=int, default=None)
    parser.add_argument("--maxlayer", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:1" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_pipeline", action="store_true", help="save full diffusers pipeline instead of core module")
    parser.add_argument("--json_path", type=str, default=None, help="report path or directory")
    parser.add_argument("--norm_dataset",type=str, default=None, help="dataset")
    parser.add_argument("--task_dataset",type=str, default=None, help="dataset")
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling the calibration data.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--height", type=int, default=512, help="Height of the image")
    parser.add_argument("--width", type=int, default=512, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--no_compensate", action="store_true", help="Skip error compensation in OBS-Diff")
    parser.add_argument("--num_pruned_groups", type=int, default=4, help="Number of pruned groups.")
    parser.add_argument(
        "--timestep_weight_strategy",
        type=str,
        default="uniform",
        choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"],
        help="Timestep weight strategy for calibration-time accumulation",
    )
    parser.add_argument("--timestep_min_weight", type=float, default=0.8, help="Min weight for timestep-aware weighting")
    parser.add_argument("--timestep_max_weight", type=float, default=1.2, help="Max weight for timestep-aware weighting")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of samples to use for calibration.")
    parser.add_argument("--sparsity_ratio", type=float, default=0, help="Sparsity level")
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4", "structured","rl_structured"])
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian dampening factor")
    parser.add_argument("--concept_n_est", type=int, default=1)
    parser.add_argument("--concept_fused_alpha",type=float,default = 0.5)
    parser.add_argument("--concept_fused_beta",type=float,default = 0.5)
    parser.add_argument("--concept_mode",type=str,default = "both")
    parser.add_argument(
        "--concept_disable_attention",
        action="store_true",
        help="Exclude attention layers from concept attribution.",
    )
    parser.add_argument(
        "--concept_disable_ff",
        action="store_true",
        help="Exclude FFN layers from concept attribution.",
    )
    
    args = parser.parse_args()
    
  
    apply_distribution_with_concept(args)


if __name__ == "__main__":
    main()


