# 这个用于分布式训练sd1arge
import argparse
import copy
import gc
import json
import os
from typing import Dict, List, Tuple
import time
import numpy as np
import torch
import torch.distributed as dist


import tempfile
import os
import sys
from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel
from diffusers import DiffusionPipeline, StableDiffusionXLPipeline, StableDiffusion3Pipeline
from dataloader import get_loaders
from prune import task_aware_prune,prune_OBS_Diff_Structured_sdxl
# from diffusers import StableDiffusion3Pipeline
from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
import tqdm
import torch.nn as nn
from typing import Callable, List, Optional, Tuple,Dict
import copy
from pathlib import Path
from prune import (
    check_size,
    check_sparsity,
    count_prunable_blocks,
    find_layers,
    get_prunable_root,
    prune_OBS_Diff,
    prune_OBS_Diff_Structured,
    prune_OBS_Diff_Structured_sdxl,
    iter_sdxl_transformer_blocks,
    resolve_model_family_from_pipe,
    rl_prune_OBS_Diff_Structured,
)
# import faulthandler
# faulthandler.enable()
os.environ["TMPDIR"] = "/root/autodl-tmp/tmp"
tempfile.tempdir = "/root/autodl-tmp/tmp"

Key = Tuple[int, str]
TARGET_MODULES = ["ff.net.2", "ff_context.net.2", "attn.to_out.0"]
ALL_MoDULES = [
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
def count_params(m):
    return sum(p.numel() for p in m.parameters())

def find_layers(module, layers=[nn.Linear], name=''):  
    '''  递归遍历一个模块，把所有 nn.Linear默认收集成 {完整名字: 模块对象} 的 dict。
    你后面用这些 key 去匹配 "attn.to_q"、"ff.net.2" 等名字。逐行/逐块：'''
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res
def ddp_barrier(local_rank):
    if dist.is_available() and dist.is_initialized():
        dist.barrier(device_ids=[local_rank])

def sample_trajectory(
    hyper,
    cur_step: int,
    agent,
    original_model ,
    target_modules,
    timestep_weight,
    rm_model,
    eval_prompts,
    q_value_dict: Dict[int, torch.Tensor],
    id = None, # 这个是存储模型的编号，和cur_step合起来可以锁定唯一父模型
    td = None,
) -> None:
    """
    DFS sampler
    """
    if cur_step+agent.prune_num+1 == 9:      # 当裁剪到0.9 时直接返回
        return
    if cur_step == int(agent.cfg.sample_step):
        return
    
    cur_n = agent.cfg.sample_num
    q_value_dict[cur_step] = torch.zeros((cur_n,), dtype=torch.float32) # 每一个记录的是一个model_id对应的Q
   
    for i in range(cur_n):
        # generated_model = copy.deepcopy(original_model).to(agent.device) # 拷贝老的模型
        if cur_step ==0 :
            temp_dir = tempfile.TemporaryDirectory(dir="/root/autodl-tmp/tmp") # 创建临时文件夹
            td = temp_dir.name
            print(td,"-----临时文件夹--------")
            # 当模型在第一层的时候不考虑i,此时也不能放在临时文件夹中，会被销毁，放入save_model
            load_path =   os.path.join(hyper.save_model, "base_step_0.pt")    # 上一个采样步的地址
        else :
            td = td 
            load_path =   os.path.join(td, f"base_step{cur_step}_{id}.pt")    # 上一个采样步的地址
        
        if not os.path.exists(load_path):  # 判断文件是否存在
           # 先保存再从保存的模型中开始调用
           #    torch.save(original_model.transformer, load_path) # 为空将传入的模型存入CPU内存
           save_model(original_model,load_path)
           

        # generated_model = torch.load(load_path, map_location=agent.device,weights_only=False)        # 从cpu和内存导入模型
        # original_model.transformer = generated_model
        original_model = load_model(original_model,load_path)
        
        project,action = agent.sample_action()   # 生成裁剪动作
        #  裁剪模型
        pipe = task_aware_prune(args=hyper,
                    pipe=original_model, 
                    sparsity = project,
                    target_modules=target_modules, 
                    dev=agent.device,
                    timestep_weight=timestep_weight,
                    agent=agent)
        
        # 计算及时奖励
        q = agent.q_from_imagereward(
            pipe=pipe,
            rm_model =rm_model,
            prompts=eval_prompts,
        )  
        q_value_dict[cur_step][i] = float(q)  # 奖励添加
        # 递归调用
        sample_trajectory(cur_step=cur_step + 1, 
                          hyper=hyper,
                          original_model=pipe, 
                          agent=agent,
                          target_modules=target_modules,
                          timestep_weight=timestep_weight,
                          rm_model=rm_model,
                          eval_prompts=eval_prompts,
                          q_value_dict=q_value_dict,
                          id=i,
                          td=td
                    )
        # 计算奖励
        if cur_step + 1 in q_value_dict:
            q_value_dict[cur_step][i] += agent.cfg.discount_factor * torch.max(q_value_dict[cur_step + 1])
        # 这个字典的关键字为采样的步骤，但是对应list【i】是在这个步骤的第i次尝试，只有当采用步骤为0才知道会知道这个动作的好坏
        # 将这些存入buffer
        if cur_step == 0:
            agent.push_replay(
                    q_value=q_value_dict[0][i],
                    action=action,
                    project = project,
            )
            # 临时文件夹的删除
            temp_dir.cleanup() # 整个采样完成，删除临时文件夹
            print('-----------------   finish a dsf',agent.device)
def sample_trajectory_copy(   
    # 这个函数传入应当是pipe 和 一个基transformer模型，先copy transformer然后将copy与pipe组合生成待裁剪模型，这样可以避免污染
    hyper,
    cur_step: int,
    agent,
    pipe ,
    transformer,
    target_modules,
    timestep_weight,
    rm_model,
    eval_prompts,
    q_value_dict: Dict[int, torch.Tensor],
   
) -> None:
    """
    DFS sampler,这个是copy版本
    """
    if cur_step == int(agent.cfg.sample_step):
        return
    
    cur_n = agent.cfg.sample_num
    q_value_dict[cur_step] = torch.zeros((cur_n,), dtype=torch.float32) # 每一个记录的是一个model_id对应的Q
   
    for i in range(cur_n):
        # 拷贝 pipe的transformer模块
        generated_model_transformer = copy.deepcopy(transformer).to(agent.device).eval()
        pipe.transformer = generated_model_transformer
        generated_model = pipe 
        project,action = agent.sample_action()   # 生成裁剪动作
        #  裁剪模型
        pipe = task_aware_prune(args=hyper,
                    pipe=generated_model, 
                    sparsity = project,
                    target_modules=target_modules, 
                    dev=agent.device,
                    timestep_weight=timestep_weight,
                    agent=agent)
        q = agent.q_from_imagereward(
            pipe=pipe,
            rm_model =rm_model,
            prompts=eval_prompts,
        )  
        
        q_value_dict[cur_step][i] = float(q)  # 奖励添加
        
        next_transformer = pipe.transformer
        # 递归调用
        sample_trajectory_copy(cur_step=cur_step + 1, 
                          hyper=hyper,
                          pipe=pipe, 
                          transformer = next_transformer,
                          agent=agent,
                          target_modules=target_modules,
                          timestep_weight=timestep_weight,
                          rm_model=rm_model,
                          eval_prompts=eval_prompts,
                          q_value_dict=q_value_dict,
                          td=td)
        # 计算奖励
        if cur_step + 1 in q_value_dict:
            q_value_dict[cur_step][i] += agent.cfg.discount_factor * torch.max(q_value_dict[cur_step + 1])
        # 这个字典的关键字为采样的步骤，但是对应list【i】是在这个步骤的第i次尝试，只有当采用步骤为0才知道会知道这个动作的好坏
        # 将这些存入buffer
        if cur_step == 0:
            agent.push_replay(
                ReplayEntry(
                    q_value=float(q),
                    action=action,
                    project = project,
                )
            )

  
def rl_search_and_prune(
    *,
    hyper ,
    original_model ,
    prune_agent,
    rm_model,
    eval_prompts,
    target_modules,
    timestep_weight,
    rank,

) -> Tuple[nn.Module, float]:
    best_Q = 0
    print(prune_agent.cfg,'-------')
    # 进行新的采样，清理save_model文件夹
    # file_path = Path(hyper.save_model+"/base_step_0.pt") # 将上一轮的这个文件清理干净

    # if file_path.exists():
    #     file_path.unlink()
    #     print(f"Deleted: {file_path}")
    # else:
    #     print(f"File not found: {file_path}")
    if rank ==0:
        file_path = Path(hyper.save_model+"/base_step_0.pt") # 将上一轮的这个文件清理干净

        if file_path.exists():
            file_path.unlink()
            print(f"Deleted: {file_path}")
        else:
            print(f"File not found: {file_path}")
        
        # torch.save(original_model.transformer, file_path)
        save_model(original_model,file_path)
   
    dist.barrier()
    
    for rl_epoch in range(0,prune_agent.cfg.rl_epoch):
        Q_dict = {}
        torch.cuda.empty_cache()
        sample_trajectory(
                    hyper=hyper,
                    cur_step=0,
                    original_model=original_model,
                    rm_model=rm_model,
                    eval_prompts=eval_prompts,
                    agent=prune_agent,
                    q_value_dict=Q_dict,
                    target_modules=target_modules,
                    timestep_weight=timestep_weight,
                    
                    )
        print("have finish a  sample -----------",rl_epoch,)
        cur_Q_v = torch.max(Q_dict[0]).item()
        if cur_Q_v > best_Q:
            best_Q = cur_Q_v
            pd= prune_agent._pd_update_ppo() # 更新pd
    
    best_model = prune_agent.select_final_entry()  # 这个best_model是一个replaybuffer类型的
    return best_model,best_Q

def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)  # 先绑定本进程GPU

        #device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="gloo", 
                                init_method="env://",
                                rank=rank,
                                world_size=world_size,
                                device_id=device,
                                )

        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_distributed(enabled: bool):
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def compute_timestep_weight(args) -> np.ndarray:
    if args.timestep_weight_strategy == "linear_increase":
        timestep_weight = np.linspace(args.timestep_min_weight, args.timestep_max_weight, args.num_inference_steps)
    elif args.timestep_weight_strategy == "linear_decrease":
        timestep_weight = np.linspace(args.timestep_max_weight, args.timestep_min_weight, args.num_inference_steps)
    elif args.timestep_weight_strategy == "uniform":
        timestep_weight = np.ones(args.num_inference_steps)
    elif args.timestep_weight_strategy == "log_increase":
        linear_space = np.arange(0, args.num_inference_steps)
        timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)

    elif args.timestep_weight_strategy == "log_decrease":
        linear_space = np.arange(0, args.num_inference_steps)
        timestep_weight = args.timestep_min_weight + (args.timestep_max_weight - args.timestep_min_weight) / np.log(args.num_inference_steps) * np.log(1 + linear_space)
        timestep_weight = timestep_weight[::-1]
    return timestep_weight
    
    



def split_count(total: int, rank: int, world_size: int) -> int:
    base = total // world_size
    rem = total % world_size
    # print(base + (1 if rank < rem else 0),rem,"--------")
    # assert False
    return base 

def iter_prunable_blocks(model_root, model_family):
    # 对外暴露统一的“可剪枝 block 迭代器”，上层无需关心 SD3 / SDXL 的内部拓扑差异。
    if model_family == "sd3":
        return [(idx, f"transformer_blocks.{idx}", block) for idx, block in enumerate(model_root.transformer_blocks)]
    if model_family == "sdxl":
        return iter_sdxl_transformer_blocks(model_root)
    raise ValueError(f"Unsupported model_family: {model_family}")


def collect_target_param_nums_sdxl(pipe, minlayer: int, maxlayer: int, target_modules):  # 收集参数的权重
    # block_records = iter_sdxl_transformer_blocks(pipe.transformer)
    block_map =   pipe.transformer.transformer_blocks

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


def update_pd(agent,optimal_pd) :  # pd更新
        keys = sorted(agent.pd.keys())
        P_lb = float(agent.cfg.probability_lower_bound)
        original = torch.tensor([float(agent.pd[k]) for k in keys], device=agent.device, dtype=torch.float32)
        optimal_pd = torch.tensor([float(optimal_pd.pd_action[k]) for k in keys], device=agent.device, dtype=torch.float32)
        print(torch.sum(optimal_pd),"观察是否成功传递---------")
        updated = original + float(agent.cfg.step_length) * (optimal_pd - original)
        updated = torch.clamp(updated, min=P_lb)
        updated = updated / torch.sum(updated)

        if bool(agent.cfg.ppo_enable):
            o = original.clone()
            o[o == 0] = 1e-6
            ratio = updated / o
            updated = torch.clamp(ratio, 1.0 - float(agent.cfg.ppo_clip), 1.0 + float(agent.cfg.ppo_clip)) * o
            updated = torch.clamp(updated, min=P_lb)
            updated = updated / torch.sum(updated)
        agent.pd = {k: float(updated[i].item()) for i, k in enumerate(keys)}
        
        
        

def build_cfg(args, sample_num: int) -> RLSearchConfig:
    cfg = RLSearchConfig()
    # cfg.sample_num = int(sample_num)  # 采样广度，也是用于分配任务的
    cfg.rl_epoch = int(sample_num)  # 更新多少次ppo
    # cfg.iters = int(args.rl_iters)
    # cfg.step_length = float(args.rl_step_length)
    # cfg.noise_var = float(args.rl_noise_var)
    # cfg.greedy_epsilon = float(args.rl_greedy_epsilon)
    # cfg.ppo_enable = bool(args.rl_ppo_enable)
    # cfg.ppo_clip = float(args.rl_ppo_clip)
    # cfg.imagereward_model = str(args.imagereward_model)
    # cfg.eval_num_prompts = int(args.eval_num_prompts)
    # cfg.eval_num_inference_steps = int(args.eval_num_inference_steps)
    # cfg.eval_guidance_scale = float(args.eval_guidance_scale)
    # cfg.eval_seed = int(args.eval_seed)
    return cfg

def _map_to_rows(d: Dict[Key, float]) -> List[Dict]:
    rows = []
    for (b, n), v in d.items():
        rows.append({
            "block_idx": int(b),
            "module_name": str(n),
            "value": float(v),
        })
    return rows

def _rows_to_map(rows: List[Dict]) -> Dict[Key, float]:
    return {
        (int(x["block_idx"]), str(x["module_name"])): float(x["value"])
        for x in rows
    }
def replay_to_payload(replay) -> List[Dict]:
    out = []
    for e in replay:
        out.append({
            "prune_num":int(e.prune_num),
            "q_value": float(e.q_value),
            "pd_action": _map_to_rows(e.pd_action),
            "pd_project": _map_to_rows(e.pd_project),  # 新增
        })
    return out


def payload_to_project(payload_item: Dict) -> Dict[Key, float]:
     return _rows_to_map(payload_item["pd_project"])

def payload_to_replay_entry(payload_item: Dict):
    return ReplayEntry(
        prune_num= int(payload_item["prune_num"]),
        q_value=float(payload_item["q_value"]),
        pd_action=_rows_to_map(payload_item["pd_action"]),
        pd_project=_rows_to_map(payload_item.get("pd_project", payload_item["pd_action"])),
    )

def save_json(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, help='text-to-image model, e.g. SD3')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4", "structured","rl_structured"])
    parser.add_argument("--prune_method", type=str, choices=["magnitude", "wanda", "OBS-Diff", "OBS-Diff-Structured", "dsnot", "magnitude_structured","rl_OBS_Diff_Structured"])
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    parser.add_argument('--dataset', type=str, default="gcc3m", help='Dataset to use for calibration.')
    parser.add_argument('--num_samples', type=int, default=50, help='Number of samples to use for calibration.')
    parser.add_argument('--minlayer', type=int, default=None, help='Minimum layer to prune')
    parser.add_argument('--maxlayer', type=int, default=None, help='Maximum layer to prune')
    parser.add_argument('--demo_evaluate', action="store_true", help="A single image evaluation by the pruned model")
    parser.add_argument("--demo_dir", type=str, default="eval_output.png", help="Path to save the demo images.")
    parser.add_argument("--num_pruned_groups", type=int, default=4, help="Number of pruned groups.")
    parser.add_argument("--timestep_weight_strategy", type=str, default="uniform", 
                       choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"], help="Timestep weight strategy for Hessian update")
    parser.add_argument("--timestep_min_weight", type=float, default=0.8, help="Min weight for timestep-aware weighting")
    parser.add_argument("--timestep_max_weight", type=float, default=1.2, help="Max weight for timestep-aware weighting")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--height", type=int, default=512, help="Height of the image")
    parser.add_argument("--width", type=int, default=512, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--no_compensate", action="store_true", help="Skip error compensation in OBS-Diff")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian dampening factor")
    parser.add_argument('--norm_dataset', type=str, default="gcc3m", help='Dataset to use for calibration.')
    parser.add_argument('--task_dataset', type=str, default="task_aware", help='Dataset to use for calibration.')
    parser.add_argument("--prune_num",type=int,default=4)
    parser.add_argument("--rl_sample_num", type=int, default=12)
    parser.add_argument("--model_family",type=str,default="sdxl", help='model to sparsite')
    args = parser.parse_args()

    return args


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


def resolve_layer_range(args, model_root, model_family):
    # SD3 直接按 transformer block 计数；SDXL 需要先把 UNet 内部的
    # BasicTransformerBlock 展平成一个线性索引空间，方便复用现有 layer-range CLI。
    num_layers = count_prunable_blocks(model_root, model_family)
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

def resolve_model_family_from_pipe(pipe):
    # 这里不依赖 pipeline 类型名，直接按主干模块结构判断，避免和 diffusers 版本细节耦合。
    if hasattr(pipe, "transformer") and hasattr(pipe.transformer, "transformer_blocks"):
        return "sd3"
    if hasattr(pipe, "unet") and hasattr(pipe.unet, "down_blocks"):
        return "sdxl"
    raise ValueError(
        "Unable to infer model family from pipeline. "
        "Expected an SD3 transformer pipeline or an SDXL UNet pipeline."
    )

def load_pipeline(args, dtype, device):
    # `auto` 分支允许直接传 HF pipeline 目录，不强制用户手动声明家族。
    if args.model_family == "sd3":
        pipe = StableDiffusion3Pipeline.from_pretrained(args.model_path, variant="fp16",
    torch_dtype=torch.float16,
    use_safetensors=True,)
        # pipe.transformer.enable_gradient_checkpointing()
        return pipe.to(device), "sd3"
    if args.model_family == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
        # pipe.unet.enable_gradient_checkpointing()
        return pipe.to(device), "sdxl"

    pipe = DiffusionPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    pipe = pipe.to(device)
    # pipe.enable_gradient_checkpointing()
    return pipe, resolve_model_family_from_pipe(pipe)

def disable_gc_before_full_save(pipe):
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return

    if hasattr(transformer, "disable_gradient_checkpointing"):
        transformer.disable_gradient_checkpointing()

    # 保险处理：清掉残留引用
    for m in transformer.modules():
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = False
        if hasattr(m, "_gradient_checkpointing_func"):
            m._gradient_checkpointing_func = None

def save_model(pipe,path):
    # disable_gc_before_full_save(pipe)
    torch.save(pipe.transformer,path)
    
def load_model(pipe,path):
    model=torch.load(path,map_location="cuda",weights_only=False)
    pipe.transformer = model
    # pipe.transformer.enable_gradient_checkpointing()
    # print("导入模型时加入了梯度保存点")
    return pipe

def main():
    args = get_args()
    ddp, rank, world_size, local_rank = setup_distributed()

    try:
        seed = args.seed + rank
        np.random.seed(seed)
        torch.manual_seed(seed)

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        timestep_weight = compute_timestep_weight(args)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        print(f"[rank {rank}] loading model on {device}")
        pipe, model_family = load_pipeline(args, dtype, device)
        model_root = get_prunable_root(pipe,model_family)
        model_root.eval()

        resolve_layer_range(args, model_root = model_root,model_family = model_family)
        # args.minlayer = minlayer
        # args.maxlayer = maxlayer
        print(f"pruning from layer {args.minlayer} to {args.maxlayer}")
        print(f"use device {device}")

        target_modules = resolve_target_modules(args, model_family)

        local_samples = split_count(int(args.rl_sample_num), rank, world_size)
        task_totals,total,W_num,total_num = collect_target_param_nums_sdxl(pipe, args.minlayer, args.maxlayer,target_modules) # 统计层参数
        # 为每个rank分配好探索的次数
        cfg = build_cfg(args, sample_num=max(1, local_samples))
        
        agent = RLStructuredOBSPruner(cfg=cfg,totals=task_totals,target_global_sparsity=args.sparsity_ratio,device=device,W_num = W_num,total_num =total_num,pipe=pipe,arg=args)
        agent._init_pd(pd_init="weights") # 对 pd 进行初始化
        # print("pd init 完成================")
        agent._load_imagereward_model()  # 评估模型
        rm_model = agent.rw
        # 导入评估数据集
        eval_data  = get_loaders(args.task_dataset, 
            num_samples=int(agent.cfg.eval_num_prompts)
        )
        # print(eval_data,"打印评测的集合")
        # assert False
        prune_num = int(round(args.sparsity_ratio/cfg.num_prune_ratio))
        # print(prune_num)
        # assert False
        if rank == 0: # 只有当rank=0时存储
            # torch.save(pipe.transformer,args.save_model+"/best_0_model.pt")
            save_model(pipe,args.save_model+"/best_0_model.pt")
        best_prune = None # 这个需要与其他节点交流才能确定
        for i in range(0,prune_num):   # 裁剪的阶段
            agent.prune_num = i
            agent.replay_bank = []
            load_path = os.path.join(args.save_model,f"best_{i-1}_model.pt")
            if  os.path.exists(load_path):
                # last_model=torch.load(load_path,map_location=agent.device,weights_only=False)
                # pipe.transformer = last_model
                pipe = load_model(pipe,load_path)
                pipe = task_aware_prune(args=args,
                                        pipe=pipe,
                                        sparsity=best_prune,
                                        target_modules=target_modules,
                                        timestep_weight=timestep_weight,
                                        agent=agent,
                                        dev=agent.device)
                if rank ==0 :
                    save_path = os.path.join(args.save_model,f"best_{i}_model.pt")
                    # torch.save(pipe.transformer,save_path) # 保存模型
                    save_model(pipe,save_path)
                    # json_name = os.path.join(args.save_model, f"prune_num{i}.json" )# 保存json
                    # save_json(path=json_name)
            
            great_prune,Q = rl_search_and_prune(
                    hyper=args,
                    original_model=pipe,
                    eval_prompts=eval_data,
                    rm_model=rm_model,
                    prune_agent=agent,
                    target_modules=target_modules,
                    timestep_weight=timestep_weight,
                    rank=rank
                    )
            
            
            local_payload = replay_to_payload(agent.replay_bank) # 将探索结果汇总

            if ddp:   # 通信，搜集探索结果 ,同时也要更新self.PD
                gathered = [None for _ in range(world_size)]
                dist.barrier()
                dist.all_gather_object(gathered, local_payload)
                merged = []
                for chunk in gathered:
                    if chunk:
                        merged.extend(chunk)
                
            else:
                merged = local_payload

            
            merged.sort(key=lambda x: x["q_value"], reverse=True)
            merged = merged[: int(args.rl_sample_num)]
            print(f"[rank 0] merged candidates: {len(merged)}")
            # best_prune = payload_to_project(merged[0]) # 反序列化为project字典
            pd_return =  payload_to_replay_entry(merged[0])
            merge_reply = [payload_to_replay_entry(item) for item in merged]
            agent.get_replay(merge_reply) # 将传过来的探索加入agent
            best_prune = agent.select_final_entry().pd_project # 再取agent中的最优
            # 更新自己本地agent的pd

            update_pd(agent=agent,optimal_pd=pd_return)
            agent.step()
            if rank == 0:    
                if merged:
                    print(f"[rank 0] best q_value: {merged[0]['q_value']:.6f}")
                save_json(args.save_model+f"/prune_num{i}.json", merged) #
        # 裁剪出最终版本
        if rank ==0:
            # last_model=torch.load(args.save_model+f"/best_{prune_num-1}_model.pt",map_location="cuda:0",weights_only=False)
            # pipe.transformer = last_model
            pipe = load_model(pipe,args.save_model+f"/best_{prune_num-1}_model.pt")
            # 这个best_prune已经赋值过了
            pipe = task_aware_prune(args=args,
                                    pipe=pipe,
                                    sparsity=best_prune, 
                                    target_modules=target_modules,
                                    timestep_weight=timestep_weight,
                                    agent=agent,
                                    dev=agent.device)
            # torch.save(pipe.transformer,args.save_model+f"/best_{prune_num}_model.pt")
            save_model(pipe,args.save_model+f"/best_{prune_num}_model.pt")
                    
               
    finally:
        cleanup_distributed(ddp)


if __name__ == "__main__":
    main()