import argparse
import os 
import numpy as np
import torch
import tempfile
import os
import sys
from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel

from dataloader import get_loaders
from prune import task_aware_prune
from diffusers import StableDiffusion3Pipeline
from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
import tqdm
import torch.nn as nn
from typing import Callable, List, Optional, Tuple,Dict
import copy
from pathlib import Path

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
def param_w(pipe,target_modules):
    blocks = pipe.transformer.transformer_blocks
    W = 0
    target_param_nums = {}  # (block_idx, name) -> param_num
    for i in range(0, 23):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                m = all_module_dict[name]
                # 该模块自身参数量（weight + bias 等）
                param_num = sum(p.numel() for p in m.parameters(recurse=False))
                W+=param_num
                target_param_nums[(i, name)] = param_num
    return W


target_modules = [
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


pipe = StableDiffusion3Pipeline.from_pretrained(
        '/home/gdf/prune_sd3/sd3-medium-diffusers' ,
        torch_dtype=torch.float16
    ).to("cuda")
pipe.transformer.eval()
W1 = param_w(pipe=pipe,target_modules=target_modules)
model = torch.load("/home/gdf/prune_sd3/save_model/best_3_model.pt",map_location="cuda",weights_only=False)
pipe.transformer = model
# W2 = param_w(pipe=pipe,target_modules=target_modules)
# model2 = torch.load("/home/gdf/prune_sd3/save_model/pruned_model.pth",map_location="cuda",weights_only=False)
# pipe.transformer = model2
# W3=param_w(pipe=pipe,target_modules=target_modules)
# print(W2/W1)
# print(W3/W1)
height = 1024
width = 1024
num_inference_steps = 25
guidance_scale = 7.0

image = pipe(
    prompt="A cat holding a sign that says hello world",
    height=height,
    width=width,
    num_inference_steps=num_inference_steps,
    guidance_scale=guidance_scale,
    generator=torch.Generator("cuda").manual_seed(0)
).images[0] 
os.makedirs("./eval_output", exist_ok=True)
image.save(f"./eval_output/rl_Structured_test.png")
print(f"save image to ./eval_output/rl_Structured_test70.png")