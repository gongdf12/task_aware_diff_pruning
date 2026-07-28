
import copy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple,Dict
import json
import numpy as np
import torch
import torch.nn as nn
import os
from pathlib import Path
from modelscope import snapshot_download
import huggingface_hub
import huggingface_hub.file_download as fd
import transformers.utils.hub as tfhub
import ImageReward.models.BLIP.blip as blip_mod
import ImageReward.models.BLIP.blip_pretrain as blip_pretrain_mod
from transformers import BertTokenizer
import ImageReward as RM
import ImageReward.utils as IRU
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import math 


def _to_jsonable(obj):
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu()
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        # 关键：把 key 转成 str，避免 tuple key 报错
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)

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

def get_module_by_name(layer, name):  # 通过"attn.to_add_out" 这种点号路径，从一个 block 对象里拿到子模块实例。
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)  # 逐级取属性。
    return module

def _to_numpy_hwc_float01(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
        return arr

    if isinstance(img, torch.Tensor):
        x = img.detach().cpu().float()
        # CHW -> HWC
        if x.ndim == 3 and x.shape[0] in (1, 3):
            x = x.permute(1, 2, 0)
        arr = x.numpy()
    else:
        arr = np.asarray(img, dtype=np.float32)

    # 若是灰度 HxW，补成 HxWx1
    if arr.ndim == 2:
        arr = arr[..., None]

    # 若像素范围是 0~255，归一化到 0~1
    if arr.max() > 1.0:
        arr = arr / 255.0

    # 单通道扩展到3通道（可选）
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    return np.clip(arr, 0.0, 1.0)


def resolve_model_family_from_pipe(pipe):
    if hasattr(pipe, "transformer") and hasattr(pipe.transformer, "transformer_blocks"):
        return "sd3"
    if hasattr(pipe, "unet") and hasattr(pipe.unet, "down_blocks"):
        return "sdxl"
    raise ValueError(
        "Unable to infer model family from pipeline. "
        "Expected an SD3 transformer pipeline or an SDXL UNet pipeline."
    )


def get_model_adapter(model_family: str):
    if model_family == "sd3":
        return {
            "anchor_names": ["attn.to_out.0", "ff.net.2", "ff_context.net.2"],
            "prune_multipliers": {
                "attn.to_out.0": 8.0,
                "ff.net.2": 2.0,
                "ff_context.net.2": 2.0,
            },
            "tied_groups": {
                "attn.to_out.0": [
                    "attn.to_q",
                    "attn.to_k",
                    "attn.to_v",
                    "attn.add_k_proj",
                    "attn.add_q_proj",
                    "attn.add_v_proj",
                    "attn.to_out.0",
                    "attn.to_add_out",
                ],
                "ff.net.2": ["ff.net.0.proj", "ff.net.2"],
                "ff_context.net.2": ["ff_context.net.0.proj", "ff_context.net.2"],
            },
        }
    if model_family == "sdxl":
        return {
            "anchor_names": ["attn1.to_out.0", "attn2.to_out.0", "ff.net.2"],
            "prune_multipliers": {
                "attn1.to_out.0": 4.0,
                "attn2.to_out.0": 4.0,
                "ff.net.2": 2.0,
            },
            "tied_groups": {
                "attn1.to_out.0": ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"],
                "attn2.to_out.0": ["attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"],
                "ff.net.2": ["ff.net.0.proj", "ff.net.2"],
            },
        }
    raise ValueError(f"Unsupported model family: {model_family}")


def _iter_sdxl_transformer_blocks(unet):
    # Diff-ES 在 SDXL 上处理的是 UNet 中所有带 attention 的 BasicTransformerBlock。
    # 这里把 down/mid/up 三段里的 block 拉平成一个顺序列表，便于沿用 minlayer/maxlayer。
    block_records = []
    flat_idx = 0

    for stage_name in ("down_blocks", "mid_block", "up_blocks"):
        if stage_name == "mid_block":
            stage_block = getattr(unet, "mid_block", None)
            stage_items = [("mid_block", stage_block)] if stage_block is not None else []
        else:
            stage = getattr(unet, stage_name, None)
            stage_items = [] if stage is None else [(f"{stage_name}.{i}", block) for i, block in enumerate(stage)]

        for block_path, block in stage_items:
            attentions = getattr(block, "attentions", None)
            if attentions is None:
                continue

            for attn_idx, attn in enumerate(attentions):
                transformer_blocks = getattr(attn, "transformer_blocks", None)
                if transformer_blocks is None:
                    continue

                for tb_idx, tb in enumerate(transformer_blocks):
                    full_path = f"{block_path}.attentions.{attn_idx}.transformer_blocks.{tb_idx}"
                    block_records.append((flat_idx, full_path, tb))
                    flat_idx += 1

    return block_records




@dataclass
class RLSearchConfig:  # 这个地方设置了相关的超参数
    """
    Local copy of RLSearchConfig (kept intentionally lightweight so this module can be
    imported without torch_pruning / diffusers installed).

    You can also pass lib.rl_obsdiff_structured.RLSearchConfig to RLStructuredOBSPruner;
    the agent only reads these attributes (duck-typing).
    """

    # RLPruner-style hyperparameters
    iters: int = 1  # 迭代步数的超参数
    sample_num: int = 3  # 每一个采样的广度
    step_length: float = 0.5
    noise_var: float = 0.09
    probability_lower_bound: float = 1e-5
    greedy_epsilon: float = 0.4
    ppo_enable: bool = True
    ppo_clip: float = 0.25
    rl_epoch: int = 2 # 一轮进行几次采样与ppo跟新
    sample_step: int = 3 # 采样的深度
    num_prune_ratio : float = 0.1 # 一次裁剪活动所产生的裁剪量（也可以改成总的）
    # Optional evaluation fields (used by some callers; not required by this class itself)
    eval_num_prompts: int = 32
    eval_size : int = 4
    eval_num_inference_steps: int = 25
    eval_guidance_scale: float = 7.0
    imagereward_model: str = "ImageReward-v1.0"
    eval_seed: int = 0
    discount_factor : float = 0.9
   


@dataclass
class ReplayEntry:   # 三元组动作存储
    q_value: float
    prune_num : int 
    pd_action: Dict[Tuple[int, str], float]
    pd_project: Dict[Tuple[int, str], float] # 针对action在实际层上的投影，使用这个可以直接裁剪
   # model: Optional[nn.Module] = None
    
# 这个类最后的输出是{(0,'attn.0')：0.24,(0,"attn.1"):0.9,(1,'ff.2'):0.8,(1,'ff.3'):0.6...}这样一个对于层和名字确定的字典
class RLStructuredOBSPruner:
    def __init__(
        self,
        cfg: RLSearchConfig,  
        totals: Dict,   # 必须确定传入的层的形式为{(0,'attn.0'):param_weight,(0,"attn.1"):pw,(1,'ff.2'):pw,(1,'ff.3'):pw...}
        target_global_sparsity: float,
        *,
        headsize: int = 64,
        pd_init: str = "weights",
        device: Optional[torch.device] = None,
        W_num: int = 0,
        total_num,
        pipe,
        arg,
    ) -> None:

        self.cfg = cfg   # 关于超参数的设置
        self.totals = totals  # 模型中模块层的各种信息
        self.headsize = int(headsize)
        self.device = device or torch.device("cpu")
        self.sparsity = cfg.num_prune_ratio
        self.L = len(totals)
        self.rw = None
        self.total_num= total_num # 整个模型的参数
        self.prune_num = 0
        self.replay_bank = []
        self.replay = [[]]
        self.W = W_num # 整个模型目标模块的参数的数量
        self.pd = self._init_pd(pd_init=pd_init) # 形式上是一个字典类似{():float}
        self.pipe = pipe
        self.cur_step = 0
        self.prune_steps = 30
        self.explore_strategy = "cosine"
        self.model_family = resolve_model_family_from_pipe(pipe) if pipe is not None else "sd3"
        self.model_spec = get_model_adapter(self.model_family)
        self.arg = arg
        self.initial_greedy_epsilon = 0.4
        
    # -------------------------
    # Initialization / PD utils
    # -------------------------
    def _init_pd(self, pd_init: str="weights") -> Dict[Tuple[int, str], float]:  # 初始化开始的裁剪分布
        
        out = {}
        if pd_init not in ("uniform", "weights", "u_shaped","normal"):
            raise ValueError(f"pd_init must be 'uniform' or 'weights', got {pd_init}")

        if pd_init == "uniform":
            pd = torch.ones((self.L,), device=self.device, dtype=torch.float32) / float(self.L)
            return {k:pd[i] for i, (k, v) in enumerate(self.totals.items())}
        if pd_init == "weights":
            # weights: allocate more pruning "attention" to bigger parameter groups
            w = np.array(list(self.totals.values()), dtype=np.float64)
            # self.W = w.sum()
            
            if np.all(w == 0):
                pd = torch.ones((self.G,), device=self.device, dtype=torch.float32) / float(self.G)
            else:
                pd = torch.tensor(w / self.W, device=self.device, dtype=torch.float32)
                pd = torch.clamp(pd, min=self.cfg.probability_lower_bound)
                pd = pd / torch.sum(pd)
            return {k:pd[i] for i, (k, v) in enumerate(self.totals.items())}
        
        
        if pd_init == "u_shaped":
            # U型分布：两端概率高，中间概率低
            # 用余弦函数生成: 1 - cos(π * x) 形状，两端大中间小
            x = torch.linspace(0, 1, self.L, device=self.device)
            pd = 1.0 - torch.cos(2 * torch.pi * x)  # 两端高中间低
            pd = torch.clamp(pd, min=self.cfg.probability_lower_bound)
            pd = pd / torch.sum(pd)
            return {k: pd[i] for i, (k, v) in enumerate(self.totals.items())}

        if pd_init == "normal":
            # 正态分布：中间概率高，两端概率低
            # 以中心为均值，用高斯函数生成
            x = torch.linspace(-2, 2,self.L, device=self.device)  # 在 [-2, 2] 区间采样
            mu, sigma = 0.0, 1.0
            pd = torch.exp(-0.5 * ((x - mu) / sigma) ** 2)
            pd = torch.clamp(pd, min=self.cfg.probability_lower_bound)
            pd = pd / torch.sum(pd)
            return {k: pd[i] for i, (k, v) in enumerate(self.totals.items())}
    

    def reset(self, *, pd_init: str = "weights") -> None:
        self.pd = self._init_pd(pd_init=pd_init)
        self.replay.clear()
    
    
    def _iter_prunable_blocks(self):

        # 对外暴露统一的“可剪枝 block 迭代器”，上层无需关心 SD3 / SDXL 的内部拓扑差异。
        if self.model_family == "sd3":
            return [(idx, f"transformer_blocks.{idx}", block) for idx, block in enumerate(self.pipe.transformer_blocks)]
        if self.model_family == "sdxl":
            return _iter_sdxl_transformer_blocks(self.pipe.unet)
        raise ValueError(f"Unsupported model_family: {model_family}")
    

    def adjust_sparsity_for_diffusion_dependencies_fuse(
        self,
        pd,
    ) -> Dict[Tuple[int, str], float]:
        if self.model_family == "sdxl":
            return self._adjust_sparsity_sdxl(
                pd=pd,
            )
        return self._adjust_sparsity_sd3(
            pd=pd,
        )
    
    
    def _adjust_sparsity_sd3(
        self,
        pd,
        attn_anchor_name: str = "attn.to_out.0",
        ffn_img_anchor_name: str = "ff.net.2",
        ffn_ctx_anchor_name: str = "ff_context.net.2",
    ) -> Dict[Tuple[int, str], float]:
        """
        Input:
          pd_sparsity: dict of {(block_idx, module_name): sparsity_float}, where sparsity is a prune fraction
                      in [0,1] (0=no pruning, 1=prune all; practical code will clamp via min-keep rules).

        Output:
          A NEW dict with adjusted sparsities (original dict is not mutated).
        """
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * self.total_num * self.sparsity for (b, n), v in pd.items()}
        # 计算按照 pd*total*sp/w,得到正确的可以输入prune函数的裁剪率
        # 统计现在pipe的各层参数的量
        now_param_nums = {}  # (block_idx, name) -> param_num
        now = 0
        blocks = self.pipe.transformer.transformer_blocks
        target_modules = [attn_anchor_name,ffn_img_anchor_name,ffn_ctx_anchor_name]
        for i in range(0, self.arg.maxlayer):
            block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    m = all_module_dict[name]
                    # 该模块自身参数量（weight + bias 等）
                    param_num = sum(p.numel() for p in m.parameters(recurse=False))
                    now += param_num
                    now_param_nums[(i, name)] = param_num
        out = {}
        # 检查out中比例是否大于1，如果大于1，调用最优，如果没有最优按照减半直到小于1
        for k,v in num.items(): # k = (int,str),v 是该层的裁剪量
            if  k[1] == attn_anchor_name:
            
                out[k] = v/(self.totals[k]*8)
                justy = v / (now_param_nums[k]*8 ) #  要裁剪的与现实的比值
                if justy>=1:
                
                   out[k]=0.2*out[k]
                
            else :
                out[k] = v/(self.totals[k]*2)
                justy = v / (now_param_nums[k]*2 )  #  要裁剪的与现实的比值
                if justy>=1:
                    
                    out[k]=0.5*out[k]
        print(now/self.W,"判断是否模块参数变化---------")  
        r=0
        r1=0
        for k,v in num.items():
            r1+=out[k]*self.totals[k]
            # 计算整个裁剪的数量
            if k[1] == attn_anchor_name:
                r+=out[k]*self.totals[k]*8
            elif k[1] == ffn_img_anchor_name:
                r+=out[k]*self.totals[k]*2
            elif k[1] == ffn_ctx_anchor_name:
                r+=out[k]*self.totals[k]*2
        # print(out)
        # print(r1/self.W,)
        print(r/self.total_num,"--------是否满足这个比例---------")
        # assert False
        return out
    
    
    def _adjust_sparsity_sdxl(
        self,
        pd,
        attn1_anchor_name: str = "attn1.to_out.0",
        attn2_anchor_name: str = "attn2.to_out.0",
        ffn_img_anchor_name: str = "ff.net.2",
    ) -> Dict[Tuple[int, str], float]:
        num: Dict[Tuple[int, str], float] = {
            (int(b), str(n)): float(v) * self.total_num * self.sparsity for (b, n), v in pd.items()
        }
        now_param_nums = {}
        now = 0.0
        target_names = [attn1_anchor_name, attn2_anchor_name, ffn_img_anchor_name]
        target_keys = set(num.keys())
        for idx, block in enumerate(self._iter_prunable_blocks()):
            all_module_dict = find_layers(block)
            for name in target_names:
                key = (idx, name)
                if key not in target_keys:
                    continue
                if name in all_module_dict:
                    m = all_module_dict[name]
                    param_num = float(sum(p.numel() for p in m.parameters(recurse=False)))
                    now_param_nums[key] = param_num
                    now += param_num

        out = {}
        for k, v in num.items():
            if k[1] in {attn1_anchor_name, attn2_anchor_name}:
                denom = max(float(self.totals.get(k, 0.0)) * 4.0, 1e-12)
                out[k] = v / denom
                cap = max(float(now_param_nums.get(k, self.totals.get(k, 0.0))) * 4.0, 1e-12)
                if (v / cap) >= 1.0:
                    out[k] = 0.2 * out[k]
            else:
                denom = max(float(self.totals.get(k, 0.0)) * 2.0, 1e-12)
                out[k] = v / denom
                cap = max(float(now_param_nums.get(k, self.totals.get(k, 0.0))) * 2.0, 1e-12)
                if (v / cap) >= 1.0:
                    out[k] = 0.5 * out[k]

        if self.W > 0:
            print(now / self.W, "判断参数规模变化---------")
        r = 0.0
        for k in num.keys():
            if k[1] in {attn1_anchor_name, attn2_anchor_name}:
                r += out[k] * float(self.totals.get(k, 0.0)) * 4.0
            elif k[1] == ffn_img_anchor_name:
                r += out[k] * float(self.totals.get(k, 0.0)) * 3.0
        if self.total_num > 0:
            print(r / self.total_num, "--------是否满足这个比例---------")
        return out

    def sample_action_fuse(self):
        if self.model_family=="sd3":
            return self.sample_action_sd3()
        if self.model_family == "sdxl":
            return self._sample_action_sdxl()
    def sample_action_sd3(self) -> Dict[Tuple[int, str], float]:
        p_lb = float(self.cfg.probability_lower_bound)
        all_keys = sorted(self.pd.keys())
        anchor_names = {"attn.to_out.0", "ff.net.2", "ff_context.net.2"}
        anchor_keys = [k for k in all_keys if isinstance(k, tuple) and len(k) >= 2 and k[1] in anchor_names]
        if len(anchor_keys) == 0:
            return dict(self.pd)

        # ---------- 1) 基于当前pd采样 anchor 概率 ----------
        base = torch.tensor([max(float(self.pd[k]), p_lb) for k in anchor_keys], device=self.device, dtype=torch.float32)
        noise = torch.randn_like(base) * float(self.cfg.noise_var) * torch.rand(1, device=self.device).item()
        logits = torch.log(base) + noise
        p = torch.softmax(logits, dim=0)

        prior_attn = float(getattr(self.cfg, "prior_attn", 0.4))
        prior_ffn_img = float(getattr(self.cfg, "prior_ffn_img", 0.30))
        prior_ffn_ctx = float(getattr(self.cfg, "prior_ffn_ctx", 0.30))

        priors = []
        for k in anchor_keys:
            if k[1] == "attn.to_out.0":
                priors.append(prior_attn)
            elif k[1] == "ff.net.2":
                priors.append(prior_ffn_img)
            else:
                priors.append(prior_ffn_ctx)
        priors = torch.tensor(priors, device=self.device, dtype=torch.float32)

        p = torch.clamp(p * priors, min=p_lb)
        p = p / torch.sum(p)
        pd = {}
        for i, k in enumerate(anchor_keys):
            pd[k] = float(p[i])

        # ---------- 2) 统计当前每层参数量和可裁单位 ----------
        now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
       
        blocks = self.pipe.transformer.transformer_blocks
        target_modules = ["attn.to_out.0", "ff.net.2", "ff_context.net.2"]
        for i in range(0, self.arg.maxlayer):
            block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    if name == "attn.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*8
                    else:
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*2
        # 计算当前的p投影到各个层的裁剪量
        # print("========",now_param_nums)
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * self.total_num * self.sparsity for (b, n), v in pd.items()} # 应当裁剪的量
        # num 要根据模块处理，或处理now_param_nums
        num_max = {key: now_param_nums[key]*0.8 for key in anchor_keys} # 最大裁剪量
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
        n= self.sparsity *self.total_num
        pd_num = {}
        pd_action = {}
        pd_finally = {}
        for key in anchor_keys[::-1]:

            if num_max[key] >= num[key]:
                pd_num[key]=num[key] + int(r*(num_max[key]-num[key])) # 当最大裁剪大于分配时
                
            else :
                pd_num[key]= num_max[key] # 如果超出，直接最大
            pd_finally[key]=pd_num[key]/n   # 最后将这些从新映射为pd
        for k,v in num.items():
            if k[1] == "attn.to_out.0":
                pd_action[k] = pd_num[k]/(self.totals[k]*8)
            else :
                pd_action[k] = pd_num[k]/(self.totals[k]*2)
        return pd_action,pd_finally


    def _sample_action_sdxl(self):
        p_lb = float(self.cfg.probability_lower_bound)
        # max_layer_sparsity = float(getattr(self.cfg, "max_layer_sparsity", 0.95))
        # min_keep_heads = int(getattr(self.cfg, "min_keep_heads", 1))
        # min_keep_channels = int(getattr(self.cfg, "min_keep_channels", 614))

        all_keys = sorted(self.pd.keys())
        anchor_names = {"attn1.to_out.0", "attn2.to_out.0", "ff.net.2"}
        anchor_keys = [k for k in all_keys if isinstance(k, tuple) and len(k) >= 2 and k[1] in anchor_names]

        if len(anchor_keys) == 0:
            return dict(self.pd)

        # ---------- 1) 基于当前pd采样 anchor 概率 ----------
        base = torch.tensor([max(float(self.pd[k]), p_lb) for k in anchor_keys], device=self.device, dtype=torch.float32)
        noise = torch.randn_like(base) * float(self.cfg.noise_var) * torch.rand(1, device=self.device).item()
        logits = torch.log(base) + noise
        p = torch.softmax(logits, dim=0)

        prior_attn1 = 0.4
        prior_attn2 = 0.3
        prior_ffn = 0.3

        priors = []
        for k in anchor_keys:
            if k[1] == "attn1.to_out.0":
                priors.append(prior_attn1)
            elif k[1] == "attn2.to_out.0":
                priors.append(prior_attn2)
            else:
                priors.append(prior_ffn)
        priors = torch.tensor(priors, device=self.device, dtype=torch.float32)

        p = torch.clamp(p * priors, min=p_lb)
        p = p / torch.sum(p)
        pd = {}
        for i, k in enumerate(anchor_keys):
            pd[k] = float(p[i])

        # ---------- 2) 统计当前每层参数量和可裁单位 ----------
        now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
       
        # blocks = self.pipe.transformer.transformer_blocks
        target_modules = ["attn1.to_out.0", "attn2.to_out.0", "ff.net.2"]
        for i, block in enumerate(self._iter_prunable_blocks()):
            # block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    if name == "attn1.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*4
                    elif name == "attn2.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*8  # 这个文本注意力的参数比例大约是1:3
                    else:
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*3

        # 计算当前的p投影到各个层的裁剪量
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * self.total_num * self.sparsity for (b, n), v in pd.items()} # 应当裁剪的量
        # num 要根据模块处理，或处理now_param_nums
        num_max = {key: now_param_nums[key]*0.8 for key in anchor_keys} # 最大裁剪量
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

        # print(out,out_num,"dycaoliang")
        # 计算每层应剪与最大剪之间的差，如果为正，需要调整裁剪量,重分配按照比重
        r = out_num/ves_num  # 溢出与容量的比为比例
        n= self.sparsity *self.total_num
        pd_num = {}
        pd_action = {}  # 映射
        pd_finally = {} # 分布
        for key in anchor_keys[::-1]:

            if num_max[key] >= num[key]:  # 说明这一层有余量
                pd_num[key]=num[key] + int(r*(num_max[key]-num[key])) # 当最大裁剪大于分配时
                
            else :   # 没有余量
                pd_num[key]= num_max[key] # 如果超出，直接最大
            
            
            pd_finally[key]=pd_num[key]/n   # 最后将这些从新映射为pd
        # print(sum(pd_num.values()),n,sum(pd_finally.values()),"打印要裁剪的量")
        for k,v in num.items():  # 如果分布只用来计算v*n*s 那么不需要除
            if k[1] == "attn1.to_out.0":
                pd_action[k] = pd_num[k]/(self.totals[k]*4)
            elif k[1]=="attn2.to_out.0":
                pd_action[k] = pd_num[k]/(self.totals[k]*8)
            else :
                pd_action[k] = pd_num[k]/(self.totals[k]*3)
        # out=self.adjust_sparsity_for_diffusion_dependencies(pd = pd_finally)
        # assert False 
        return pd_action,pd_finally




    def step(self) -> None:
        """ Increment prune step and update relevant parameter"""
        self.cur_step += 1
        if self.cur_step <= self.prune_steps * 0.1:
            if self.explore_strategy == "linear":
                self.greedy_epsilon = max((1 - self.cur_step / (self.prune_steps * 0.1)) * self.initial_greedy_epsilon, 0)
            elif self.explore_strategy == "cosine":
                self.greedy_epsilon = max(0.5 * (1 + math.cos(math.pi * self.cur_step / (self.prune_steps * 0.1))) * self.initial_greedy_epsilon, 0)
        else:
            self.greedy_epsilon = 0

    def clear_cache(self) -> None:
        """ Clear the ReplayBuffer and model_info_list """
        self.ReplayBuffer.zero_()
        self.model_info_list = [None] * self.sample_num
    # 判断分布是否合适的函数，主要解决分布的是否可用，包括满足残差，满足层的结构，满足最小的变动
    
    def adjust_sparsity_for_diffusion_dependencies(
        self,
        pd,
        attn_anchor_name: str = "attn.to_out.0",
        ffn_img_anchor_name: str = "ff.net.2",
        ffn_ctx_anchor_name: str = "ff_context.net.2",
    ) -> Dict[Tuple[int, str], float]:
        """
        Input:
          pd_sparsity: dict of {(block_idx, module_name): sparsity_float}, where sparsity is a prune fraction
                      in [0,1] (0=no pruning, 1=prune all; practical code will clamp via min-keep rules).

        Output:
          A NEW dict with adjusted sparsities (original dict is not mutated).
        """
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * self.total_num * self.sparsity for (b, n), v in pd.items()}
        # 计算按照 pd*total*sp/w,得到正确的可以输入prune函数的裁剪率
        # 统计现在pipe的各层参数的量
        now_param_nums = {}  # (block_idx, name) -> param_num
        now = 0
        blocks = self.pipe.transformer.transformer_blocks
        target_modules = [attn_anchor_name,ffn_img_anchor_name,ffn_ctx_anchor_name]
        for i in range(0, 23):
            block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    m = all_module_dict[name]
                    # 该模块自身参数量（weight + bias 等）
                    param_num = sum(p.numel() for p in m.parameters(recurse=False))
                    now += param_num
                    now_param_nums[(i, name)] = param_num
        out = {}
        # 检查out中比例是否大于1，如果大于1，调用最优，如果没有最优按照减半直到小于1
        for k,v in num.items(): # k = (int,str),v 是该层的裁剪量
            if  k[1] == attn_anchor_name:
            
                out[k] = v/(self.totals[k]*8)
                justy = v / (now_param_nums[k]*8 ) #  要裁剪的与现实的比值
                if justy>=1:
                
                   out[k]=0.2*out[k]
                
            else :
                out[k] = v/(self.totals[k]*2)
                justy = v / (now_param_nums[k]*2 )  #  要裁剪的与现实的比值
                if justy>=1:
                    
                    out[k]=0.5*out[k]
        print(now/self.W,"判断是否模块参数变化---------")  
        r=0
        r1=0
        for k,v in num.items():
            r1+=out[k]*self.totals[k]
            # 计算整个裁剪的数量
            if k[1] == attn_anchor_name:
                r+=out[k]*self.totals[k]*8
            elif k[1] == ffn_img_anchor_name:
                r+=out[k]*self.totals[k]*2
            elif k[1] == ffn_ctx_anchor_name:
                r+=out[k]*self.totals[k]*2
        # print(out)
        # print(r1/self.W,)
        print(r/self.total_num,"--------是否满足这个比例---------")
        # assert False
        return out
    
    def sample_action(self) -> Dict[Tuple[int, str], float]:
        p_lb = float(self.cfg.probability_lower_bound)
        max_layer_sparsity = float(getattr(self.cfg, "max_layer_sparsity", 0.95))
        min_keep_heads = int(getattr(self.cfg, "min_keep_heads", 1))
        min_keep_channels = int(getattr(self.cfg, "min_keep_channels", 614))

        all_keys = sorted(self.pd.keys())
        anchor_names = {"attn.to_out.0", "ff.net.2", "ff_context.net.2"}
        anchor_keys = [k for k in all_keys if isinstance(k, tuple) and len(k) >= 2 and k[1] in anchor_names]

        if len(anchor_keys) == 0:
            return dict(self.pd)

        # ---------- 1) 基于当前pd采样 anchor 概率 ----------
        base = torch.tensor([max(float(self.pd[k]), p_lb) for k in anchor_keys], device=self.device, dtype=torch.float32)
        noise = torch.randn_like(base) * float(self.cfg.noise_var) * torch.rand(1, device=self.device).item()
        logits = torch.log(base) + noise
        p = torch.softmax(logits, dim=0)

        prior_attn = float(getattr(self.cfg, "prior_attn", 0.4))
        prior_ffn_img = float(getattr(self.cfg, "prior_ffn_img", 0.30))
        prior_ffn_ctx = float(getattr(self.cfg, "prior_ffn_ctx", 0.30))

        priors = []
        for k in anchor_keys:
            if k[1] == "attn.to_out.0":
                priors.append(prior_attn)
            elif k[1] == "ff.net.2":
                priors.append(prior_ffn_img)
            else:
                priors.append(prior_ffn_ctx)
        priors = torch.tensor(priors, device=self.device, dtype=torch.float32)

        p = torch.clamp(p * priors, min=p_lb)
        p = p / torch.sum(p)
        pd = {}
        for i, k in enumerate(anchor_keys):
            pd[k] = float(p[i])

        # ---------- 2) 统计当前每层参数量和可裁单位 ----------
        now_param_nums = {}  # (block_idx, name) -> param_num # 现有参数
       
        blocks = self.pipe.transformer.transformer_blocks
        target_modules = ["attn.to_out.0", "ff.net.2", "ff_context.net.2"]
        for i in range(0, 23):
            block = blocks[i]
            all_module_dict = find_layers(block)
            for name in target_modules:
                if name in all_module_dict:
                    if name == "attn.to_out.0":
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*8
                    else:
                        m = all_module_dict[name]
                        # 该模块自身参数量（weight + bias 等）
                        param_num = sum(p.numel() for p in m.parameters(recurse=False))
                        now_param_nums[(i, name)] = param_num*2
        # 计算当前的p投影到各个层的裁剪量
        num: Dict[Tuple[int, str], float] = {(int(b), str(n)): v * self.total_num * self.sparsity for (b, n), v in pd.items()} # 应当裁剪的量
        # num 要根据模块处理，或处理now_param_nums
        num_max = {key: now_param_nums[key]*0.8 for key in anchor_keys} # 最大裁剪量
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

        print(out,out_num,"dycaoliang")
        # 计算每层应剪与最大剪之间的差，如果为正，需要调整裁剪量,重分配按照比重
        r = out_num/ves_num  # 溢出与容量的比为比例
        n= self.sparsity *self.total_num
        pd_num = {}
        pd_action = {}
        pd_finally = {}
        for key in anchor_keys[::-1]:

            if num_max[key] >= num[key]:
                pd_num[key]=num[key] + int(r*(num_max[key]-num[key])) # 当最大裁剪大于分配时
                
            else :
                pd_num[key]= num_max[key] # 如果超出，直接最大
            pd_finally[key]=pd_num[key]/n   # 最后将这些从新映射为pd
        # print(sum(pd_num.values()),n,sum(pd_finally.values()),"打印要裁剪的量")
        for k,v in num.items():
            if k[1] == "attn.to_out.0":
                pd_action[k] = pd_num[k]/(self.totals[k]*8)
            else :
                pd_action[k] = pd_num[k]/(self.totals[k]*2)
        # out=self.adjust_sparsity_for_diffusion_dependencies(pd = pd_finally)
        # assert False 
        return pd_action,pd_finally

    # 只有这个地方更新pd
    def _pd_update_ppo(self) -> torch.Tensor:  # ppo更新动作
        """
        Follow RLPruner update:
          pd <- pd + step_length*(optimal - pd), clamp, (optional PPO clip), renorm.
        """
        # print(self.replay_bank,"+++++++++++++++++++++++++")
        keys = sorted(self.pd.keys())
        P_lb = float(self.cfg.probability_lower_bound)
        original = torch.tensor([float(self.pd[k]) for k in keys], device=self.device, dtype=torch.float32)
        optimal_pd = torch.tensor([float(self.replay_bank[0].pd_action[k]) for k in keys], device=self.device, dtype=torch.float32)
        updated = original + float(self.cfg.step_length) * (optimal_pd - original)
        updated = torch.clamp(updated, min=P_lb)
        updated = updated / torch.sum(updated)

        if bool(self.cfg.ppo_enable):
            o = original.clone()
            o[o == 0] = 1e-6
            ratio = updated / o
            updated = torch.clamp(ratio, 1.0 - float(self.cfg.ppo_clip), 1.0 + float(self.cfg.ppo_clip)) * o
            updated = torch.clamp(updated, min=P_lb)
            updated = updated / torch.sum(updated)
        self.pd = {key:float(updated[i]) for i, key in enumerate(keys)}
        # 加入整理函数函数
        
        
        return updated - original
    
   
       # -------------------------
    
    
    
    # Replay buffer / selection,这个地方需要一个函数存储最优模型与裁剪的信息,可以放到push_replay中
    # -------------------------
    def push_replay(self, q_value: float, action,project) -> None:
        self.replay_bank.append(ReplayEntry(q_value=float(q_value), prune_num=self.prune_num,pd_action = action,pd_project = project))
        self.replay_bank.sort(key=lambda e: e.q_value, reverse=True)
        if len(self.replay_bank) > 10: # 动作池子是10
            self.replay_bank = self.replay_bank[: int(10)]
    
    def get_replay(self,merge):
        # 用来处理接受到的传递的动作
        self.replay_bank+=merge
        self.replay_bank.sort(key=lambda e: e.q_value, reverse=True)
        if len(self.replay_bank) > 10: # 动作池子是10
            self.replay_bank = self.replay_bank[: int(10)]
        self.replay.append(self.replay_bank)  # 将replay_rank加入replay保存
        

       
    def best_entry(self) -> ReplayEntry:
        if not self.replay_bank:
            raise RuntimeError("Replay buffer is empty; run sampling first.")
        return self.replay_bank[0]

    def select_final_entry(self) -> ReplayEntry:
        """
        Epsilon-greedy selection, like RLPruner's get_optimal_compressed_model().
        """
        n = len(self.replay_bank)
        if n <= 1:
            return self.best_entry()
        if torch.rand(1).item() < float(self.cfg.greedy_epsilon): # 这个是探索分支，通过随机数选择是否进入这个分支
            idx = int(torch.randint(0, n, (1,)).item())
            return self.replay_bank[idx]
        return self.best_entry()
    
    # Q 价值函数的计算部分
    
    def _load_imagereward_model(self,model_name: str = "ImageReward-v1.0"):
        
        ms_image_reward_dir = "/root/autodl-tmp/modelscope_models/imagereward"
        ms_bert_dir = "/root/autodl-tmp/modelscope_models/bert_base_uncased"

        # ImageReward：本地必须存在（不建议再走 snapshot_download("zai-org/ImageReward")）
        if not Path(ms_image_reward_dir).exists():
            ms_image_reward_dir = "/root/autodl-tmp/modelscope_models/imagereward"

        # bert：本地没有就在线下载
        if not Path(ms_bert_dir).exists():
            try:
                ms_bert_dir = snapshot_download("AI-ModelScope/bert-base-uncased")
            except Exception as e:
                raise RuntimeError(f"bert-base-uncased 下载失败，且本地不存在: {e}")
        # 给 bert 补一个可选空文件（防止 transformers 请求它时报错）
        added = Path(ms_bert_dir) / "added_tokens.json"
        if not added.exists():
            added.write_text("{}", encoding="utf-8")

        repo_to_dir = {
            "THUDM/ImageReward": Path(ms_image_reward_dir),
            "bert-base-uncased": Path(ms_bert_dir),
        }
        def _ms_hf_hub_download(repo_id, filename, *args, **kwargs):
            rid = repo_id.split("@")[0]
            if rid in repo_to_dir:
                p = repo_to_dir[rid] / filename.replace("\\", "/")
                if p.is_file():
                    print(f"[ms-hit] {rid}/{filename} -> {p}")
                    return str(p)
                # 可选文件兜底
                if rid == "bert-base-uncased" and filename == "added_tokens.json":
                    return str(added)
                raise FileNotFoundError(f"Missing {rid}/{filename} in {repo_to_dir[rid]}")
            raise FileNotFoundError(f"Repo {rid} is not mapped to ModelScope")

        def init_tokenizer_local():
            tok = BertTokenizer.from_pretrained(ms_bert_dir, local_files_only=True)
            tok.add_special_tokens({'bos_token': '[DEC]'})
            tok.add_special_tokens({'additional_special_tokens': ['[ENC]']})
            tok.enc_token_id = tok.additional_special_tokens_ids[0]
            return tok
        huggingface_hub.hf_hub_download = _ms_hf_hub_download
        fd.hf_hub_download = _ms_hf_hub_download
        tfhub.hf_hub_download = _ms_hf_hub_download
        blip_mod.init_tokenizer = init_tokenizer_local
        blip_pretrain_mod.init_tokenizer = init_tokenizer_local
        IRU.hf_hub_download = _ms_hf_hub_download
        self.rw = RM.load(model_name,download_root="/root/autodl-tmp/modelscope_models/imagereward")
        self.rw = self.rw.to(self.device).eval()
            
    
    
    def mean_ssim(self,
            original_images,
            current_images,
        ) -> float:
            if len(original_images) != len(current_images):
                raise ValueError("original_images 和 current_images 长度必须一致")

            scores = []
            for img_a, img_b in zip(original_images, current_images):
                a = _to_numpy_hwc_float01(img_a)
                b = _to_numpy_hwc_float01(img_b)

                if a.shape != b.shape:
                    raise ValueError(f"图像尺寸不一致: {a.shape} vs {b.shape}")

                score = ssim(a, b, channel_axis=-1, data_range=1.0)
                scores.append(float(score))

            return float(np.mean(scores)) if scores else 0.0

    def q_from_ssim(self,orignal_images,pipe,prompts,height: int = 1024,width: int = 1024,num_inference_steps=25,guidance_scale=7.0,seed = 0,):

            steps = num_inference_steps
            gs = guidance_scale
            sd = seed
            
            gen_device = self.device
            now_images = pipe(
                prompt=prompts,
                height=int(height),
                width=int(width),
                num_inference_steps=steps,
                guidance_scale=gs,
                generator=torch.Generator(gen_device).manual_seed(sd),
            ).images
            return self.mean_ssim(orignal_images,now_images)


    @torch.no_grad()
    def q_from_imagereward(
        self,
        pipe,
        rm_model,
        prompts: List[str],
        *,
        height: int = 512,
        width: int = 512,
        num_inference_steps=25,
        guidance_scale=7.0,
        seed = 0,
    ) -> float:
        """
        Q-value estimator based on ImageReward.

        Returns:
          Mean ImageReward score over prompts (higher is better).
        """
        steps = num_inference_steps
        gs = guidance_scale
        sd = seed
        
        # gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        batch_size = self.cfg.eval_size
        num_batches = (len(prompts) + batch_size - 1) // batch_size
        # print(num_batches,"打印num_batch")
        scores=[]
        for i in range(num_batches):
            prompt_num = prompts[i * batch_size:(i + 1) * batch_size]
            images = pipe(
                prompt=prompt_num,
                height=int(height),
                width=int(width),
                num_inference_steps=steps,
                guidance_scale=gs,
                generator=torch.Generator(self.device).manual_seed(sd),
            ).images
            # print("进入q的图片")
            # RM.score supports list inputs in common ImageReward releases. Fall back to per-item if not.
        
            scores+=[rm_model.score(p, img) for p, img in zip(prompt_num, images)]
        
        reward = sum(scores) / len(scores)
        print(reward,"=================")
        return reward
        
            
    def save_replay0_to_json(self, output_dir: str, file_name: str) -> str:
        """Save replay[0] to a JSON file and return the saved file path."""
        if not self.replay:
            raise RuntimeError("Replay buffer is empty; cannot save replay[0].")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        safe_name = str(file_name).strip()
        if not safe_name:
            raise ValueError("file_name cannot be empty.")
        if not safe_name.lower().endswith(".json"):
            safe_name += ".json"
        out_path = out_dir / safe_name

        entry = self.replay[0][0]
       

        payload = {
            "q_value": entry.q_value,
            "pd_action": entry.pd_action,
            "pd_project": entry.pd_project
            
        }

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(_to_jsonable(payload), f, ensure_ascii=False, indent=2)
        return str(out_path)

    def save_replay_to_json(self, output_dir: str, file_name: str = "replay_all.json") -> str:
        if not self.replay or not any(len(row) > 0 for row in self.replay):
            raise RuntimeError("Replay buffer is empty; cannot save.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        safe_name = str(file_name).strip() or "replay_all.json"
        if not safe_name.lower().endswith(".json"):
            safe_name += ".json"
        out_path = out_dir / safe_name

        payload = []
        for prune_num, row in enumerate(self.replay):          # 行：prune_num
            for col_idx, entry in enumerate(row):              # 列：该 prune_num 下第几个 entry
                pd_action = [
                    {
                        "block_idx": int(b),
                        "module_name": str(n),
                        "value": float(v),
                    }
                    for (b, n), v in entry.pd_action.items()
                ]

                # 兼容没有 pd_project 字段的情况
                pd_project_map = getattr(entry, "pd_project", entry.pd_action)
                pd_project = [
                    {
                        "block_idx": int(b),
                        "module_name": str(n),
                        "value": float(v),
                    }
                    for (b, n), v in pd_project_map.items()
                ]

                payload.append(
                    {
                        "prune_num": prune_num,   # 行号
                        "col_idx": col_idx,       # 列号
                        "q_value": float(entry.q_value),
                        "pd_action": pd_action,
                        "pd_project": pd_project,
                    }
                )

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return str(out_path)

    def load_replay_from_json(
        self,
        json_path: str,
        *,
        prune_num: Optional[int] = None,
        replace_stage: bool = True,
        set_current_pd: bool = True,
        sort_by_q: bool = True,
    ) -> List[ReplayEntry]:

        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, dict):
            raw_entries = [payload]
        elif isinstance(payload, list):
            raw_entries = payload
        else:
            raise TypeError(f"Unsupported JSON payload type: {type(payload)!r}")
        
        best_raw = max(raw_entries, key=lambda x: float(x.get("q_value", 0.0)))

        raw_pd_action = best_raw.get("pd_action")
        if not isinstance(raw_pd_action, list):
            raise TypeError("`pd_action` must be a list of {block_idx, module_name, value} items.")
        
        pd_action: Dict[Tuple[int, str], float] = {}
        for item in raw_pd_action:
            if not isinstance(item, dict):
                raise TypeError(f"Each pd_action item must be a dict, got {type(item)!r}")
            if "block_idx" not in item or "module_name" not in item or "value" not in item:
                raise KeyError("Each pd_action item must contain block_idx, module_name, and value.")

            key = (int(item["block_idx"]), str(item["module_name"]))
            pd_action[key] = float(item["value"])
        
        self.pd = copy.deepcopy(pd_action)
        print(self.pd)
        return self.pd