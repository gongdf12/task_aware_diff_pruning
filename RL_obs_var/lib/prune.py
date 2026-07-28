import time 
import heapq 
import torch 
import torch.nn as nn 
from OBS_Diff import OBS_Diff 
from OBS_Diff_Structured import OBS_Diff_Structured, OBS_Diff_Structured_Joint_Attn #,Diff_Structured_task_aware,Diff_Structured_Join_Attn_task_aware
from OBS_Diff_Structured import OBS_Diff_Structured_main,OBS_Diff_Structured_Joint_Attn_main
from collections import defaultdict
from dataloader import get_loaders 
from collections import OrderedDict
import numpy as np
import torch_pruning as tp
from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
from diffusers import StableDiffusion3Pipeline
import gc
from wanda_diff import WandaStructuredPruner,WandaDiffPruner,WandaStructuredJointAttnPruner

from Diff_Structure import Diff_Structured_task_aware,Diff_Structured_Join_Attn_task_aware





def get_module_by_name(layer, name):  # 通过"attn.to_add_out" 这种点号路径，从一个 block 对象里拿到子模块实例。
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)  # 逐级取属性。
    return module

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

def check_sparsity(transformer_model, target_names):
    # 用途：统计“指定后缀名”的线性层里，权重张量有多少个 0，用于查看剪完后的稀疏率（不改变模型）。
    
    print("\n" + "="*50)
    print("Calculating Sparsity for Target Modules...")
    print("="*50)

    all_linear_layers = find_layers(transformer_model)

    individual_sparsities = OrderedDict()
    
    total_target_params = 0
    total_target_zeros = 0


    for layer_name, layer_module in all_linear_layers.items():
        is_target = False
        for target_suffix in target_names:
            if layer_name.endswith(target_suffix): # 这个是python的字符串方法检查layer_name是否以target_suffix结尾
                is_target = True
                break
        
        if is_target:
            weight = layer_module.weight
            # 统计对应层的0个数并且计算稀疏率
            if weight.numel() > 0:
                zeros = torch.sum(weight == 0).item()
                total = weight.numel()
                sparsity_percentage = (zeros / total) * 100 if total > 0 else 0
                
                individual_sparsities[layer_name] = sparsity_percentage
                
                total_target_zeros += zeros
                total_target_params += total

    print("--- Individual Module Sparsity ---")
    if not individual_sparsities:
        print("No target modules found.")
    else:
        for name, sparsity in individual_sparsities.items():
            print(f"{name:<50s} | Sparsity: {sparsity:.4f}%")
            
    print("--- Aggregate Sparsity for Targets ---")
    if total_target_params > 0:
        aggregate_percentage = (total_target_zeros / total_target_params) * 100
        print(f"Total Parameters in Target Modules : {total_target_params}")
        print(f"Zero Parameters in Target Modules  : {total_target_zeros}")
        print(f"Overall Sparsity of Target Modules : {aggregate_percentage:.4f}%")
    else:
        print("No parameters found in target modules.")
    
    print("\n" + "="*50)
    print("Calculation finished.")
    print("="*50)

    return aggregate_percentage

def check_size(transformer_model, target_names):
    # 打印函数无返回
    print("\n" + "="*50)
    print("Checking Size for Target Modules...")
    print("="*50)

    all_linear_layers = find_layers(transformer_model)

    individual_sparsities = OrderedDict()
    individual_sparsities_structured = OrderedDict()
    individual_sparsities_bias = OrderedDict()
    total_target_params = 0
    total_target_zeros = 0
    expanded_target_names = list(target_names)
    if "ff.net.2" in target_names:  # mlp图像 / SDXL ff
        expanded_target_names.append("ff.net.0.proj")
    if "ff_context.net.2" in target_names:  # mlp文本
        expanded_target_names.append("ff_context.net.0.proj")
    if "attn.to_out.0" in target_names:    # SD3 注意力头
        expanded_target_names.append("attn.to_add_out")
        expanded_target_names.append("attn.to_q")
        expanded_target_names.append("attn.to_k")
        expanded_target_names.append("attn.to_v")
        expanded_target_names.append("attn.add_k_proj")
        expanded_target_names.append("attn.add_q_proj")
        expanded_target_names.append("attn.add_v_proj")
    if "attn1.to_out.0" in target_names:   # SDXL self-attention
        expanded_target_names.append("attn1.to_q")
        expanded_target_names.append("attn1.to_k")
        expanded_target_names.append("attn1.to_v")
    if "attn2.to_out.0" in target_names:   # SDXL cross-attention
        expanded_target_names.append("attn2.to_q")
        expanded_target_names.append("attn2.to_k")
        expanded_target_names.append("attn2.to_v")
    
    
    # 统计稀疏率
    for layer_name, layer_module in all_linear_layers.items():
        is_target = False
        for target_suffix in expanded_target_names:
            if layer_name.endswith(target_suffix):
                is_target = True
                break
        
        if is_target:
            weight = layer_module.weight
            
            if weight.numel() > 0:
                zeros = torch.sum(weight == 0).item()
                total = weight.numel()
                sparsity_percentage = (zeros / total) * 100 if total > 0 else 0

                individual_sparsities[layer_name] = sparsity_percentage
                individual_sparsities_structured[layer_name] = layer_module.weight.shape
                # individual_sparsities_bias[layer_name] = layer_module.bias.shape
                individual_sparsities_bias[layer_name] = None if layer_module.bias is None else layer_module.bias.shape
                total_target_zeros += zeros
                total_target_params += total

    print("\n--- Individual Module Sparsity ---")
    if not individual_sparsities:
        print("No target modules found.")
    else:
        #打印需要被裁剪模型层的名字，大小，形状
        for name, sparsity in individual_sparsities.items():
            print(f"{name:<50s} | {individual_sparsities_structured[name]} {individual_sparsities_bias[name]}")
            
    
    
    print("\n" + "="*50)
    print("Calculation finished.")
    print("="*50)
    
def truncate_prompts_for_clip(pipe, prompts):
    """Truncate prompts to CLIP token length limit to avoid runtime truncation warnings."""
    if not isinstance(prompts, list):
        prompts = [prompts]

    clip_tokenizers = []
    for name in ("tokenizer", "tokenizer_2"):
        tok = getattr(pipe, name, None)
        if tok is not None and hasattr(tok, "model_max_length"):
            clip_tokenizers.append(tok)

    if not clip_tokenizers:
        return prompts

    # Reuse the strictest CLIP tokenizer limit exposed by the active pipeline.
    max_len = min(int(tok.model_max_length) for tok in clip_tokenizers)
    tok = clip_tokenizers[0]

    truncated = []
    for p in prompts:
        text = p if isinstance(p, str) else str(p)
        input_ids = tok(
            text,
            truncation=True,
            max_length=max_len,
            return_attention_mask=False,
        )["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        truncated.append(tok.decode(input_ids, skip_special_tokens=True))
    return truncated


def group_modules_with_parallelism(target_pruned_modules, num_groups,model_family="sd3"):
    #  分组处理，将 必须一起处理分到一个组 避免结构依赖问题
    if model_family == "sd3":
        parallel_sets_rules = [
            {"attn.to_q", "attn.to_k", "attn.to_v", "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj"},
            {"attn.to_out.0", "attn.to_add_out"},
            {"ff_context.net.0.proj", "ff.net.0.proj"},
            {"ff.net.2", "ff_context.net.2"},
        ] # 集合列表
    elif model_family=="sdxl":
         parallel_sets_rules = [
            {"attn1.to_out.0", "attn2.to_out.0"},
            {"ff.net.2"},
        ]
    modules_by_block = defaultdict(list)  # 创建一个字典,定义为list
    for block_idx, name in target_pruned_modules: # 按照层将要处理的名字加入字典的列表中
        modules_by_block[block_idx].append(name)  

    groupable_items = []
    
    for block_idx in sorted(modules_by_block.keys()):
        block_modules = set(modules_by_block[block_idx])  #  将这一层的名字列表变成集合
        processed_modules = set()

        for p_set in parallel_sets_rules:
            intersection = block_modules.intersection(p_set) #取集合交集
            if intersection:
                parallel_unit = [(block_idx, name) for name in sorted(list(intersection))] # 排序以保证确定性
                groupable_items.append(parallel_unit) # 排序好的交集入组
                processed_modules.update(intersection)
        
        remaining_modules = block_modules - processed_modules
        for name in sorted(list(remaining_modules)):
            groupable_items.append([(block_idx, name)])

    num_items = len(groupable_items)
    print(f"num_items: {num_items}")
    if num_items == 0:
        return []

    group_size = num_items // num_groups
    remainder = num_items % num_groups 
    
    if group_size == 0:
        group_size = 1
        num_groups = num_items
        remainder = 0
    
    final_groups = []
    start_index = 0
    for i in range(num_groups):  # 
        end_index = start_index + group_size + (1 if i < remainder else 0)
        
        # e.g., [ [(0, 'ff.net.2'), (0, 'ff_context.net.2')], [(0, 'attn.to_q')] ]
        current_chunk = groupable_items[start_index:end_index]
        
        flat_group = [module for unit in current_chunk for module in unit]
        final_groups.append(flat_group)
        # 拿一段长度的unit然后展平，长度固定
        start_index = end_index

    return final_groups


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

def get_prunable_root(pipe, model_family):
    # 统一返回“真正会被剪枝”的主体模块：
    # SD3 是 MMDiT transformer，SDXL 是 UNet。
    if model_family == "sd3":
        return pipe.transformer
    if model_family == "sdxl":
        return pipe.unet
    raise ValueError(f"Unsupported model_family: {model_family}")

def iter_sdxl_transformer_blocks(unet):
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


def iter_prunable_blocks(model_root, model_family):
    # 对外暴露统一的“可剪枝 block 迭代器”，上层无需关心 SD3 / SDXL 的内部拓扑差异。
    if model_family == "sd3":
        return [(idx, f"transformer_blocks.{idx}", block) for idx, block in enumerate(model_root.transformer_blocks)]
    if model_family == "sdxl":
        return iter_sdxl_transformer_blocks(model_root)
    raise ValueError(f"Unsupported model_family: {model_family}")


def count_prunable_blocks(model_root, model_family):
    return len(iter_prunable_blocks(model_root, model_family))



def create_hook_fn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):  # 这个钩子用于购置hessian近似
        step = step_info["current"]
        pruner = pruner_dict[(block_idx, layer_name)]
        
        # get the input data
        input_data = input[0].data

        current_weight = timestep_weight[step]
        num_samples = input_data.shape[0]
        W_new = current_weight * num_samples
        
        input_data = input_data * np.sqrt(current_weight) #等价于让 Hessian 累积变成带权的 Σ w * x x^T
        # call add_batch, pass the weighted input data
        pruner.add_batch(input_data, output.data, W_new)
        #msg = f"Updated Hessian for Block {block_idx}, {layer_name}, Step {step}, Input Shape: {input[0].shape}, Weight: {timestep_weight[step]:.4f}"
        #logger.info(msg)  
    return hook_fn

def create_hook_fn_Joint_Attn(block_idx, layer_name, pruner_dict, timestep_weight):
    '''用途：给 joint attention 的两个输出投影attn.to_out.0 和 attn.to_add_out注册 hook但共用一个 pruner 对象，因为 structured head 剪枝需要同时考虑两条分支。
'''
    def hook_fn(module, input, output):
        step = step_info["current"]
        if layer_name == "attn.to_add_out":
            pruner = pruner_dict[(block_idx, "attn.to_out.0")]
        else:
            pruner = pruner_dict[(block_idx, layer_name)]
        
        # get the input data
        input_data = input[0].data

        current_weight = timestep_weight[step]
        num_samples = input_data.shape[0]  # 这个实际上是batch，即用于去取期望加权
        W_new = current_weight * num_samples
        
        input_data = input_data * np.sqrt(current_weight)
        # call add_batch, pass the weighted input data
        # add_batch的定义在裁剪里面
        #print(f"input_data.shape: {input_data.shape}")
        #print(f"layer_name: {layer_name}")
        pruner.add_batch(input_data, output.data, layer_name, W_new)
        #print(f"input_data.shape: {input_data.shape}")
        #print(f"layer_name: {layer_name}")
        #msg = f"Updated Hessian for Block {block_idx}, {layer_name}, Step {step}, Input Shape: {input[0].shape}, Weight: {timestep_weight[step]:.4f}"
        #print(msg)  
    return hook_fn

def create_wanda_hook_fn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):
        del module
        step = step_info["current"]
        pruner = pruner_dict[(block_idx, layer_name)]
        input_data = input[0].data
        current_weight = float(timestep_weight[step])
        pruner.add_batch(input_data, output.data, current_weight)
    return hook_fn


def create_wanda_hook_fn_joint_attn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):
        del module
        step = step_info["current"]
        pruner = pruner_dict[(block_idx, "attn.to_out.0")]
        input_data = input[0].data
        current_weight = float(timestep_weight[step])
        pruner.add_batch(input_data, output.data, layer_name, current_weight)
    return hook_fn




step_info = {"current": 0}
# callback function, update the step value in step_info after each denoising step
def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    step_info["current"] += 1  
    return callback_kwargs

def _get_generator_device(dev):
    return dev.type if hasattr(dev, "type") else "cuda"


def _infer_attention_headsize(attn_module, to_out_module, fallback=64):
    # SDXL 各层 head dim 可能不想写死；优先从当前模块形状反推，失败再退回经验值。
    heads = int(getattr(attn_module, "heads", 0))
    inner_dim = int(getattr(to_out_module, "in_features", 0))
    if heads > 0 and inner_dim > 0 and inner_dim % heads == 0:
        return inner_dim // heads

    to_q = getattr(attn_module, "to_q", None)
    out_features = int(getattr(to_q, "out_features", 0)) if to_q is not None else 0
    if heads > 0 and out_features > 0 and out_features % heads == 0:
        return out_features // heads

    return fallback


def _apply_sdxl_ffn_pruning(block, pruned_idx):
    # SDXL 的 FFN 前半段是 GEGLU：ff.net.0.proj 先输出 2 * hidden_dim，
    # 再在激活里按 [value, gate] 两半配对生成 ff.net.2 看到的 hidden_dim。
    # 因此如果裁掉 ff.net.2 的第 i 个输入通道，ff.net.0.proj 里要同步裁掉
    # 第 i 个 value 通道和第 i 个 gate 通道；不能只删一半。
    fc2 = get_module_by_name(block, "ff.net.2")
    fc1 = get_module_by_name(block, "ff.net.0.proj")
    idx = pruned_idx.tolist()

    hidden_dim = int(getattr(fc2, "in_features", 0))
    if hidden_dim <= 0:
        raise ValueError("Unexpected SDXL FFN structure: ff.net.2 has no valid in_features.")
    if int(getattr(fc1, "out_features", 0)) != hidden_dim * 2:
        raise ValueError(
            "Unexpected SDXL FFN structure: ff.net.0.proj out_features is not 2x ff.net.2 in_features."
        )

    paired_idx = sorted(idx + [i + hidden_dim for i in idx])
    tp.prune_linear_in_channels(fc2, idx)
    tp.prune_linear_out_channels(fc1, paired_idx)



def _apply_sdxl_attention_pruning(block, attn_name, pruned_idx, headsize):
    # SDXL 的单路 attention 需要保持 q/k/v 与 to_out 的 inner_dim 一致；
    # 因此以 to_out 的输入通道为主，联动裁剪 q/k/v 的输出通道。
    attn_module = get_module_by_name(block, attn_name)
    to_out = get_module_by_name(block, f"{attn_name}.to_out.0")
    to_q = get_module_by_name(block, f"{attn_name}.to_q")
    to_k = get_module_by_name(block, f"{attn_name}.to_k")
    to_v = get_module_by_name(block, f"{attn_name}.to_v")

    idx = pruned_idx.tolist()
    tp.prune_linear_in_channels(to_out, idx)
    tp.prune_linear_out_channels(to_q, idx)
    tp.prune_linear_out_channels(to_k, idx)
    tp.prune_linear_out_channels(to_v, idx)

    old_heads = int(max(1, getattr(attn_module, "heads", 1)))
    pruned_heads = len(idx) // max(headsize, 1)
    new_heads = max(1, old_heads - pruned_heads)

    # diffusers 的 Attention 会缓存若干与 head 数相关的字段，这里一并同步。
    if hasattr(attn_module, "heads"):
        attn_module.heads = int(new_heads)
    if hasattr(attn_module, "sliceable_head_dim"):
        attn_module.sliceable_head_dim = int(headsize)
    if hasattr(attn_module, "inner_dim"):
        attn_module.inner_dim = int(getattr(to_out, "in_features", 0))
    if hasattr(attn_module, "inner_kv_dim"):
        attn_module.inner_kv_dim = int(getattr(to_k, "out_features", 0))

def _apply_sd3_ffn_pruning(block, module_name, pruned_idx):
    target_layer = get_module_by_name(block, module_name)
    if module_name == "ff.net.2":
        target_layer_in = get_module_by_name(block, "ff.net.0.proj")
    elif module_name == "ff_context.net.2":
        target_layer_in = get_module_by_name(block, "ff_context.net.0.proj")
    else:
        raise ValueError(f"Unsupported SD3 FFN target: {module_name}")

    idx = pruned_idx.tolist()
    tp.prune_linear_in_channels(target_layer, idx)
    tp.prune_linear_out_channels(target_layer_in, idx)


def _apply_sd3_attention_pruning(block, pruned_idx, headsize):
    attn_module = get_module_by_name(block, "attn")
    to_out = get_module_by_name(block, "attn.to_out.0")
    to_add_out = get_module_by_name(block, "attn.to_add_out")
    to_q = get_module_by_name(block, "attn.to_q")
    to_k = get_module_by_name(block, "attn.to_k")
    to_v = get_module_by_name(block, "attn.to_v")
    add_k = get_module_by_name(block, "attn.add_k_proj")
    add_q = get_module_by_name(block, "attn.add_q_proj")
    add_v = get_module_by_name(block, "attn.add_v_proj")

    idx = pruned_idx.tolist()
    tp.prune_linear_in_channels(to_out, idx)
    tp.prune_linear_in_channels(to_add_out, idx)
    tp.prune_linear_out_channels(to_q, idx)
    tp.prune_linear_out_channels(to_k, idx)
    tp.prune_linear_out_channels(to_v, idx)
    tp.prune_linear_out_channels(add_k, idx)
    tp.prune_linear_out_channels(add_q, idx)
    tp.prune_linear_out_channels(add_v, idx)

    old_heads = int(max(1, getattr(attn_module, "heads", 1)))
    pruned_heads = len(idx) // max(headsize, 1)
    new_heads = max(1, old_heads - pruned_heads)
    if hasattr(attn_module, "heads"):
        attn_module.heads = int(new_heads)
    if hasattr(attn_module, "sliceable_head_dim"):
        attn_module.sliceable_head_dim = int(headsize)
    if hasattr(attn_module, "inner_dim"):
        attn_module.inner_dim = int(getattr(to_out, "in_features", 0))
    if hasattr(attn_module, "inner_kv_dim"):
        attn_module.inner_kv_dim = int(getattr(to_k, "out_features", 0))

def apply_concept(args,pipe,prompts):
    # 这个prompt 是task prompt 大概50 到100 条
    from concept import compute_concept_attribution
    
    save_path = args.output_dir
    print(args.concept_disable_attention,"concept_disable_attension")
    with torch.enable_grad():
        concept_result = compute_concept_attribution(
            pipe,
            prompt = prompts,
            mode=args.concept_mode,
            include_attention=not args.concept_disable_attention,
            include_ff=not args.concept_disable_ff,
            min_block=args.minlayer,
            max_block=args.maxlayer,
            device=args.device,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            batch_size=args.batch_size-3,
            n_est=args.concept_n_est,
            seed=args.seed,
            fused_alpha=args.concept_fused_alpha,
            fused_beta=args.concept_fused_beta,
            save_path=save_path,
        )
    return concept_result  # 返回一个路径






def prune_diff_pruning(args, pipe, target_modules, dev, model_family):
    from diff_pruning import prune_diff_pruning as _prune_diff_pruning_impl

    return _prune_diff_pruning_impl(
        args,
        pipe,
        target_modules,
        dev,
        model_family=model_family,
        get_module_by_name=get_module_by_name,
        find_layers=find_layers,
        iter_sdxl_transformer_blocks=iter_sdxl_transformer_blocks,
        infer_attention_headsize=_infer_attention_headsize,
        apply_sd3_attention_pruning=_apply_sd3_attention_pruning,
        apply_sd3_ffn_pruning=_apply_sd3_ffn_pruning,
        apply_sdxl_attention_pruning=_apply_sdxl_attention_pruning,
        apply_sdxl_ffn_pruning=_apply_sdxl_ffn_pruning,
        truncate_prompts=truncate_prompts_for_clip
    
    )



@torch.no_grad()
def prune_wanda(args, pipe, target_modules, dev, prune_n=0, prune_m=0, timestep_weight=None):
    # 整体流程和 OBS-Diff 保持一致：
    # 1. 分组注册 hook；2. 跑校准 prompts 收集激活；3. 对当前组执行 Wanda 剪枝。
    print('Starting Wanda pruning ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples
    )
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []

    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)
    print(f"\n intelligently divided {len(target_pruned_modules)} modules into {len(modules_groups)} groups:")
    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")

    if timestep_weight is None:
        timestep_weight = np.ones(args.num_inference_steps, dtype=np.float32)

    # 生成器设备跟随当前运行设备，避免 CPU/CUDA 混用时报错。
    generator_device = _get_generator_device(dev)
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing Wanda group {g_idx + 1}/{len(modules_groups)}...")
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            pruner_dict[(block_idx, module_name)] = WandaDiffPruner(module)
            # Wanda 只需要激活能量统计，因此使用不带重复缩放的专用 hook。
            hook_fn = create_wanda_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))

        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
            # prompts = truncate_prompts_for_clip(pipe, prompts)
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator(generator_device).manual_seed(args.seed),
            )

        for hook in hooks:
            hook.remove()

        print(f"Pruning Wanda group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            pruner_dict[(block_idx, module_name)].fasterprune(
                sparsity=sparsity,
                prunen=prune_n,
                prunem=prune_m,
            )
            pruner_dict[(block_idx, module_name)].free()

        torch.cuda.empty_cache()
        print(f"Wanda group {g_idx + 1} pruning completed.")


@torch.no_grad()
def prune_wanda_structured(args, pipe, target_modules, dev, timestep_weight=None):
    print("Starting Wanda structured pruning ...")
    generator_device = _get_generator_device(dev)
    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []

    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)
    print(f"\n intelligently divided {len(target_pruned_modules)} modules into {len(modules_groups)} groups:")
    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")

    if timestep_weight is None:
        timestep_weight = np.ones(args.num_inference_steps, dtype=np.float32)

    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing Wanda structured group {g_idx + 1}/{len(modules_groups)}...")
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name in {"ff.net.2", "ff_context.net.2"}:
                pruner_dict[(block_idx, module_name)] = WandaStructuredPruner(module)
                hook_fn = create_wanda_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
            elif module_name == "attn.to_out.0":
                module_2 = get_module_by_name(block, "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = WandaStructuredJointAttnPruner(module, module_2, block_idx, args)
                hook_fn = create_wanda_hook_fn_joint_attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_wanda_hook_fn_joint_attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
            else:
                raise ValueError(f"Unsupported SD3 structured Wanda target: {module_name}")

        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
            # prompts = truncate_prompts_for_clip(pipe, prompts)
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator(generator_device).manual_seed(args.seed),
            )

        for hook in hooks:
            hook.remove()

        print(f"Pruning Wanda structured group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            block = blocks[block_idx]
            if module_name == "attn.to_out.0":
                attn_module = get_module_by_name(block, "attn")
                to_out = get_module_by_name(block, "attn.to_out.0")
                headsize = _infer_attention_headsize(attn_module, to_out)
                idx = pruner_dict[(block_idx, module_name)].struct_prune(sparsity=sparsity, headsize=headsize)
                _apply_sd3_attention_pruning(block, idx, headsize)
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(sparsity=sparsity)
                _apply_sd3_ffn_pruning(block, module_name, idx)
            pruner_dict[(block_idx, module_name)].free()

        torch.cuda.empty_cache()
        print(f"Wanda structured group {g_idx + 1} pruning completed.")


@torch.no_grad()
def prune_wanda_structured_sdxl(args, pipe, target_modules, dev, timestep_weight=None):
    print("Starting SDXL Wanda structured pruning ...")
    generator_device = _get_generator_device(dev)
    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)
    block_records = iter_sdxl_transformer_blocks(pipe.unet)
    block_map = {idx: block for idx, _, block in block_records}
    target_pruned_modules = []

    for i in range(args.minlayer, args.maxlayer):
        block = block_map[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)
    print(f"\n intelligently divided {len(target_pruned_modules)} modules into {len(modules_groups)} groups:")
    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")

    if timestep_weight is None:
        timestep_weight = np.ones(args.num_inference_steps, dtype=np.float32)

    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing SDXL Wanda group {g_idx + 1}/{len(modules_groups)}...")
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = block_map[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            pruner_dict[(block_idx, module_name)] = WandaStructuredPruner(module)
            hook_fn = create_wanda_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))

        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
            # prompts = truncate_prompts_for_clip(pipe, prompts)
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator(generator_device).manual_seed(args.seed),
            )

        for hook in hooks:
            hook.remove()

        print(f"Pruning SDXL Wanda group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            block = block_map[block_idx]

            if module_name in {"attn1.to_out.0", "attn2.to_out.0"}:
                attn_name = module_name.split(".")[0]
                attn_module = get_module_by_name(block, attn_name)
                to_out = get_module_by_name(block, module_name)
                headsize = _infer_attention_headsize(attn_module, to_out)
                idx = pruner_dict[(block_idx, module_name)].struct_prune(sparsity=sparsity, headsize=headsize)
                _apply_sdxl_attention_pruning(block, attn_name, idx, headsize)
            elif module_name == "ff.net.2":
                idx = pruner_dict[(block_idx, module_name)].struct_prune(sparsity=sparsity)
                _apply_sdxl_ffn_pruning(block, idx)
            else:
                raise ValueError(f"Unsupported SDXL structured Wanda target: {module_name}")

            pruner_dict[(block_idx, module_name)].free()

        torch.cuda.empty_cache()
        print(f"SDXL Wanda group {g_idx + 1} pruning completed.")






@torch.no_grad()
def prune_magnitude(args, pipe, target_modules, dev, prune_n=0, prune_m=0):
    # 绝对值剪枝基线：不看激活，只按 |W| 大小裁剪。
    del dev
    print('Starting magnitude pruning ...')
    blocks = pipe.transformer.transformer_blocks

    for block_idx in range(args.minlayer, args.maxlayer):
        block = blocks[block_idx]
        all_module_dict = find_layers(block)
        for module_name in target_modules:
            if module_name not in all_module_dict:
                continue

            module = all_module_dict[module_name]
            W = module.weight.data.clone()
            if isinstance(module, nn.Conv2d):
                W = W.flatten(1)
            if isinstance(module, transformers.Conv1D):
                W = W.t()
            W = W.float()

            metric = torch.abs(W)
            mask = torch.zeros_like(metric, dtype=torch.bool)
            if prune_n != 0:
                # N:M 下按每组最小绝对值裁剪。
                for start in range(0, metric.shape[1], prune_m):
                    end = min(start + prune_m, metric.shape[1])
                    local_metric = metric[:, start:end]
                    k = min(prune_n, local_metric.shape[1])
                    if k <= 0:
                        continue
                    idx = torch.topk(local_metric, k, dim=1, largest=False).indices
                    mask[:, start:end].scatter_(1, idx, True)
            else:
                # 非结构化下做全局最小值裁剪。
                sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
                num_pruned = int(metric.numel() * sparsity)
                if num_pruned > 0:
                    flat_mask = torch.zeros(metric.numel(), device=metric.device, dtype=torch.bool)
                    prune_idx = torch.topk(metric.reshape(-1), num_pruned, largest=False).indices
                    flat_mask.scatter_(0, prune_idx, True)
                    mask = flat_mask.view_as(metric)

            W[mask] = 0
            if isinstance(module, transformers.Conv1D):
                W = W.t()
            module.weight.data = W.reshape(module.weight.shape).to(module.weight.data.dtype)




@torch.no_grad()
def prune_OBS_Diff_Structured_sdxl(args, pipe,sparsity, target_modules, dev, timestep_weight=None,agent=None):
    print("Starting SDXL structured pruning ...")
    generator_device = _get_generator_device(dev)
    norm_dataloader = get_loaders(
        args.norm_dataset,
        num_samples=args.num_samples  
    )
    task_dataloader = get_loaders(
        args.task_dataset,
        num_samples=args.num_samples
     )
    block_records = iter_sdxl_transformer_blocks(pipe.unet)
    # 用扁平索引映射回真实 block，保持 CLI 仍然按“第几个 block”工作。
    block_map = {idx: block for idx, _, block in block_records}
    target_pruned_modules = []

    for i in range(args.minlayer, args.maxlayer):
        block = block_map[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)
    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")
    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")

    if timestep_weight is None:
        timestep_weight = np.ones(args.num_inference_steps, dtype=np.float32)
    

    concept = torch.load(args.concept_path,map_location=dev) # 这个方式只适合加载字典
    # print("type =", type(concept))

    # if isinstance(concept, dict):
    #     print("keys =", concept.keys())
    # print("导入concept")

    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing SDXL group {g_idx + 1}/{len(modules_groups)}...")
        # concept_path =  apply_concept(pipe=pipe,prompts=task_dataloader,args=args)
        # concept = torch.load(concept_path)
        # print("finish concept")
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = block_map[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            concept_layer = concept["fused_score"][(block_idx,module_name)]
            # SDXL 这里每个目标层独立建 Hessian；不像 SD3 joint attention 那样要跨分支融合。
            pruner_dict[(block_idx, module_name)] = Diff_Structured_task_aware(module, block_idx,concept_layer, args)
            hook_fn = pruner_dict[(block_idx, module_name)].task_hook(timestep_weight,step_info=step_info)
            hooks.append(module.register_forward_hook(hook_fn))   # 挂钩子

        print(f"Running diffusion for SDXL group {g_idx + 1} to collect activations...")
        batch_size = args.batch_size
        num_batches = (len(norm_dataloader) + batch_size - 1) // batch_size
        # 默认先执行normal采样
        for i in range(num_batches):
            prompts = norm_dataloader[i * batch_size:(i + 1) * batch_size]
            # prompts = truncate_prompts_for_clip(pipe, prompts)

            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator(generator_device).manual_seed(args.seed),
            )
        # 再进行特殊任务采样
        for block_idx, module_name in group_modules:
            pruner_dict[(block_idx, module_name)].set_name(name='task')
        
        num_batches_task = (len(task_dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches_task):
            prompts = task_dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"Prompts task{i}: {prompts}")
            
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )

        for hook in hooks:
            hook.remove()

        print(f"Pruning SDXL group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            # sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            block = block_map[block_idx]

            if module_name in {"attn1.to_out.0", "attn2.to_out.0"}:
                attn_name = module_name.split(".")[0]
                attn_module = get_module_by_name(block, attn_name)
                to_out = get_module_by_name(block, module_name)
                # 结构化 attention 剪枝按“整头”裁剪，因此先反推出当前层的 headsize。
                headsize = _infer_attention_headsize(attn_module, to_out)
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp,
                    headsize=headsize,
                )
                _apply_sdxl_attention_pruning(block, attn_name, idx, headsize)
            elif module_name == "ff.net.2":
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp,
                )
                _apply_sdxl_ffn_pruning(block, idx)
            else:
                raise ValueError(f"Unsupported SDXL structured target: {module_name}")

            pruner_dict[(block_idx, module_name)].free()

        torch.cuda.empty_cache()
        print(f"SDXL group {g_idx + 1} pruning completed.")
    return pipe




@torch.no_grad()
def prune_OBS_Diff(args, pipe, target_modules,  dev, prune_n=0, prune_m=0, timestep_weight=None):
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples
    )  # 取出校准数据
    blocks = pipe.transformer.transformer_blocks # 取出模型block
    target_pruned_modules = []


    for i in range(args.minlayer, args.maxlayer):  # 把模型与名字构成元组拿出来
        block = blocks[i]
        all_module_dict = find_layers(block)
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            pruner_dict[(block_idx, module_name)] = OBS_Diff(module, args)
            hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))  # 注册前向传播梯子
     
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            pruner_dict[(block_idx, module_name)].fasterprune(
                sparsity=sparsity,
                percdamp=args.percdamp,
                prunen=prune_n,
                prunem=prune_m
            )
            pruner_dict[(block_idx, module_name)].free()
        
        # Clear CUDA cache
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")


@torch.no_grad()
def prune_OBS_Diff_Structured(args, pipe, target_modules, dev, timestep_weight=None):
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples  
    )
    # print(dataloader)
    # assert False
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []


    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        print(f"all_module_dict: {all_module_dict}")
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")


    # Process each group
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name == "ff.net.2" or module_name == "ff_context.net.2":
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured(module, block_idx, args)

                hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
            else:
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured_Joint_Attn(module, module_2, block_idx, args)
                hook_fn = create_hook_fn_Joint_Attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
        
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            # sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
             # Structured RL budgets (optional) provide per-layer sparsity per module type.
            if hasattr(args, "sparsity_ratio_attn") and hasattr(args, "sparsity_ratio_ffn_img") and hasattr(args, "sparsity_ratio_ffn_ctx"):
                rel_idx = block_idx - args.minlayer
                if rel_idx < 0:
                    raise ValueError(f"Invalid rel_idx={rel_idx} (block_idx={block_idx}, minlayer={args.minlayer})")
                if rel_idx >= len(args.sparsity_ratio_attn):
                    raise ValueError(
                        "Structured RL sparsity list too short: "
                        f"rel_idx={rel_idx}, len={len(args.sparsity_ratio_attn)} "
                        f"(block_idx={block_idx}, minlayer={args.minlayer}, maxlayer={args.maxlayer})"
                    )
                if module_name == "attn.to_out.0":
                    sparsity = args.sparsity_ratio_attn[rel_idx]
                elif module_name == "ff.net.2":
                    sparsity = args.sparsity_ratio_ffn_img[rel_idx]
                elif module_name == "ff_context.net.2":
                    sparsity = args.sparsity_ratio_ffn_ctx[rel_idx]
                else:
                    sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            else:
                sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            
            ##
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp
                )
            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")

@torch.no_grad()
def rl_prune_OBS_Diff_Structured(args, pipe,sparsity, target_modules, dev, timestep_weight=None,agent=None):
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples  
    )
    
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []
    target_param_nums = {}  # (block_idx, name) -> param_num

    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)

        for name in target_modules:
            if name in all_module_dict:
                m = all_module_dict[name]

                # 该模块自身参数量（weight + bias 等）
                param_num = sum(p.numel() for p in m.parameters(recurse=False))

                target_pruned_modules.append((i, name))
                target_param_nums[(i, name)] = param_num

                # print(f"block {i} {name}: params={param_num}")


    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")
   
    # Process each group
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name == "ff.net.2" or module_name == "ff_context.net.2":
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured(module, block_idx, args)

                hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
            else:
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured_Joint_Attn(module, module_2, block_idx, args)
                hook_fn = create_hook_fn_Joint_Attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
        
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
        
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp
                )
            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")
    return pipe




@torch.no_grad()
def task_aware_prune(args, pipe,sparsity, target_modules, dev, timestep_weight=None,agent=None):
    
    # 主要裁剪函数，有所有的创新,针对sd3
    print('starting......')
  
    norm_dataloader = get_loaders(
        args.norm_dataset,
        num_samples=args.num_samples  
    )
    task_dataloader = get_loaders(
        args.task_dataset,
        num_samples=args.num_samples
     )
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []


    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        # print(f"all_module_dict: {all_module_dict}")
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))
    # print(target_pruned_modules)
    # assert False
    # print(args.concept_path,"-------这个是concept的path")
    # 导入concept.pt
    #concept = torch.load(args.concept_path,map_location=dev)


    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")


    # Process each group
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        # 开始进行concept计算
        # concept_path =  apply_concept(pipe=pipe,prompts=task_dataloader,args=args)
        # concept = torch.load(concept_path)
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            
            #concept_layer = concept["fused_score"][(block_idx,module_name)]
            # 在挂钩子的时候，传入concept.pt中同一层的concepts
            if module_name == "ff.net.2" or module_name == "ff_context.net.2":
                pruner_dict[(block_idx, module_name)] = Diff_Structured_task_aware(module, block_idx, args)

                hook_fn = pruner_dict[(block_idx, module_name)].task_hook(timestep_weight,step_info=step_info)
                hooks.append(module.register_forward_hook(hook_fn))
            else:
                # concept_layer2=concept["fused_score"][(block_idx,"attn.to_add_out")]
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = Diff_Structured_Join_Attn_task_aware(module, module_2, block_idx, args)
                hook_fn = pruner_dict[(block_idx, module_name)].task_hook(module_name, timestep_weight,step_info=step_info)
                hook_fn2 = pruner_dict[(block_idx, module_name)].task_hook( "attn.to_add_out", timestep_weight,step_info=step_info)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
        
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        # 使用norm-dataloader进行前向传播计算，返回一个激活值
        batch_size = args.batch_size
        num_batches = (len(norm_dataloader) + batch_size - 1) // batch_size
        #默认先执行normal
        for i in range(num_batches):
            prompts = norm_dataloader[i * batch_size:(i + 1) * batch_size]
         
            # print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # 使用task任务进行前向传播计算，返回特定任务的激活值
        for block_idx, module_name in group_modules:
            pruner_dict[(block_idx, module_name)].set_name(name='task')
        
        num_batches_task = (len(task_dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches_task):
            prompts = task_dataloader[i * batch_size:(i + 1) * batch_size]
         
            # print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # 下面执行裁剪
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            # print(f"Pruning Block {block_idx}: {module_name}")
            # 参数传入sparity 这个是rl计算出来的sparity 分布字典
            ##
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity[(block_idx, module_name)],
                    percdamp=args.percdamp
                )
            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                # print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                # print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        
        
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")
    return pipe
   

@torch.no_grad()
def prune_OBS_Diff_Structured_main(args, pipe, target_modules, dev, timestep_weight=None):
    # 这个只有main（结构优化），用于做对比实验。
    print('Starting ...')
    dataloader = get_loaders(
        args.dataset,
        num_samples=args.num_samples  
    )
    # print(dataloader)
    # assert False
    blocks = pipe.transformer.transformer_blocks
    target_pruned_modules = []


    for i in range(args.minlayer, args.maxlayer):
        block = blocks[i]
        all_module_dict = find_layers(block)
        print(f"all_module_dict: {all_module_dict}")
        for name in target_modules:
            if name in all_module_dict:
                target_pruned_modules.append((i, name))

    # Divide target_pruned_modules into num_pruned_groups groups
    modules_groups = group_modules_with_parallelism(target_pruned_modules, args.num_pruned_groups)

    num_modules = len(target_pruned_modules)
    print(f"\n intelligently divided {num_modules} modules into {len(modules_groups)} groups:")

    for g_idx, group in enumerate(modules_groups):
        print(f"Group {g_idx + 1}: {[(block_idx, name) for block_idx, name in group]}")


    # Process each group
    for g_idx, group_modules in enumerate(modules_groups):
        print(f"\nProcessing group {g_idx + 1}/{len(modules_groups)}...")
        
        # Initialize pruner and hooks for this group
        pruner_dict = {}
        hooks = []
        for block_idx, module_name in group_modules:
            block = blocks[block_idx]
            all_module_dict = find_layers(block)
            module = all_module_dict[module_name]
            if module_name == "ff.net.2" or module_name == "ff_context.net.2":
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured_main(module, block_idx, args)

                hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
            else:
                module_2 = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured_Joint_Attn_main(module, module_2, block_idx, args)
                hook_fn = create_hook_fn_Joint_Attn(block_idx, module_name, pruner_dict, timestep_weight)
                hook_fn2 = create_hook_fn_Joint_Attn(block_idx, "attn.to_add_out", pruner_dict, timestep_weight)
                hooks.append(module.register_forward_hook(hook_fn))
                hooks.append(module_2.register_forward_hook(hook_fn2))
        
        # Run prompts in dataloader to collect activations
        print(f"Running diffusion for group {g_idx + 1} to collect activations...")
        # consider batch_size
        batch_size = args.batch_size
        num_batches = (len(dataloader) + batch_size - 1) // batch_size
        for i in range(num_batches):
            prompts = dataloader[i * batch_size:(i + 1) * batch_size]
         
            print(f"  Prompts {i}: {prompts}")
            step_info["current"] = 0
            pipe(
                prompt=prompts,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
                generator=torch.Generator("cuda").manual_seed(args.seed)
            )
        
        # Remove hooks for this group
        for hook in hooks:
            hook.remove()
        
        # Execute pruning for this group
        print(f"Pruning group {g_idx + 1}...")
        for block_idx, module_name in group_modules:
            print(f"Pruning Block {block_idx}: {module_name}")
            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            if module_name == "attn.to_out.0":
                idx_1 = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp,
                    headsize=64
                )
            else:
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=sparsity,
                    percdamp=args.percdamp
                )
            pruner_dict[(block_idx, module_name)].free()
            
            target_layer = get_module_by_name(blocks[block_idx], module_name)
            
            if module_name == "ff.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)
                # 物理上删除已经置0 的内容
            if module_name == "ff_context.net.2":
                target_layer_in = get_module_by_name(blocks[block_idx], "ff_context.net.0.proj")
                id = idx.tolist()
                tp.prune_linear_in_channels(target_layer, id)
                tp.prune_linear_out_channels(target_layer_in, id)

            if module_name == 'attn.to_out.0':
                target_add_layer = get_module_by_name(blocks[block_idx], "attn.to_add_out")
                target_q_layer = get_module_by_name(blocks[block_idx], "attn.to_q")
                target_k_layer = get_module_by_name(blocks[block_idx], "attn.to_k")
                target_v_layer = get_module_by_name(blocks[block_idx], "attn.to_v")
                target_add_k_layer = get_module_by_name(blocks[block_idx], "attn.add_k_proj")
                target_add_q_layer = get_module_by_name(blocks[block_idx], "attn.add_q_proj")
                target_add_v_layer = get_module_by_name(blocks[block_idx], "attn.add_v_proj")
                idx_1 = idx_1.tolist()
                tp.prune_linear_in_channels(target_layer, idx_1)
                tp.prune_linear_in_channels(target_add_layer, idx_1)
                tp.prune_linear_out_channels(target_q_layer, idx_1)
                tp.prune_linear_out_channels(target_k_layer, idx_1)
                tp.prune_linear_out_channels(target_v_layer, idx_1)
                tp.prune_linear_out_channels(target_add_k_layer, idx_1)
                tp.prune_linear_out_channels(target_add_q_layer, idx_1)
                tp.prune_linear_out_channels(target_add_v_layer, idx_1)

                print(f"Previous heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
                pipe.transformer.transformer_blocks[block_idx].attn.heads -= len(idx_1) // 64
                print(f"Current heads: {pipe.transformer.transformer_blocks[block_idx].attn.heads}")
        torch.cuda.empty_cache()
        print(f"Group {g_idx + 1} pruning completed.")