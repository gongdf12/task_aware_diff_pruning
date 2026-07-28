import csv
import json
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch

from diff_pruning import (
    _build_sd3_fallback_latents,
    _build_sdxl_fallback_latents,
    _encode_prompts_sd3,
    _encode_prompts_sdxl,
    _latents_from_prompts_sd3,
    _latents_from_prompts_sdxl,
)
from prune import (
    _infer_attention_headsize,
    find_layers,
    get_module_by_name,
    iter_sdxl_transformer_blocks,
)
def _load_concept_score_dict(path, score_key="auto"):
    # 这个函数用于导入存储的concept.pt
    if path is None:
        raise ValueError("`--concept_prune_score_path` is required for prune_method=concept-score.")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Concept score file must contain a dict, got {type(payload)!r}.")

    if payload and all(torch.is_tensor(value) for value in payload.values()):
        return payload

    if score_key == "auto":
        for candidate in ("fused_score", "positive_score", "negative_score"):
            if candidate in payload:
                return payload[candidate]
        raise KeyError("No fused_score, positive_score, or negative_score found in concept score file.")

    resolved_key = f"{score_key}_score" if not str(score_key).endswith("_score") else str(score_key)
    if resolved_key not in payload:
        raise KeyError(f"Concept score key `{resolved_key}` not found in {path}.")
    return payload[resolved_key]

def _update_summary_item(item, score_tensor):
    # 将带符号与不带符号的归因量累计到同一个汇总项里。
    score_f = score_tensor.float()
    item["positive_mass"] += float(torch.clamp(score_f, min=0).sum().item())
    item["negative_mass"] += float(torch.clamp(-score_f, min=0).sum().item())
    item["signed_sum"] += float(score_f.sum().item())
    item["abs_sum"] += float(score_f.abs().sum().item())
    item["num_params"] += int(score_tensor.numel())


def _ordered_summary(summary):
    ordered = OrderedDict()
    for key, value in sorted(
        summary.items(),
        key=lambda kv: (kv[1]["abs_sum"], kv[1]["positive_mass"] + kv[1]["negative_mass"]),
        reverse=True,
    ):
        ordered[key] = value
    return ordered


def _summarize_concept_scores_by_layer(score_dict, metadata):
    # 保留逐层汇总视图，便于调试和与按 head 的汇总结果对照。
    summary = {}
    for name, score in score_dict.items():
        meta = metadata[name]
        key = f"{meta['block_idx']:03d}:{meta['block_path']}::{meta['module_name']}"
        item = summary.setdefault(
            key,
            {
                "kind": "module",
                "block_idx": int(meta["block_idx"]),
                "block_path": meta["block_path"],
                "module_name": meta["module_name"],
                "positive_mass": 0.0,
                "negative_mass": 0.0,
                "signed_sum": 0.0,
                "abs_sum": 0.0,
                "num_params": 0,
            },
        )
        _update_summary_item(item, score)
    return _ordered_summary(summary)


def _default_sdxl_concept_target_suffixes(include_attention=True, include_ff=True):
    # SDXL 的概念归因只分析 UNet 内部 transformer block 里的注意力层与 FFN。
    suffixes = []
    if include_attention:
        suffixes.extend(
            [
                "attn1.to_q",
                "attn1.to_k",
                "attn1.to_v",
                "attn1.to_out.0",
                "attn2.to_q",
                "attn2.to_k",
                "attn2.to_v",
                "attn2.to_out.0",
            ]
        )
    if include_ff:
        suffixes.extend(
            [
                "ff.net.0.proj",
                "ff.net.2",
            ]
        )
    return suffixes


def _default_sd3_concept_target_suffixes(include_attention=True, include_ff=True):
    # SD3/3.5 采用 joint attention，并且有图像 / 文本两路 FFN 分支。
    suffixes = []
    if include_attention:
        suffixes.extend(
            [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.add_q_proj",
                "attn.add_k_proj",
                "attn.add_v_proj",
                "attn.to_out.0",
                "attn.to_add_out",
            ]
        )
    if include_ff:
        suffixes.extend(
            [
                "ff.net.0.proj",
                "ff.net.2",
                "ff_context.net.0.proj",
                "ff_context.net.2",
            ]
        )
    return suffixes


def _collect_sdxl_concept_target_params(
    pipe,
    *,
    min_block=0,
    max_block=None,
    target_suffixes=None,
):
    if not hasattr(pipe, "unet"):
        raise ValueError("SDXL concept attribution expects a pipeline with `unet`.")

    # 复用已经展平的 SDXL transformer block 遍历逻辑，
    # 这样 down/mid/up 三段在 layer-range 语义上保持一致。
    block_records = iter_sdxl_transformer_blocks(pipe.unet)
    if max_block is None:
        max_block = len(block_records)
    block_map = {idx:block for idx,_,block in block_records}
    suffixes = tuple(target_suffixes or _default_sdxl_concept_target_suffixes())
    selected_params = OrderedDict()
    metadata = OrderedDict()

    for block_idx, block_path, block in block_records:
        if block_idx < int(min_block) or block_idx >= int(max_block):
            continue

        all_module_dict = find_layers(block)
        for module_name, module in all_module_dict.items():
            if not any(module_name.endswith(suffix) for suffix in suffixes):
                continue

            for param_name, param in module.named_parameters(recurse=False):
                # 这里只统计矩阵形状的 weight，故意不把 bias 纳入归因。
                if param.ndim < 2:
                    continue
                # full_name = f"{block_path}.{module_name}.{param_name}"
                idfull = (block_idx,module_name)
                selected_params[idfull] = param
                metadata[idfull] = {
                    "family": "sdxl",
                    "block_idx": int(block_idx),
                    "block_path": block_path,
                    "module_name": module_name,
                    "param_name": param_name,
                    "shape": tuple(param.shape),
                }

    return selected_params, metadata


def _collect_sd3_concept_target_params(
    pipe,
    *,
    min_block=0,
    max_block=None,
    target_suffixes=None,
):
    if not hasattr(pipe, "transformer") or not hasattr(pipe.transformer, "transformer_blocks"):
        raise ValueError("SD3 concept attribution expects a pipeline with `transformer.transformer_blocks`.")

    # SD3/3.5 的 block 本身就是平铺的，block_idx 直接对应 transformer_blocks[idx]。
    blocks = pipe.transformer.transformer_blocks
    if max_block is None:
        max_block = len(blocks)

    suffixes = tuple(target_suffixes or _default_sd3_concept_target_suffixes())
    selected_params = OrderedDict()
    metadata = OrderedDict()

    for block_idx in range(int(min_block), int(max_block)):
        block = blocks[block_idx]
        block_path = f"transformer_blocks.{block_idx}"
        all_module_dict = find_layers(block)
        for module_name, module in all_module_dict.items():
            if not any(module_name.endswith(suffix) for suffix in suffixes):
                continue

            for param_name, param in module.named_parameters(recurse=False):
                # 与 SDXL 路径保持一致：只统计矩阵形状的 weight。
                if param.ndim < 2:
                    continue
                # full_name = f"{block_path}.{module_name}.{param_name}"
                idfull = (block_idx,module_name)
                selected_params[idfull] = param
                metadata[idfull] = {
                    "family": "sd3",
                    "block_idx": int(block_idx),
                    "block_path": block_path,
                    "module_name": module_name,
                    "param_name": param_name,
                    "shape": tuple(param.shape),
                }

    return selected_params, metadata


def _build_sdxl_attention_headsize_map(pipe, *, min_block=0, max_block=None):
    if not hasattr(pipe, "unet"):
        raise ValueError("SDXL attention headsize map expects a pipeline with `unet`.")

    headsize_map = {}
    for block_idx, _, block in iter_sdxl_transformer_blocks(pipe.unet):
        if block_idx < int(min_block):
            continue
        if max_block is not None and block_idx >= int(max_block):
            continue

        for attn_name in ("attn1", "attn2"):
            try:
                attn_module = get_module_by_name(block, attn_name)
                to_out = get_module_by_name(block, f"{attn_name}.to_out.0")
            except AttributeError:
                continue
            # 根据当前模块的真实形状反推 headsize，而不是写死常量。
            headsize_map[(int(block_idx), attn_name)] = int(_infer_attention_headsize(attn_module, to_out))

    return headsize_map


def _build_sd3_attention_headsize_map(pipe, *, min_block=0, max_block=None):
    if not hasattr(pipe, "transformer") or not hasattr(pipe.transformer, "transformer_blocks"):
        raise ValueError("SD3 attention headsize map expects a pipeline with `transformer.transformer_blocks`.")

    blocks = pipe.transformer.transformer_blocks
    if max_block is None:
        max_block = len(blocks)

    headsize_map = {}
    for block_idx in range(int(min_block), int(max_block)):
        block = blocks[block_idx]
        attn_module = get_module_by_name(block, "attn")
        to_out = get_module_by_name(block, "attn.to_out.0")
        # SD3/3.5 每个 block 只有一个 joint attention 模块。
        headsize_map[int(block_idx)] = int(_infer_attention_headsize(attn_module, to_out))

    return headsize_map


def _summarize_sdxl_concept_scores_by_head(score_dict, metadata, attention_headsize_map):
    # attention 的汇总以 head 为单位：
    # - q/k/v 按输出行切分 head
    # - to_out 按输入列切分 head
    # 同一个 head 的各部分贡献会合并到一个汇总项里。
    summary = {}
    for name, score in score_dict.items():
        meta = metadata[name]
        module_name = str(meta["module_name"])
        block_idx = int(meta["block_idx"])
        block_path = meta["block_path"]

        attn_name = None
        if module_name.startswith("attn1."):
            attn_name = "attn1"
        elif module_name.startswith("attn2."):
            attn_name = "attn2"

        if attn_name is None:
            key = f"{block_idx:03d}:{block_path}::{module_name}"
            item = summary.setdefault(
                key,
                {
                    "kind": "module",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": module_name,
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, score)
            continue

        headsize = int(attention_headsize_map.get((block_idx, attn_name), 0))
        if headsize <= 0:
            key = f"{block_idx:03d}:{block_path}::{module_name}"
            item = summary.setdefault(
                key,
                {
                    "kind": "module",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": module_name,
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, score)
            continue

        if module_name.endswith(("to_q", "to_k", "to_v")):
            dim = score.shape[0]
            if dim % headsize != 0:
                key = f"{block_idx:03d}:{block_path}::{module_name}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "module",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": module_name,
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, score)
                continue

            num_heads = dim // headsize
            for head_idx in range(num_heads):
                start = head_idx * headsize
                end = start + headsize
                head_score = score[start:end, :]
                key = f"{block_idx:03d}:{block_path}::{attn_name}.head_{head_idx:02d}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "attention_head",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": attn_name,
                        "head_idx": int(head_idx),
                        "headsize": int(headsize),
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, head_score)
            continue

        if module_name.endswith("to_out.0"):
            dim = score.shape[1]
            if dim % headsize != 0:
                key = f"{block_idx:03d}:{block_path}::{module_name}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "module",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": module_name,
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, score)
                continue

            num_heads = dim // headsize
            for head_idx in range(num_heads):
                start = head_idx * headsize
                end = start + headsize
                head_score = score[:, start:end]
                key = f"{block_idx:03d}:{block_path}::{attn_name}.head_{head_idx:02d}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "attention_head",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": attn_name,
                        "head_idx": int(head_idx),
                        "headsize": int(headsize),
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, head_score)
            continue

        key = f"{block_idx:03d}:{block_path}::{module_name}"
        item = summary.setdefault(
            key,
            {
                "kind": "module",
                "block_idx": block_idx,
                "block_path": block_path,
                "module_name": module_name,
                "positive_mass": 0.0,
                "negative_mass": 0.0,
                "signed_sum": 0.0,
                "abs_sum": 0.0,
                "num_params": 0,
            },
        )
        _update_summary_item(item, score)

    return _ordered_summary(summary)


def _summarize_sd3_concept_scores_by_head(score_dict, metadata, attention_headsize_map):
    # SD3/3.5 的 joint attention 有两条输出分支和六个投影矩阵，
    # 它们共同服务于同一组 attention heads，这里统一合并到每个 head 的汇总里。
    summary = {}
    attn_row_suffixes = {"attn.to_q", "attn.to_k", "attn.to_v", "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"}
    attn_col_suffixes = {"attn.to_out.0", "attn.to_add_out"}

    for name, score in score_dict.items():
        meta = metadata[name]
        module_name = str(meta["module_name"])
        block_idx = int(meta["block_idx"])
        block_path = meta["block_path"]
        headsize = int(attention_headsize_map.get(block_idx, 0))

        if module_name not in attn_row_suffixes and module_name not in attn_col_suffixes:
            key = f"{block_idx:03d}:{block_path}::{module_name}"
            item = summary.setdefault(
                key,
                {
                    "kind": "module",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": module_name,
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, score)
            continue

        if headsize <= 0:
            key = f"{block_idx:03d}:{block_path}::{module_name}"
            item = summary.setdefault(
                key,
                {
                    "kind": "module",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": module_name,
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, score)
            continue

        if module_name in attn_row_suffixes:
            dim = score.shape[0]
            if dim % headsize != 0:
                key = f"{block_idx:03d}:{block_path}::{module_name}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "module",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": module_name,
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, score)
                continue

            num_heads = dim // headsize
            for head_idx in range(num_heads):
                start = head_idx * headsize
                end = start + headsize
                head_score = score[start:end, :]
                key = f"{block_idx:03d}:{block_path}::attn.head_{head_idx:02d}"
                item = summary.setdefault(
                    key,
                    {
                        "kind": "attention_head",
                        "block_idx": block_idx,
                        "block_path": block_path,
                        "module_name": "attn",
                        "head_idx": int(head_idx),
                        "headsize": int(headsize),
                        "positive_mass": 0.0,
                        "negative_mass": 0.0,
                        "signed_sum": 0.0,
                        "abs_sum": 0.0,
                        "num_params": 0,
                    },
                )
                _update_summary_item(item, head_score)
            continue

        dim = score.shape[1]
        if dim % headsize != 0:
            key = f"{block_idx:03d}:{block_path}::{module_name}"
            item = summary.setdefault(
                key,
                {
                    "kind": "module",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": module_name,
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, score)
            continue

        num_heads = dim // headsize
        for head_idx in range(num_heads):
            start = head_idx * headsize
            end = start + headsize
            head_score = score[:, start:end]
            key = f"{block_idx:03d}:{block_path}::attn.head_{head_idx:02d}"
            item = summary.setdefault(
                key,
                {
                    "kind": "attention_head",
                    "block_idx": block_idx,
                    "block_path": block_path,
                    "module_name": "attn",
                    "head_idx": int(head_idx),
                    "headsize": int(headsize),
                    "positive_mass": 0.0,
                    "negative_mass": 0.0,
                    "signed_sum": 0.0,
                    "abs_sum": 0.0,
                    "num_params": 0,
                },
            )
            _update_summary_item(item, head_score)

    return _ordered_summary(summary)


def _resolve_timesteps(pipe, num_inference_steps, device):
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is not None and hasattr(scheduler, "set_timesteps") and hasattr(scheduler, "timesteps"):
        scheduler.set_timesteps(int(num_inference_steps), device=device)
        return scheduler.timesteps
    return torch.arange(int(num_inference_steps), device=device, dtype=torch.long)


def _save_result(result, save_path):
    if save_path is None:
        return
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(result, save_path)




def _summarize_score_dict_for_family(pipe, family, score_dict, metadata, *, min_block=0, max_block=None):
    layer_summary = _summarize_concept_scores_by_layer(score_dict, metadata)
    if family == "sdxl":
        head_map = _build_sdxl_attention_headsize_map(pipe, min_block=min_block, max_block=max_block)
        module_summary = _summarize_sdxl_concept_scores_by_head(score_dict, metadata, head_map)
        return layer_summary, module_summary
    if family == "sd3":
        head_map = _build_sd3_attention_headsize_map(pipe, min_block=min_block, max_block=max_block)
        module_summary = _summarize_sd3_concept_scores_by_head(score_dict, metadata, head_map)
        return layer_summary, module_summary
    raise ValueError(f"Unsupported concept-attribution family: {family}")


def _mean_abs_score(score_dict, eps=1e-12):
    total_abs = 0.0
    total_numel = 0
    for score in score_dict.values():
        score_f = score.float()
        total_abs += float(score_f.abs().sum().item())
        total_numel += int(score_f.numel())
    if total_numel <= 0:
        return float(eps)
    return max(total_abs / float(total_numel), float(eps))


def _normalize_score_dict(score_dict, scale):
    scale = float(scale)
    return {name: score.float() / scale for name, score in score_dict.items()}


def _fuse_score_dicts(positive_score, negative_score, alpha, beta):
    # 融合时把 negative 分支翻转符号，使两项都满足“越大越支持概念”的统一方向。
    pos_scale = _mean_abs_score(positive_score)
    neg_scale = _mean_abs_score(negative_score)
    
    pos_norm = _normalize_score_dict(positive_score, pos_scale)
    # del positive_score   # 立刻释放原始正分数字典占用的显存
    neg_norm = _normalize_score_dict(negative_score, neg_scale)
    # del negative_score   # 立刻释放原始负分数字典
    

    for name in pos_norm:
        pos_norm[name].mul_(alpha).sub_(beta * neg_norm[name])
    # fused = {
    #     name: float(alpha) * pos_norm[name] - float(beta) * neg_norm[name]
    #     for name in pos_norm
    # }
    return  pos_norm, neg_norm


def _classify_fused_score_dict(fused_score):
    # 把 fused score 的符号转成离散归类：
    # +1 表示对概念是正面支持，-1 表示对概念是负面抑制，0 表示近似中性。
    assignment = {}
    summary = {
        "positive_params": 0,
        "negative_params": 0,
        "neutral_params": 0,
        "total_params": 0,
    }

    for name, score in fused_score.items():
        sign = torch.sign(score.float()).to(torch.int8)
        assignment[name] = sign
        summary["positive_params"] += int((sign > 0).sum().item())
        summary["negative_params"] += int((sign < 0).sum().item())
        summary["neutral_params"] += int((sign == 0).sum().item())
        summary["total_params"] += int(sign.numel())

    return assignment, summary


def _classify_attention_heads_from_summary(summary):
    # 基于按 head 汇总后的 signed_sum 做离散归类。
    # 这里只处理 kind == "attention_head" 的条目，FF/其他模块不进入这个结果。
    head_assignment = OrderedDict()
    stats = {
        "positive_heads": 0,
        "negative_heads": 0,
        "neutral_heads": 0,
        "total_heads": 0,
    }

    for key, item in summary.items():
        if item.get("kind") != "attention_head":
            continue

        signed_sum = float(item.get("signed_sum", 0.0))
        if signed_sum > 0:
            class_id = 1
            label = "positive"
            stats["positive_heads"] += 1
        elif signed_sum < 0:
            class_id = -1
            label = "negative"
            stats["negative_heads"] += 1
        else:
            class_id = 0
            label = "neutral"
            stats["neutral_heads"] += 1

        stats["total_heads"] += 1
        head_assignment[key] = {
            "class_id": int(class_id),
            "label": label,
            "signed_sum": signed_sum,
            "abs_sum": float(item.get("abs_sum", 0.0)),
            "positive_mass": float(item.get("positive_mass", 0.0)),
            "negative_mass": float(item.get("negative_mass", 0.0)),
            "block_idx": int(item.get("block_idx", -1)),
            "block_path": item.get("block_path"),
            "module_name": item.get("module_name"),
            "head_idx": int(item.get("head_idx", -1)),
            "headsize": int(item.get("headsize", 0)),
        }

    return head_assignment, stats


@torch.enable_grad()
def compute_sdxl_concept_attribution(
    pipe,
    prompt,
    *,
    base_prompt="",
    mode="both",
    include_attention=True,
    include_ff=True,
    target_suffixes=None,
    min_block=0,
    max_block=None,
    device=None,
    height=1024,
    width=1024,
    num_inference_steps=25,
    guidance_scale=7.0,
    batch_size=1,
    n_est=1,
    seed=0,
    fused_alpha=0.5,
    fused_beta=0.5,
    concept_latents=None,
    save_path=None,
):
    """
    在 SDXL 的 UNet transformer block 上计算概念归因。

    每个参数最终返回的分数都是 `weight * average_gradient`。
    positive 模式使用 prompt-vs-base 目标，negative 模式使用去噪 MSE 目标。
    fused 模式会把两者统一方向后做归一化加权融合。
    """
    if not hasattr(pipe, "unet") or not hasattr(pipe.unet, "down_blocks"):
        raise ValueError("compute_sdxl_concept_attribution expects an SDXL pipeline.")

    if device is None:
        try:
            device = next(pipe.unet.parameters()).device
        except StopIteration:
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                device = torch.device("cuda:1")
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not isinstance(device, torch.device):
        device = torch.device(device)

    mode = str(mode).lower()
    if mode not in {"both", "positive", "negative", "fused"}:
        raise ValueError("mode must be one of: 'both', 'positive', 'negative', 'fused'.")
    compute_positive = mode in {"both", "positive", "fused"}
    compute_negative = mode in {"both", "negative", "fused"}
    # print(compute_negative,compute_positive,"==========")
    selected_params, metadata = _collect_sdxl_concept_target_params(
        pipe,
        min_block=min_block,
        max_block=max_block,
        target_suffixes=target_suffixes or _default_sdxl_concept_target_suffixes(
            include_attention=include_attention,
            include_ff=include_ff,
        ),
    )
    if not selected_params:
        raise ValueError("No SDXL attention/FF parameters matched the requested target suffixes.")
    base_path = Path (save_path)
    concept_path = base_path/f"concept.pt"
    # headsize 只用于“按 head 汇总”的展示视图；原始参数分数仍然保持逐元素形式。
    attention_headsize_map = _build_sdxl_attention_headsize_map(
        pipe,
        min_block=min_block,
        max_block=max_block,
    )

    unet = pipe.unet
    timesteps = _resolve_timesteps(pipe, num_inference_steps, device)
    
    latent_args = SimpleNamespace(
        seed=int(seed),
        height=int(height),
        width=int(width),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
    )
    prompts = prompt
    length = (len(prompts) + batch_size - 1) // batch_size
    # prompts 是一个大概100长度的特定任务prompts
    positive_grad = None
    negative_grad = None
    if compute_positive:
        positive_grad = {name: torch.zeros_like(param, dtype=torch.float32, device=device) for name, param in selected_params.items()}
    if compute_negative:
        negative_grad = {name: torch.zeros_like(param, dtype=torch.float32, device=device) for name, param in selected_params.items()}
    positive_steps = 0
    negative_steps = 0

    model_dtype = getattr(unet, "dtype", torch.float32)
    if hasattr(device, "type") and device.type == "cpu" and model_dtype == torch.float16:
        model_dtype = torch.float32


    for i in range(length):
        prompt_batch = prompts[i * batch_size:(i + 1) * batch_size]
        base_batch = [str(base_prompt)] * int(max(1, batch_size))
        prompt_embeds, pooled_prompt_embeds = _encode_prompts_sdxl(pipe, prompt_batch, device, model_dtype)
        base_embeds, base_pooled = _encode_prompts_sdxl(pipe, base_batch, device, model_dtype)
        add_time_ids = torch.tensor(
            [[int(height), int(width), 0, 0, int(height), int(width)]],
            device=device,
            dtype=pooled_prompt_embeds.dtype,
        ).repeat(len(prompt_batch), 1)

        if concept_latents is None:
            try:
                # 如果外部没有提供 latent，就从同一个概念 prompt 采样 latent 轨迹。
                clean_hidden = _latents_from_prompts_sdxl(
                    pipe,
                    prompt_batch,
                    latent_args,
                    device,
                    model_dtype,
                    seed_offset=0,
                )
            except Exception:
                clean_hidden = _build_sdxl_fallback_latents(
                    pipe,
                    latent_args,
                    device,
                    model_dtype,
                    len(prompt_batch),
                )
        else:
            clean_hidden = concept_latents.to(device=device, dtype=model_dtype)
            if clean_hidden.shape[0] != len(prompt_batch):
                if clean_hidden.shape[0] == 1:
                    clean_hidden = clean_hidden.repeat(len(prompt_batch), 1, 1, 1)
                else:
                    raise ValueError("concept_latents batch size must match num_latent_samples.")

        original_training = bool(unet.training)
        original_requires_grad = {name: param.requires_grad for name, param in unet.named_parameters()}
        selected_param_ids = {id(param) for param in selected_params.values()}
        # 关闭无关参数的梯度，减少显存占用，同时保证归因范围明确可控。
        for param in unet.parameters():
            param.requires_grad_(id(param) in selected_param_ids)
        unet.train()
        unet.zero_grad(set_to_none=True)

        scheduler = getattr(pipe, "scheduler", None)

        try:
            for t in timesteps:
                for est_idx in range(int(max(1, n_est))):
                    noise = torch.randn_like(clean_hidden)
                    t_batch = t.expand(clean_hidden.shape[0]).to(device=device)
                    if scheduler is not None and hasattr(scheduler, "add_noise"):
                        noisy_hidden = scheduler.add_noise(clean_hidden, noise, t_batch)
                    else:
                        alpha = float(est_idx + 1) / float(max(1, n_est))
                        noisy_hidden = clean_hidden + alpha * noise

                    if compute_positive:
                        # print("进入正向归因")
                        unet.zero_grad(set_to_none=True)
                        # 正向归因：
                        # 这个参数会在多大程度上让“概念条件”预测偏离“base 条件”预测。
                        pred_prompt = unet(
                            sample=noisy_hidden,
                            timestep=t_batch,
                            encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids},
                            return_dict=True,
                        )
                        pred_base = unet(
                            sample=noisy_hidden,
                            timestep=t_batch,
                            encoder_hidden_states=base_embeds,
                            added_cond_kwargs={"text_embeds": base_pooled, "time_ids": add_time_ids},
                            return_dict=True,
                        )
                        pred_prompt = pred_prompt.sample if hasattr(pred_prompt, "sample") else pred_prompt[0]
                        pred_base = pred_base.sample if hasattr(pred_base, "sample") else pred_base[0]
                        loss_pos = torch.mean((pred_prompt.float() - pred_base.detach().float()) ** 2)
                        loss_pos.backward()
                        for name, param in selected_params.items():
                            if param.grad is not None:
                                positive_grad[name].add_(param.grad.detach().float())
                        positive_steps += 1

                    if compute_negative:
                        # print("进入负向归因")
                        unet.zero_grad(set_to_none=True)
                        # 负向归因代理目标：
                        # 统计参数对目标概念去噪 MSE 的影响。
                        pred_noise = unet(
                            sample=noisy_hidden,
                            timestep=t_batch,
                            encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids},
                            return_dict=True,
                        )
                        pred_noise = pred_noise.sample if hasattr(pred_noise, "sample") else pred_noise[0]
                        loss_neg = torch.mean((pred_noise.float() - noise.float()) ** 2)
                        loss_neg.backward()
                        for name, param in selected_params.items():
                            if param.grad is not None:
                                negative_grad[name].add_(param.grad.detach().float())
                        negative_steps += 1
        finally:
            unet.zero_grad(set_to_none=True)
            for name, param in unet.named_parameters():
                param.requires_grad_(original_requires_grad[name])
            if not original_training:
                unet.eval()

    result = {
        "family": "sdxl",
        "prompt": str(prompt),
        "base_prompt": str(base_prompt),
        "mode": mode,
        "target_suffixes": list(target_suffixes or _default_sdxl_concept_target_suffixes(include_attention, include_ff)),
        "metadata": metadata,
    }

    with torch.no_grad():
        if positive_grad is not None:
            if positive_steps > 0:
                for name in positive_grad:
                    positive_grad[name].div_(float(positive_steps))
            # CAD 风格的一阶归因分数。
            positive_score = {
                name: selected_params[name].detach().float() * positive_grad[name]
                for name in selected_params
            }
            # result["positive_grad"] = positive_grad
            del positive_grad
            result["positive_score"] = positive_score
           

        if negative_grad is not None:
            if negative_steps > 0:
                for name in negative_grad:
                    negative_grad[name].div_(float(negative_steps))
            negative_score = {
                name: selected_params[name].detach().float() * negative_grad[name]
                for name in selected_params
            }
            del negative_grad
            # result["negative_grad"] = negative_grad
            result["negative_score"] = negative_score
           

        # if positive_grad is not None and negative_grad is not None:
        fused_score, neg_score = _fuse_score_dicts(
                result["positive_score"],
                result["negative_score"],
                fused_alpha,
                fused_beta,
            )
        result["fused_score"] = fused_score # 这边只保留fused_score,其他的放到裁剪处计分
        result.pop('negative_score',None)
        result.pop('positive_score',None)

    _save_result(result, concept_path)
    return concept_path       # 保存路径


@torch.enable_grad()
def compute_sd3_concept_attribution(
    pipe,
    prompts,
    *,
    base_prompt="",
    mode="both",
    include_attention=True,
    include_ff=True,
    target_suffixes=None,
    min_block=0,
    max_block=None,
    device=None,
    height=1024,
    width=1024,
    num_inference_steps=25,
    guidance_scale=7.0,
    batch_size=1,
    n_est=1,
    seed=0,
    fused_alpha=0.5,
    fused_beta=0.5,
    concept_latents=None,
    save_path=None,
):
    """
    在 SD3/3.5 的 transformer block 上计算概念归因。
    """
    mode = str(mode).lower()
    if mode not in {"both", "positive", "negative", "fused"}:
        raise ValueError("mode must be one of: 'both', 'positive', 'negative', 'fused'.")
    
    compute_positive = mode in {"both", "positive", "fused"}
    compute_negative = mode in {"both", "negative", "fused"}
    
    selected_params, metadata = _collect_sd3_concept_target_params(
        pipe,
        min_block=min_block,
        max_block=max_block,
        target_suffixes=target_suffixes or _default_sd3_concept_target_suffixes(
            include_attention=include_attention,
            include_ff=include_ff,
        ),
    )
    transformer = pipe.transformer
    timesteps = _resolve_timesteps(pipe, num_inference_steps, device)
    base_path = Path (save_path)
    concept_path = base_path/f"concept.pt"
    latent_args = SimpleNamespace(
        seed=int(seed),
        height=int(height),
        width=int(width),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
    )
    length = (len(prompts) + batch_size - 1) // batch_size
    # prompts 是一个大概100长度的特定任务prompts
    positive_grad = None
    negative_grad = None
    if compute_positive:
        positive_grad = {name: torch.zeros_like(param, dtype=torch.float32, device=device) for name, param in selected_params.items()}
    if compute_negative:
        negative_grad = {name: torch.zeros_like(param, dtype=torch.float32, device=device) for name, param in selected_params.items()}
    positive_steps = 0
    negative_steps = 0
    for i in range(length):
        prompt_batch = prompts[i * batch_size:(i + 1) * batch_size]
        base_batch = [str(base_prompt)] * int(max(1, batch_size))
        # base_batch = base_prompts[i * batch_size:(i + 1) * batch_size]
        model_dtype = getattr(transformer, "dtype", torch.float32)
        if hasattr(device, "type") and device.type == "cpu" and model_dtype == torch.float16:
            model_dtype = torch.float32

        prompt_embeds, pooled_prompt_embeds = _encode_prompts_sd3(pipe, prompt_batch, device, model_dtype)
        base_embeds, base_pooled = _encode_prompts_sd3(pipe, base_batch, device, model_dtype)
        # 产生经过编辑的prompt
        if concept_latents is None:
            try:
                # SD3/3.5 在 output_type="latent" 时会直接从 pipeline 返回 latent。
                clean_hidden = _latents_from_prompts_sd3(
                    pipe,
                    prompt_batch,
                    latent_args,
                    device,
                    model_dtype,
                    seed_offset=0,
                )   # 这个会输出生成的latent
            except Exception:
                clean_hidden = _build_sd3_fallback_latents(
                    pipe,
                    latent_args,
                    device,
                    model_dtype,
                    len(prompt_batch),
                )
        else:
            clean_hidden = concept_latents.to(device=device, dtype=model_dtype)
            if clean_hidden.shape[0] != len(prompt_batch):
                if clean_hidden.shape[0] == 1:
                    clean_hidden = clean_hidden.repeat(len(prompt_batch), 1, 1, 1)
                else:
                    raise ValueError("concept_latents batch size must match num_latent_samples.")

        original_training = bool(transformer.training)
        original_requires_grad = {name: param.requires_grad for name, param in transformer.named_parameters()}
        selected_param_ids = {id(param) for param in selected_params.values()}
        # 只给选中的目标参数开启 autograd，避免把无关参数卷进归因计算。
        for param in transformer.parameters():
            param.requires_grad_(id(param) in selected_param_ids)
        transformer.train()
        transformer.zero_grad(set_to_none=True)

        scheduler = getattr(pipe, "scheduler", None)
        try:
            for t in timesteps:
                for est_idx in range(int(max(1, n_est))):
                    noise = torch.randn_like(clean_hidden)
                    t_batch = t.expand(clean_hidden.shape[0]).to(device=device)
                    
                    if scheduler is not None and hasattr(scheduler, "add_noise"):
                        noisy_hidden = scheduler.add_noise(clean_hidden, noise, t_batch)
                    else:
                        alpha = float(est_idx + 1) / float(max(1, n_est))
                        noisy_hidden = clean_hidden + alpha * noise
                    # 加噪部分
                    if compute_positive:
                        transformer.zero_grad(set_to_none=True)
                        # 正向归因和 SDXL 一样，使用 prompt-vs-base 的差异目标。
                        pred_prompt = transformer(
                            hidden_states=noisy_hidden,
                            encoder_hidden_states=prompt_embeds,
                            pooled_projections=pooled_prompt_embeds,
                            timestep=t_batch,
                            return_dict=True,
                        )
                        pred_base = transformer(
                            hidden_states=noisy_hidden,
                            encoder_hidden_states=base_embeds,
                            pooled_projections=base_pooled,
                            timestep=t_batch,
                            return_dict=True,
                        )
                        pred_prompt = pred_prompt.sample if hasattr(pred_prompt, "sample") else pred_prompt[0]
                        pred_base = pred_base.sample if hasattr(pred_base, "sample") else pred_base[0]
                        loss_pos = torch.mean((pred_prompt.float() - pred_base.detach().float()) ** 2)
                        loss_pos.backward()
                        for name, param in selected_params.items():
                            if param.grad is not None:
                                positive_grad[name].add_(param.grad.detach().float())
                        positive_steps += 1

                    if compute_negative:
                        transformer.zero_grad(set_to_none=True)
                        # 负向归因代理目标：目标概念条件下的去噪 MSE。
                        pred_noise = transformer(
                            hidden_states=noisy_hidden,
                            encoder_hidden_states=prompt_embeds,
                            pooled_projections=pooled_prompt_embeds,
                            timestep=t_batch,
                            return_dict=True,
                        )
                        pred_noise = pred_noise.sample if hasattr(pred_noise, "sample") else pred_noise[0]
                        loss_neg = torch.mean((pred_noise.float() - noise.float()) ** 2)
                        loss_neg.backward()
                        for name, param in selected_params.items():
                            if param.grad is not None:
                                negative_grad[name].add_(param.grad.detach().float())
                        negative_steps += 1
        finally:
            transformer.zero_grad(set_to_none=True)
            for name, param in transformer.named_parameters():
                param.requires_grad_(original_requires_grad[name])
            if not original_training:
                transformer.eval()

        result = {
            "family": "sd3",
            "prompt": str(prompts),
            "base_prompt": str(base_prompt),
            "mode": mode,
            "target_suffixes": list(target_suffixes or _default_sd3_concept_target_suffixes(include_attention, include_ff)),
            "metadata": metadata,
        }
    # 进入计分统计
    with torch.no_grad():
        if positive_grad is not None:
            if positive_steps > 0:
                for name in positive_grad:
                    positive_grad[name].div_(float(positive_steps))
            # CAD 风格的一阶归因分数。
            positive_score = {
                name: selected_params[name].detach().float() * positive_grad[name]
                for name in selected_params
            }
            # result["positive_grad"] = positive_grad
            del positive_grad
            result["positive_score"] = positive_score
           

        if negative_grad is not None:
            if negative_steps > 0:
                for name in negative_grad:
                    negative_grad[name].div_(float(negative_steps))
            negative_score = {
                name: selected_params[name].detach().float() * negative_grad[name]
                for name in selected_params
            }
            del negative_grad
            # result["negative_grad"] = negative_grad
            result["negative_score"] = negative_score
           

        # if positive_grad is not None and negative_grad is not None:
        fused_score, neg_score = _fuse_score_dicts(
                result["positive_score"],
                result["negative_score"],
                fused_alpha,
                fused_beta,
            )
        result["fused_score"] = fused_score # 这边只保留fused_score,其他的放到裁剪处计分
        result.pop('negative_score',None)
        result.pop('positive_score',None)

    _save_result(result, concept_path)
    return concept_path  # 返回保存的路径


def _compute_single_concept_attribution(pipe, prompt, **kwargs):
    if hasattr(pipe, "transformer") and hasattr(pipe.transformer, "transformer_blocks"):
        return compute_sd3_concept_attribution(pipe, prompt, **kwargs)
    if hasattr(pipe, "unet") and hasattr(pipe.unet, "down_blocks"):
        return compute_sdxl_concept_attribution(pipe, prompt, **kwargs)
    raise ValueError("Unsupported pipeline family for concept attribution.")



def compute_concept_attribution(pipe, prompt, **kwargs):
    # 如果传入的是 prompt 列表，或 CAD 项目里的 prompt 文件路径，
    # 就自动切到“多 prompt 聚合”模式。
    single_kwargs = dict(kwargs)
   
    single_kwargs.pop("prompt_col",None)
    single_kwargs.pop("style_col",None)
    single_kwargs.pop("style_value",None)
    single_kwargs.pop("max_prompts",None)
    single_kwargs.pop("per_prompt_save_dir",None)
    print(single_kwargs)
    # assert False
    # if _is_prompt_source_path(prompt) or isinstance(prompt, (list, tuple)):
    #     return _compute_single_concept_attribution(pipe, prompt=prompt, **single_kwargs)
    return _compute_single_concept_attribution(pipe, prompt=prompt, **single_kwargs)


__all__ = [
    "compute_concept_attribution",
    "compute_sd3_concept_attribution",
    "compute_sdxl_concept_attribution",
    "_load_concept_score_dict",
]
