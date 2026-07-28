import argparse
import copy
import os

import numpy as np
import torch
from diffusers import DiffusionPipeline, StableDiffusion3Pipeline, StableDiffusionXLPipeline

from prune import (
    check_size,
    check_sparsity,
    count_prunable_blocks,
    find_layers,
    get_prunable_root,
    prune_OBS_Diff,
    prune_OBS_Diff_Structured,
    prune_OBS_Diff_Structured_sdxl,
    prune_magnitude,
    prune_wanda,
    prune_wanda_structured,
    prune_wanda_structured_sdxl,
    prune_diff_pruning,
    resolve_model_family_from_pipe,
    rl_prune_OBS_Diff_Structured,
)
from rl import RLSearchConfig, RLStructuredOBSPruner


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, help="text-to-image model path")
    parser.add_argument(
        "--model_family",
        type=str,
        default="auto",
        choices=["auto", "sd3", "sdxl"],
        help="Model family. `auto` infers from the loaded diffusers pipeline.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling the calibration data.")
    parser.add_argument("--sparsity_ratio", type=float, default=0, help="Sparsity level")
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4", "structured", "rl_structured"])
    parser.add_argument(
        "--prune_method",
        type=str,
        choices=[
            "magnitude",
            "wanda",
            "OBS-Diff",
            "OBS-Diff-Structured",
            "diff-pruning",
            "dsnot",
            "magnitude_structured",
            "rl_OBS_Diff_Structured",
        ],
    )
    parser.add_argument("--save_model", type=str, default=None, help="Path to save the pruned model.")
    parser.add_argument("--dataset", type=str, default="gcc3m", help="Dataset to use for calibration.")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of samples to use for calibration.")
    parser.add_argument("--minlayer", type=int, default=None, help="Minimum layer to prune")
    parser.add_argument("--maxlayer", type=int, default=None, help="Maximum layer to prune")
    parser.add_argument("--demo_evaluate", action="store_true", help="A single image evaluation by the pruned model")
    parser.add_argument("--demo_dir", type=str, default="eval_output.png", help="Path to save the demo images.")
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
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--height", type=int, default=512, help="Height of the image")
    parser.add_argument("--width", type=int, default=512, help="Width of the image")
    parser.add_argument("--guidance_scale", type=float, default=7.0, help="Guidance scale")
    parser.add_argument("--no_compensate", action="store_true", help="Skip error compensation in OBS-Diff")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian dampening factor")
    parser.add_argument(
        "--diff_pruning_thr",
        type=float,
        default=0.05,
        help="Early-stop threshold used by Diff-Pruning gradient accumulation (ratio to running max loss).",
    )
    parser.add_argument(
        "--diff_pruning_max_steps",
        type=int,
        default=1000,
        help="Maximum timestep iterations for Diff-Pruning gradient accumulation.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing on the prunable backbone.",
    )
    return parser.parse_args()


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


def load_pipeline(args, dtype, device):
    def _set_pipeline_eval(pipe):
        # Diffusers pipeline 本身不是 nn.Module，这里把实际参与前向的核心子模块切到 eval。
        for name in ("transformer", "unet", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
            module = getattr(pipe, name, None)
            if module is not None and hasattr(module, "eval"):
                module.eval()
        return pipe

    # `auto` 分支允许直接传 HF pipeline 目录，不强制用户手动声明家族。
    if args.model_family == "sd3":
        pipe = StableDiffusion3Pipeline.from_pretrained(args.model_path, torch_dtype=dtype)
        pipe = pipe.to(device)
        return _set_pipeline_eval(pipe), "sd3"
    if args.model_family == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
        pipe = pipe.to(device)
        return _set_pipeline_eval(pipe), "sdxl"

    pipe = DiffusionPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    pipe = pipe.to(device)
    return _set_pipeline_eval(pipe), resolve_model_family_from_pipe(pipe)


def maybe_enable_gradient_checkpointing(args, pipe, model_family):
    if not getattr(args, "gradient_checkpointing", False):
        return

    if model_family == "sd3":
        module_names = ("transformer",)
    elif model_family == "sdxl":
        module_names = ("unet",)
    else:
        module_names = ("transformer", "unet")

    enabled = []
    for name in module_names:
        module = getattr(pipe, name, None)
        if module is None:
            continue
        enable_fn = getattr(module, "enable_gradient_checkpointing", None)
        if callable(enable_fn):
            enable_fn()
            enabled.append(name)

    if enabled:
        print(f"enabled gradient checkpointing for: {', '.join(enabled)}")
    else:
        print("gradient checkpointing requested, but no eligible module was found.")


def main():
    args = parse_args()

    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    prune_n, prune_m = 0, 0
    if args.sparsity_type not in {"unstructured", "structured", "rl_structured"}:
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"loading model {args.model_path}")
    pipe, model_family = load_pipeline(args, dtype, device)
    maybe_enable_gradient_checkpointing(args, pipe, model_family)
    # 后续校验 / 保存 / 稀疏率统计统一对“被剪枝的主干模块”操作。
    model_root = get_prunable_root(pipe, model_family)
    model_root.eval()

    # SDXL 当前支持结构化 OBS-Diff 和结构化 Wanda。
    if model_family == "sdxl" and args.prune_method not in {"OBS-Diff-Structured", "wanda", "diff-pruning"}:
        raise ValueError("SDXL support currently covers structured `OBS-Diff-Structured`, `wanda`, and `diff-pruning` only.")
    if model_family == "sdxl" and args.sparsity_type != "structured":
        raise ValueError("SDXL support currently covers `--sparsity_type structured` only.")
    if model_family == "sdxl" and args.prune_method == "rl_OBS_Diff_Structured":
        raise ValueError("RL structured pruning is not implemented for SDXL in this repo.")

    resolve_layer_range(args, model_root, model_family)
    target_modules = resolve_target_modules(args, model_family)
    timestep_weight = build_timestep_weight(args)

    print(f"detected model family: {model_family}")
    print(f"pruning from layer {args.minlayer} to {args.maxlayer}")
    print(f"use device {device}")
    print(f"timestep_weight: {timestep_weight}")

    if args.sparsity_ratio != 0:
        print("pruning starts")
        if args.prune_method == "wanda":
            # 这里的结构化版本是“标准 Wanda 分数 + 本仓库结构物理裁剪”。
            if args.sparsity_type == "rl_structured":
                raise ValueError("Wanda does not support the RL-structured search path.")
            if args.sparsity_type == "structured":
                if model_family == "sdxl":
                    prune_wanda_structured_sdxl(args, pipe, target_modules, device, timestep_weight=timestep_weight)
                else:
                    prune_wanda_structured(args, pipe, target_modules, device, timestep_weight=timestep_weight)
            else:
                prune_wanda(args, pipe, target_modules, device, prune_n=prune_n, prune_m=prune_m, timestep_weight=timestep_weight)
        elif args.prune_method == "magnitude":
            if args.sparsity_type in {"structured", "rl_structured"}:
                raise ValueError("Magnitude currently supports unstructured and N:M pruning only.")
            prune_magnitude(args, pipe, target_modules, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "OBS-Diff":
            prune_OBS_Diff(args, pipe, target_modules, device, prune_n=prune_n, prune_m=prune_m, timestep_weight=timestep_weight)
        elif args.prune_method == "OBS-Diff-Structured":
            if model_family == "sdxl":
                # SDXL 走 UNet transformer-block 剪枝逻辑，不复用 SD3 的 joint-attention 分支。
                prune_OBS_Diff_Structured_sdxl(args, pipe, target_modules, device, timestep_weight=timestep_weight)
            else:
                prune_OBS_Diff_Structured(args, pipe, target_modules, device, timestep_weight=timestep_weight)
        elif args.prune_method == "rl_OBS_Diff_Structured":
            if model_family != "sd3":
                raise ValueError("RL structured pruning currently supports SD3 only.")
            blocks = pipe.transformer.transformer_blocks
            target_param_nums = {}
            for i in range(args.minlayer, args.maxlayer):
                block = blocks[i]
                all_module_dict = find_layers(block)
                for name in target_modules:
                    if name in all_module_dict:
                        module = all_module_dict[name]
                        target_param_nums[(i, name)] = sum(p.numel() for p in module.parameters(recurse=False))

            cfg = RLSearchConfig()
            agent = RLStructuredOBSPruner(
                cfg=cfg,
                totals=target_param_nums,
                target_global_sparsity=args.sparsity_ratio,
            )
            for _ in range(agent.sample_num):
                cand_pipe = copy.deepcopy(pipe)
                rl_prune_OBS_Diff_Structured(
                    args,
                    cand_pipe,
                    target_modules,
                    device,
                    timestep_weight=timestep_weight,
                    agent=agent,
                )
        elif args.prune_method == "diff-pruning":
            if args.sparsity_type != "structured":
                raise ValueError("Diff-Pruning in this repo currently supports `--sparsity_type structured` only.")
            prune_diff_pruning(args, pipe, target_modules, device, model_family=model_family)
        elif args.prune_method == "dsnot":
            raise NotImplementedError("DSnoT is not implemented in this repo yet.")
        else:
            raise NotImplementedError(f"Unsupported prune_method: {args.prune_method}")

    if args.sparsity_type not in {"structured", "rl_structured"}:
        sparsity_ratio = check_sparsity(model_root, target_modules)
        print(f"sparsity sanity check {sparsity_ratio:.4f}")
    else:
        check_size(model_root, target_modules)

    if args.demo_evaluate:
        image = pipe(
            prompt="A cat holding a sign that says hello world",
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=torch.Generator(device.type).manual_seed(0),
        ).images[0]
        os.makedirs("./eval_output", exist_ok=True)
        image.save(f"./eval_output/{args.demo_dir}")
        print(f"save image to ./eval_output/{args.demo_dir}")

    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True)
        save_path = os.path.join(args.save_model, f"pruned_model_{args.sparsity_ratio}.pt")
        torch.save(model_root, save_path)
        print(f"save model to {save_path}")


if __name__ == "__main__":
    main()
