import argparse
import copy
import os

import numpy as np
import torch
from diffusers import DiffusionPipeline, StableDiffusion3Pipeline, StableDiffusionXLPipeline

from concept import compute_concept_attribution
from prune import (
    check_size,
    check_sparsity,
    count_prunable_blocks,
    find_layers,
    get_prunable_root,
    resolve_model_family_from_pipe,
    rl_prune_OBS_Diff_Structured,
)
from rl import RLSearchConfig, RLStructuredOBSPruner
from dataloader import  get_loaders 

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
    parser.add_argument("--device", type=str, default="cuda:1", help="Device used for loading models and running attribution/pruning.")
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
    parser.add_argument(
        "--concept_prompt",
        type=str,
        default=None,
        help="Run concept attribution for the given prompt and exit. Can also be a CSV/TSV/TXT/JSONL prompt file path.",
    )
    parser.add_argument("--concept_base_prompt", type=str, default="", help="Base prompt used by the positive concept attribution objective.")
    parser.add_argument(
        "--concept_prompt_col",
        type=str,
        default="prompt",
        help="Prompt column name when `--concept_prompt` points to a CSV/TSV/JSONL file.",
    )
    parser.add_argument(
        "--concept_style_col",
        type=str,
        default=None,
        help="Optional style/category column used to filter prompts from a prompt table.",
    )
    parser.add_argument(
        "--concept_style_value",
        type=str,
        default=None,
        help="Optional style/category value used together with `--concept_style_col`.",
    )
    parser.add_argument(
        "--concept_max_prompts",
        type=int,
        default=None,
        help="Maximum number of prompts to load when `--concept_prompt` is a prompt file path.",
    )
    parser.add_argument(
        "--concept_mode",
        type=str,
        default="both",
        choices=["both", "positive", "negative", "fused"],
        help="Which concept attribution objective(s) to compute.",
    )
    parser.add_argument(
        "--concept_save_path",
        type=str,
        default=None,
        help="Path to save concept attribution results. Defaults under the save directory or current working directory.",
    )
    parser.add_argument(
        "--concept_num_latent_samples",
        type=int,
        default=1,
        help="Number of latent samples generated per concept prompt during attribution.",
    )
    parser.add_argument(
        "--concept_n_est",
        type=int,
        default=1,
        help="Number of stochastic estimates per diffusion timestep during concept attribution.",
    )
    parser.add_argument(
        "--concept_fused_alpha",
        type=float,
        default=0.5,
        help="Fusion weight for the positive branch in fused concept attribution mode.",
    )
    parser.add_argument(
        "--concept_fused_beta",
        type=float,
        default=0.5,
        help="Fusion weight for the negative branch in fused concept attribution mode.",
    )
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
    parser.add_argument(
        "--concept_per_prompt_save_dir",
        type=str,
        default=None,
        help="Optional directory used to save the per-prompt attribution result when running prompt-file aggregation.",
    )
    return parser.parse_args()


def _print_top_concept_summary(title, summary, topk=10):
    print(title)
    if not summary:
        print("  <empty>")
        return

    for idx, (key, item) in enumerate(list(summary.items())[:topk], start=1):
        pos = float(item.get("positive_mass", 0.0))
        neg = float(item.get("negative_mass", 0.0))
        abs_sum = float(item.get("abs_sum", 0.0))
        print(f"  {idx:02d}. {key} | abs={abs_sum:.4f} pos={pos:.4f} neg={neg:.4f}")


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
    if args.sparsity_type is not None and args.sparsity_type not in {"unstructured", "structured", "rl_structured"}:
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"loading model {args.model_path}")
    pipe, model_family = load_pipeline(args, dtype, device)
    maybe_enable_gradient_checkpointing(args, pipe, model_family)
    # 后续校验 / 保存 / 稀疏率统计统一对“被剪枝的主干模块”操作。
    model_root = get_prunable_root(pipe, model_family)
    model_root.eval()

    resolve_layer_range(args, model_root, model_family)
    timestep_weight = build_timestep_weight(args)

    print(f"detected model family: {model_family}")
    print(f"pruning from layer {args.minlayer} to {args.maxlayer}")
    print(f"use device {device}")
    print(f"timestep_weight: {timestep_weight}")
    prompts = get_loaders(name="task_aware",num_samples=24)
    if args.concept_prompt:
        concept_save_path = args.concept_save_path
        if concept_save_path is None:
            if args.save_model:
                concept_save_path = os.path.join(args.save_model, "concept_attribution.pt")
            else:
                concept_save_path = os.path.join(".", "concept_attribution.pt")

        concept_result = compute_concept_attribution(
            pipe,
            prompt = prompts,
            base_prompt=args.concept_base_prompt,
            prompt_col=args.concept_prompt_col,
            style_col=args.concept_style_col,
            style_value=args.concept_style_value,
            max_prompts=args.concept_max_prompts,
            per_prompt_save_dir=args.concept_per_prompt_save_dir,
            mode=args.concept_mode,
            include_attention=not args.concept_disable_attention,
            include_ff=not args.concept_disable_ff,
            min_block=args.minlayer,
            max_block=args.maxlayer,
            device=device,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            batch_size=args.concept_num_latent_samples,
            n_est=args.concept_n_est,
            seed=args.seed,
            fused_alpha=args.concept_fused_alpha,
            fused_beta=args.concept_fused_beta,
            save_path=concept_save_path,
        )

        print(f"concept attribution saved to {concept_save_path}")
        if concept_result.get("prompt_mode") == "multi":
            print(f"aggregated prompts: {concept_result.get('num_prompts', 0)}")
        if "positive_module_summary" in concept_result:
            _print_top_concept_summary("Top positive modules/heads:", concept_result["positive_module_summary"])
        if "negative_module_summary" in concept_result:
            _print_top_concept_summary("Top negative modules/heads:", concept_result["negative_module_summary"])
        if "fused_module_summary" in concept_result:
            _print_top_concept_summary("Top fused modules/heads:", concept_result["fused_module_summary"])
        if "fused_assignment_summary" in concept_result:
            assign = concept_result["fused_assignment_summary"]
            print(
                "fused assignment summary: "
                f"positive={assign['positive_params']} "
                f"negative={assign['negative_params']} "
                f"neutral={assign['neutral_params']} "
                f"total={assign['total_params']}"
            )
        if "fused_head_assignment_summary" in concept_result:
            head_assign = concept_result["fused_head_assignment_summary"]
            print(
                "fused attention-head summary: "
                f"positive={head_assign['positive_heads']} "
                f"negative={head_assign['negative_heads']} "
                f"neutral={head_assign['neutral_heads']} "
                f"total={head_assign['total_heads']}"
            )
        return



if __name__ == "__main__":
    main()
