"""
统一评估脚本：
1. 从 pipe 中统计模型的参数量、稀疏度
2. 对模型进行推理测速（latency benchmark）
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from eval import load_pipeline, resolve_dtype


# ====================== 参数统计部分（从 pipe 提取） ======================

def count_parameters_from_pipe(pipe) -> Dict[str, Any]:
    """
    从已加载的 pipe 中提取 transformer 的 state_dict，统计参数量和稀疏度。
    """
    # SD3 的 transformer 模型在 pipe.transformer 中
    transformer = pipe.unet
    state_dict = transformer.state_dict()

    total_params = 0
    nonzero_params = 0
    total_bytes = 0
    tensor_count = 0

    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        numel = tensor.numel()
        total_params += numel
        nonzero_params += torch.count_nonzero(tensor).item()
        total_bytes += numel * tensor.element_size()
        tensor_count += 1

    return {
        "tensor_count": tensor_count,
        "total_params": total_params,
        "total_params_b": total_params / 1e9,
        "nonzero_params": nonzero_params,
        "nonzero_params_b": nonzero_params / 1e9,
        "sparsity": 1 - (nonzero_params / total_params),
        "size_mb": total_bytes / (1024 * 1024),
    }


# ====================== 测速部分 ======================


def make_generators(device: torch.device, seed: int, batch_size: int) -> List[torch.Generator]:
    return [torch.Generator(device=device.type).manual_seed(seed + idx) for idx in range(batch_size)]


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_single_inference(
    pipe,
    prompt: str,
    negative_prompt: Optional[str],
    batch_size: int,
    height: int,
    width: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int,
    device: torch.device,
) -> float:
    prompts = [prompt] * batch_size
    call_kwargs: Dict[str, Any] = {
        "prompt": prompts if batch_size > 1 else prompt,
        "height": height,
        "width": width,
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
        "generator": make_generators(device, seed, batch_size)[0]
        if batch_size == 1
        else make_generators(device, seed, batch_size),
    }
    if negative_prompt is not None:
        call_kwargs["negative_prompt"] = negative_prompt if batch_size == 1 else [negative_prompt] * batch_size

    synchronize_if_needed(device)
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(**call_kwargs)
        _ = result.images
    synchronize_if_needed(device)
    end = time.perf_counter()
    return (end - start) * 1000.0


def percentile(values: List[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_latency(latencies_ms: List[float], batch_size: int) -> Dict[str, Any]:
    mean_ms = float(statistics.fmean(latencies_ms))
    return {
        "runs": len(latencies_ms),
        "latency_ms_mean": mean_ms,
        "latency_ms_std": float(statistics.pstdev(latencies_ms)) if len(latencies_ms) > 1 else 0.0,
        "latency_ms_min": float(min(latencies_ms)),
        "latency_ms_median": float(statistics.median(latencies_ms)),
        "latency_ms_p95": percentile(latencies_ms, 95),
        "latency_ms_max": float(max(latencies_ms)),
        "throughput_images_per_s": float(batch_size * 1000.0 / mean_ms),
        "latency_ms_per_image_mean": float(mean_ms / batch_size),
    }


# ====================== 主入口 ======================
def str_to_none(value: str):
    """如果输入是 'None' 或空字符串，返回 None，否则返回原字符串"""
    if value is None or value.lower() == "none" or value.strip() == "":
        return None
    return value

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a pruned SD model: count params + benchmark latency."
    )
    parser.add_argument("--model_path", type = str_to_none, required=True, help="Path to the .pt checkpoint file.")
    parser.add_argument("--pipe_path", type=str, default=None, help="Path to the pipeline (if needed).")
    parser.add_argument("--output_json", type=str, default=None, help="Path to save the evaluation summary JSON.")
    parser.add_argument("--prompt", type=str, default="A photo of a cat sitting on a chair")
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--warmup_runs", type=int, default=3)
    parser.add_argument("--benchmark_runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--skip_latency", action="store_true", help="Skip latency benchmark (params only).")
    parser.add_argument("--skip_params", action="store_true", help="Skip parameter counting (latency only).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results: Dict[str, Any] = {
        "model_path": args.model_path,
    }

    # 加载 pipe
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    
    pipe = load_pipeline(pipe_path=args.pipe_path, model_path=args.model_path, device=device, dtype=dtype)

    # ===== 1. 统计参数量（从 pipe 提取） =====
    if not args.skip_params:
        print("=" * 60)
        print("  [1/2] Counting parameters (from pipe.transformer) ...")
        print("=" * 60)
        stats = count_parameters_from_pipe(pipe)
        results["params"] = stats
        print(f"  Tensors: {stats['tensor_count']}")
        print(f"  Total params: {stats['total_params']:,}  ({stats['total_params_b']:.6f} B)")
        print(f"  Nonzero params: {stats['nonzero_params']:,}  ({stats['nonzero_params_b']:.6f} B)")
        print(f"  Sparsity: {stats['sparsity']:.2%}")
        print(f"  Size: {stats['size_mb']:.2f} MiB")

    # ===== 2. 测速 =====
    if not args.skip_latency:
        print("\n" + "=" * 60)
        print("  [2/2] Benchmarking latency ...")
        print("=" * 60)
        print(f"  Device: {device}, dtype: {dtype}")
        print(
            f"  Config: batch_size={args.batch_size}, resolution={args.width}x{args.height}, "
            f"steps={args.num_inference_steps}, warmup={args.warmup_runs}, runs={args.benchmark_runs}"
        )

        for warmup_idx in range(args.warmup_runs):
            latency_ms = run_single_inference(
                pipe=pipe,
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                batch_size=args.batch_size,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + warmup_idx,
                device=device,
            )
            print(f"  [warmup {warmup_idx + 1}/{args.warmup_runs}] {latency_ms:.2f} ms")

        latencies_ms: List[float] = []
        for run_idx in range(args.benchmark_runs):
            latency_ms = run_single_inference(
                pipe=pipe,
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                batch_size=args.batch_size,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + 1000 + run_idx * args.batch_size,
                device=device,
            )
            latencies_ms.append(latency_ms)
            print(f"  [run {run_idx + 1}/{args.benchmark_runs}] {latency_ms:.2f} ms")

        results["latency_config"] = {
            "device": str(device),
            "dtype": str(dtype),
            "prompt": args.prompt,
            "batch_size": args.batch_size,
            "height": args.height,
            "width": args.width,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "warmup_runs": args.warmup_runs,
            "benchmark_runs": args.benchmark_runs,
            "seed": args.seed,
        }
        results["latency_ms"] = latencies_ms
        results.update(summarize_latency(latencies_ms, args.batch_size))

    # ===== 输出 =====
    output = json.dumps(results, ensure_ascii=False, indent=2)
    print("\n" + "=" * 60)
    print("  Summary (JSON):")
    print(output)

    if args.output_json:
        match = re.search(r'_([\d.]+)\.pt$', args.model_path) if args.model_path else None
        suffix = match.group(1) if match else ""
        if suffix:
            output_path = Path(args.output_json)
            new_name = f"{output_path.stem}_{suffix}{output_path.suffix}"
            output_path = output_path.with_name(new_name)
        else:
            output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")
        print(f"\n  Saved to: {output_path}")


if __name__ == "__main__":
    main()