from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from modelscope import snapshot_download
import huggingface_hub
import huggingface_hub.file_download as fd
import transformers.utils.hub as tfhub
import ImageReward.models.BLIP.blip as blip_mod
import ImageReward.models.BLIP.blip_pretrain as blip_pretrain_mod
from transformers import BertTokenizer
import ImageReward as RM
import ImageReward.utils as IRU
from cleanfid import fid

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
PROMPT_COLUMNS = ("prompt", "text", "caption")
IMAGE_COLUMNS = (
    "image",
    "image_path",
    "file_name",
    "filename",
    "reference_image",
    "ref_image",
)


@dataclass
class EvalRecord:
    # 一条评测样本：包含 prompt 和可选参考图路径。
    sample_id: str
    prompt: str
    ref_image_path: Optional[Path]


@dataclass
class GeneratedSample:
    # 一条生成结果：包含 prompt、生成图路径和可选参考图路径。
    sample_id: str
    prompt: str
    generated_path: Path
    ref_image_path: Optional[Path]

def str_to_none(value: str):
    """如果输入是 'None' 或空字符串，返回 None，否则返回原字符串"""
    if value is None or value.lower() == "none" or value.strip() == "":
        return None
    return value
def parse_args() -> argparse.Namespace:
    # 定义命令行参数，统一控制模型、数据集、生成配置和各项指标计算。
    parser = argparse.ArgumentParser(
        description=(
            "Generate images from a local Diffusers model and compute FID, "
            "CLIPScore(ViT-B/16), SSIM, ImageReward(2023 v1.0), and FLOPs."
        )
    )
    parser.add_argument("--model_path", type = str_to_none , required=True , help="Local model path or Hugging Face model id.")
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help=(
            "Path to a manifest file (.jsonl/.csv/.tsv) or a directory containing "
            "metadata.jsonl. The manifest must contain a prompt column and should "
            "contain a reference image column for SSIM."
        ),
    )
    parser.add_argument(
        "--fid_ref_path",
        type=str,
        default=None,
        help=(
            "Reference image directory or manifest used for FID. "
            "If omitted, reference images from dataset_path are used."
        ),
    )
    parser.add_argument(
        "--fid_num_real_images",
        type=int,
        default=None,
        help="Maximum number of real/reference images used for FID.",
    )
    parser.add_argument("--output_dir", type=str, default="./eval_metrics_output")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of generated images used for metric evaluation.",
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:1", choices=["auto", "cpu", "cuda:1","cuda:0"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--clip_model_id", type=str, default="openai/clip-vit-base-patch16")
    parser.add_argument("--imagereward_model", type=str, default="ImageReward-v1.0")
    parser.add_argument("--flops_prompt", type=str, default=None, help="Prompt used for FLOPs profiling.")
    parser.add_argument(
        "--flops_num_images",
        type=int,
        default=100,
        help="Number of generated images used to estimate average FLOPs.",
    )
    parser.add_argument("--skip_fid", action="store_true")
    parser.add_argument("--skip_clip", action="store_true")
    parser.add_argument("--skip_ssim", action="store_true")
    parser.add_argument("--skip_imagereward", action="store_true")
    parser.add_argument("--skip_flops", action="store_true")
    parser.add_argument("--pipe_path", type=str, required=True,
                    help="原始完整 pipeline 的路径或 HF id（提供 VAE、text encoder 等）")
    parser.add_argument(
                        "--generated_images_dir",
                        type=str,
                        default=None,
                        help="Path to a directory containing pre-generated images (named as {sample_id}.png). "
                            "If provided, image generation is skipped and these images are used for evaluation."
                    )
    return parser.parse_args()


def build_generated_samples_from_dir(
    generated_dir: Path,
    records: List[EvalRecord],
) -> List[GeneratedSample]:
    """
    从预先生成的图片目录构建 GeneratedSample 列表。
    图片命名必须为 {sample_id}.png，与原始生成脚本的输出一致。
    """
    samples = []
    for record in records:
        img_path = generated_dir / f"{record.sample_id}.png"
        if not img_path.is_file():
            raise FileNotFoundError(
                f"预生成图片缺失: {img_path}。请确保所有样本均已生成。"
            )
        samples.append(GeneratedSample(
            sample_id=record.sample_id,
            prompt=record.prompt,
            generated_path=img_path,
            ref_image_path=record.ref_image_path,
        ))
    return samples

def main() -> None:
    # 主流程：
    # 1. 解析参数
    # 2. 读取评测样本
    # 3. 加载文生图 pipeline
    # 4. 生成图片
    # 5. 计算各项指标并保存结果
    args = parse_args()
    output_dir = Path(args.output_dir)
    generated_dir = output_dir / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)
    print(type(args.model_path))
    # assert False
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    records, dataset_source = load_eval_records(args.dataset_path, args.num_samples)
    print(f"Loaded {len(records)} samples from {dataset_source}")

    pipe = load_pipeline(
                        pipe_path=args.pipe_path,
                        model_path=args.model_path,
                        device=device,
                        dtype=dtype
                                     )
    print("have load pipe")

    if args.generated_images_dir is not None:
        # 直接使用已有图像，不加载模型，不生成
        print(f"Using pre-generated images from: {args.generated_images_dir}")
        generated_dir = Path(args.generated_images_dir)
        generated_samples = build_generated_samples_from_dir(generated_dir, records)
        print(f"Loaded {len(generated_samples)} generated samples.")
    else:
        generated_samples = generate_images(pipe=pipe, records=records, output_dir=generated_dir, args=args)
        generated_dir = output_dir
        print("------have generated samples")
    # 汇总实验配置和最终平均指标。
    metrics: Dict[str, Any] = {
        "model_path": args.model_path,
        "dataset_path": args.dataset_path,
        "fid_ref_path": args.fid_ref_path,
        "num_samples": len(generated_samples),
        "device": str(device),
        "dtype": str(dtype),
        "height": args.height,
        "width": args.width,
        "guidance_scale": args.guidance_scale,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
    }
    per_sample_rows: List[Dict[str, Any]] = [
        {
            "sample_id": sample.sample_id,
            "prompt": sample.prompt,
            "generated_path": str(sample.generated_path),
            "ref_image_path": str(sample.ref_image_path) if sample.ref_image_path else None,
        }
        for sample in generated_samples
    ]
    rows_by_id = {row["sample_id"]: row for row in per_sample_rows}

    if not args.skip_clip:
        # CLIPScore：逐张计算图文相似度，再在这里求平均。
        clip_scores = compute_clip_scores(
            samples=generated_samples,
            clip_model_id=args.clip_model_id,
            device=device,
            batch_size=max(1, args.batch_size),
        )
        metrics["clip_score_mean"] = float(np.mean(clip_scores))
        metrics["clip_score_count"] = len(clip_scores)
        for sample, score in zip(generated_samples, clip_scores):
            rows_by_id[sample.sample_id]["clip_score"] = score

    if not args.skip_ssim:
        # SSIM：逐张与参考图比较，再在这里求平均。
        ssim_scores = compute_ssim_scores(generated_samples)
        ssim_values = [score for _, score in ssim_scores]
        metrics["ssim_mean"] = float(np.mean(ssim_values)) if ssim_values else None
        metrics["ssim_count"] = len(ssim_values)
        for sample_id, score in ssim_scores:
            rows_by_id[sample_id]["ssim"] = score

    if not args.skip_imagereward:
        # ImageReward：逐张计算奖励分数，再在这里求平均。
        ir_scores = compute_imagereward_scores(
            samples=generated_samples,
            model_name=args.imagereward_model,
        )
       
        metrics["imagereward_mean"] = float(np.mean(ir_scores))
        metrics["imagereward_count"] = len(ir_scores)
        for sample, score in zip(generated_samples, ir_scores):
            rows_by_id[sample.sample_id]["imagereward"] = score
    print("imgaereward")
    if not args.skip_fid:
        metrics["fid"] = float(
            compute_fid(
                real_image_paths=args.fid_ref_path,
                generated_image_paths=generated_dir,
                device=device,
            )
        )
       
    print("fid")
    if not args.skip_flops:
        # FLOPs：按指定 prompt 集合逐次 profile，最后取平均。
        flops_prompts = build_flops_prompts(
            samples=generated_samples,
            fallback_prompt=args.flops_prompt,
            num_images=args.flops_num_images,
        )
        print("have prompts")
        metrics["generation_flops_avg"] = float(
            compute_average_generation_flops(
                pipe=pipe,
                prompts=flops_prompts,
                device=device,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
                negative_prompt=args.negative_prompt,
            )
        )
        metrics["generation_flops_num_images"] = len(flops_prompts)
    print("flops")
    per_sample_df = pd.DataFrame(list(rows_by_id.values()))
    per_sample_df.to_csv(output_dir / "per_sample_metrics.csv", index=False, encoding="utf-8")
    with (output_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))




def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    # 根据设备和用户设置选择推理精度。
    if dtype_arg == "auto":
        return torch.float16 
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[dtype_arg]
    if device.type == "cpu" and dtype == torch.float16:
        warnings.warn("float16 on CPU is not well supported. Falling back to float32.")
        return torch.float32
    return dtype


def load_pipeline(pipe_path: str, model_path, device: torch.device, dtype: torch.dtype):
    from diffusers import DiffusionPipeline, AutoModel
    try:
        from diffusers import AutoPipelineForText2Image
    except ImportError:
        AutoPipelineForText2Image = None

    # 1. 加载基础 pipeline
    if AutoPipelineForText2Image is not None:
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(pipe_path, torch_dtype=dtype)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(pipe_path, torch_dtype=dtype)
    else:
        pipe = DiffusionPipeline.from_pretrained(pipe_path, torch_dtype=dtype)
    
    if model_path == None :
        return pipe.to(device)
    # 2. 确定要替换的核心模块并加载新权重
    if hasattr(pipe, 'unet'):
        # SD1.5 / SD2 / SDXL 等 UNet 架构
        print("检测到 UNet 架构，正在替换 unet 模块...")
        from diffusers import UNet2DConditionModel
        new_unet = torch.load(model_path, map_location='cpu', weights_only=False)
        # new_unet = UNet2DConditionModel.from_pretrained(model_path, torch_dtype=dtype)
        pipe.unet = new_unet
    elif hasattr(pipe, 'transformer'):
        # SD3 / Flux 等 DiT 架构
        print("检测到 Transformer 架构，正在替换 transformer 模块...")
        # 使用 AutoModel 自动识别模型类型（SD3Transformer2DModel 等）
        new_transformer = torch.load(model_path, map_location='cpu', weights_only=False)
        # new_transformer = AutoModel.from_pretrained(model_path, torch_dtype=dtype)
        pipe.transformer = new_transformer
    else:
        raise AttributeError("当前 pipeline 未找到 unet 或 transformer 属性，无法替换。")

    # 3. 将整个 pipeline 移动到目标设备
    pipe.to(device)

    # 4. 关闭进度条（可选）
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    return pipe

def load_eval_records(dataset_path: str, num_samples: Optional[int]) -> Tuple[List[EvalRecord], Path]:
    # 统一读取评测数据：
    # 先尝试适配你这种“labels.csv/Prompts.txt + 图片目录”的结构，
    # 若不匹配，再走通用 manifest 读取逻辑。
    source_path = Path(dataset_path)
    custom_dataset = try_load_indexed_image_prompt_dataset(source_path, num_samples)
    if custom_dataset is not None:
        return custom_dataset

    manifest_path = resolve_manifest_path(source_path)
    base_dir = manifest_path.parent
    df = read_manifest(manifest_path)
    prompt_col = find_first_existing_column(df, PROMPT_COLUMNS)
    image_col = find_first_existing_column(df, IMAGE_COLUMNS, required=False)

    records: List[EvalRecord] = []
    for idx, row in df.iterrows():
        prompt = normalize_prompt(row.get(prompt_col))
        if not prompt:
            continue
        ref_image_path = None
        if image_col is not None:
            ref_image_path = resolve_image_value(row.get(image_col), base_dir)
        sample_id = f"{idx:05d}"
        records.append(EvalRecord(sample_id=sample_id, prompt=prompt, ref_image_path=ref_image_path))

    if num_samples is not None:
        records = records[: int(num_samples)]

    if not records:
        raise RuntimeError(f"No valid prompt records were found in {manifest_path}")
    return records, manifest_path


def try_load_indexed_image_prompt_dataset(
    source_path: Path,
    num_samples: Optional[int],
) -> Optional[Tuple[List[EvalRecord], Path]]:
    # 适配自定义目录结构，例如：
    # dataset_root/
    #   labels.csv 或 Prompts.txt
    #   AI Images/
    #   Resized/
    dataset_root: Optional[Path] = None
    manifest_path: Optional[Path] = None

    if source_path.is_dir():
        dataset_root = source_path
        if (dataset_root / "labels.csv").exists():
            manifest_path = dataset_root / "labels.csv"
        elif (dataset_root / "Prompts.txt").exists():
            manifest_path = dataset_root / "Prompts.txt"
    elif source_path.is_file() and source_path.name.lower() in {"labels.csv", "prompts.txt"}:
        dataset_root = source_path.parent
        manifest_path = source_path

    if dataset_root is None or manifest_path is None:
        return None

    image_dirs = get_indexed_dataset_image_dirs(dataset_root)
    if not image_dirs:
        return None

    records = load_indexed_image_prompt_records(
        dataset_root=dataset_root,
        manifest_path=manifest_path,
        image_dirs=image_dirs,
        num_samples=num_samples,
    )
    return records, manifest_path


def get_indexed_dataset_image_dirs(dataset_root: Path) -> List[Path]:
    # 在目录中查找可能存放参考图的子目录。
    image_dirs = []
    for candidate in ("AI Images", "Resized"):
        candidate_path = dataset_root / candidate
        if candidate_path.is_dir():
            image_dirs.append(candidate_path)
    return image_dirs


def load_indexed_image_prompt_records(
    dataset_root: Path,
    manifest_path: Path,
    image_dirs: Sequence[Path],
    num_samples: Optional[int],
) -> List[EvalRecord]:
    # 从 labels.csv 或 Prompts.txt 中读取 “图像编号 + prompt”。
    # 其中 prompt 里的下划线会被替换为空格，便于直接送给生成模型。
    if manifest_path.name.lower() == "labels.csv":
        df = pd.read_csv(manifest_path, encoding="utf-8-sig")
        prompt_col = find_first_existing_column(df, PROMPT_COLUMNS)
        image_col = find_first_existing_column(
            df,
            ("Image", "image_id", "id", "index", "file_name", "filename"),
            required=False,
        )
        records: List[EvalRecord] = []
        # print(records,"打印读取-----------")
        for idx, row in df.iterrows():
            prompt = normalize_prompt(row.get(prompt_col), replace_underscores=True)
            if not prompt:
                continue
            image_key = row.get(image_col) if image_col is not None else idx + 1
            ref_image_path = resolve_indexed_dataset_image_path(
                image_value=image_key,
                dataset_root=dataset_root,
                image_dirs=image_dirs,
                fallback_index=idx + 1,
            )
            # print(ref_image_path,"图片地址")
            # assert False
            records.append(
                EvalRecord(
                    sample_id=f"{idx:05d}",
                    prompt=prompt,
                    ref_image_path=ref_image_path,
                )
            )
        # print(records,"打印读取-----------")
        # assert False
    else:
        # Prompts.txt 按 CSV 方式读取，兼容表头与逗号分隔格式。
        records = []
        with manifest_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for idx, row in enumerate(reader):
                if not row:
                    continue
                first_cell = str(row[0]).strip().lstrip("\ufeff").lower()
                if idx == 0 and first_cell == "image":
                    continue

                if len(row) >= 2:
                    image_key = row[0]
                    prompt_raw = ",".join(row[1:])
                else:
                    image_key = idx + 1
                    prompt_raw = row[0]

                prompt = normalize_prompt(prompt_raw, replace_underscores=True)
                if not prompt:
                    continue
                ref_image_path = resolve_indexed_dataset_image_path(
                    image_value=image_key,
                    dataset_root=dataset_root,
                    image_dirs=image_dirs,
                    fallback_index=idx + 1,
                )
                records.append(
                    EvalRecord(
                        sample_id=f"{idx:05d}",
                        prompt=prompt,
                        ref_image_path=ref_image_path,
                    )
                )

    if num_samples is not None:
        records = records[: int(num_samples)]

    if not records:
        raise RuntimeError(f"No valid prompt records were found in {manifest_path}")
    return records


def resolve_manifest_path(path: Path) -> Path:
    # 通用 manifest 定位逻辑：
    # - 若传入的是文件，直接返回
    # - 若传入的是目录，优先寻找常见命名的清单文件
    # - 否则退化为寻找目录中的任意 jsonl/csv/tsv 文件
    if path.is_file():
        return path

    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    for candidate in (
        "metadata.jsonl",
        "metadata.csv",
        "metadata.tsv",
        "dataset.jsonl",
        "dataset.csv",
        "dataset.tsv",
        "prompts.jsonl",
        "prompts.csv",
        "prompts.tsv",
    ):
        candidate_path = path / candidate
        if candidate_path.exists():
            return candidate_path

    manifests = sorted(
        [
            item
            for item in path.iterdir()
            if item.suffix.lower() in {".jsonl", ".csv", ".tsv"} and item.is_file()
        ]
    )
    if manifests:
        return manifests[0]
    raise FileNotFoundError(f"No manifest file found in directory: {path}")


def read_manifest(manifest_path: Path) -> pd.DataFrame:
    # 按文件后缀读取清单为 DataFrame。
    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
                else:
                    rows.append({"prompt": item})
        return pd.DataFrame(rows)
    if suffix == ".csv":
        return pd.read_csv(manifest_path, encoding="utf-8")
    if suffix == ".tsv":
        return pd.read_csv(manifest_path, sep="\t", encoding="utf-8")
    raise ValueError(f"Unsupported manifest suffix: {manifest_path.suffix}")


def find_first_existing_column(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    # 在多个候选列名中，找到当前 DataFrame 里真实存在的那一列。
    # 匹配时忽略大小写和首尾空格。
    columns = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        lowered = candidate.lower()
        if lowered in columns:
            return columns[lowered]
    if required:
        raise KeyError(f"None of the expected columns exist: {candidates}")
    return None


def normalize_prompt(value: Any, replace_underscores: bool = False) -> Optional[str]:
    # 清洗 prompt 文本：
    # - 过滤空值
    # - 合并多余空格
    # - 可选地把下划线替换为空格
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = " ".join(str(value).strip().split())
    if replace_underscores:
        text = " ".join(text.replace("_", " ").split())
    return text or None


def resolve_image_value(value: Any, base_dir: Path) -> Optional[Path]:
    # 将 manifest 中的图片字段解析为实际文件路径。
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, dict):
        for key in ("path", "file_name", "filename"):
            if key in value and value[key]:
                value = value[key]
                break
    path = Path(str(value))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve(strict=False)


def resolve_indexed_dataset_image_path(
    image_value: Any,
    dataset_root: Path,
    image_dirs: Sequence[Path],
    fallback_index: int,
) -> Optional[Path]:
    # 将 “1 / 1.jpg / 相对路径” 这类图像编号或路径解析成真实图片路径。
    image_key = normalize_image_key(image_value, fallback_index)

    raw_path = Path(image_key)
    if raw_path.suffix:
        candidate = raw_path if raw_path.is_absolute() else dataset_root / raw_path
        return candidate.resolve(strict=False)

    for image_dir in image_dirs:
        exact_candidates = sorted(
            [
                item
                for item in image_dir.glob(f"{image_key}.*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            ]
        )
        if exact_candidates:
            return exact_candidates[0].resolve(strict=False)
    return None


def normalize_image_key(value: Any, fallback_index: int) -> str:
    # 规范化图片索引：
    # 例如把 1.0 统一成 "1"，便于匹配 1.jpg。
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return str(fallback_index)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)

    text = str(value).strip()
    if text.endswith(".0"):
        prefix = text[:-2]
        if prefix.isdigit():
            return prefix
    return text


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    # 将序列按 batch_size 切分，供批量推理/批量算分使用。
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    # 为 CPU/CUDA 分别创建带种子的随机数生成器，保证结果可复现。
    if device.type == "cuda":
        return torch.Generator(device=device).manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def get_pipeline_device(pipe) -> torch.device:
    # 从 pipeline 中尽量稳妥地推断其实际执行设备。
    execution_device = getattr(pipe, "_execution_device", None)
    if execution_device is not None:
        return torch.device(execution_device)
    explicit_device = getattr(pipe, "device", None)
    if explicit_device is not None:
        return torch.device(explicit_device)
    for module_name in ("transformer", "unet"):
        module = getattr(pipe, module_name, None)
        if module is None:
            continue
        try:
            return next(module.parameters()).device
        except StopIteration:
            continue
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def generate_images(pipe, records: List[EvalRecord], output_dir: Path, args: argparse.Namespace) -> List[GeneratedSample]:
    # 根据样本列表批量生成图片，并保存到 output_dir/generated。
    generated_samples: List[GeneratedSample] = []
    execution_device = get_pipeline_device(pipe)
    for batch_index, batch_records in enumerate(batched(records, max(1, args.batch_size))):
        prompts = [record.prompt for record in batch_records]
        generators =make_generator(execution_device,args.seed)
        call_kwargs: Dict[str, Any] = {
            "prompt": prompts,
            "height": args.height,
            "width": args.width,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "generator": generators ,
        }
        
        if args.negative_prompt is not None:
            call_kwargs["negative_prompt"] = args.negative_prompt if len(prompts) == 1 else [args.negative_prompt] * len(prompts)
        
        result = pipe(**call_kwargs)
        images = result.images
        print("have generated images")
        for record, image in zip(batch_records, images):
            save_path = output_dir / f"{record.sample_id}.png"
            image.save(save_path)
            generated_samples.append(
                GeneratedSample(
                    sample_id=record.sample_id,
                    prompt=record.prompt,
                    generated_path=save_path,
                    ref_image_path=record.ref_image_path,
                )
            )
    return generated_samples


@torch.inference_mode()
def compute_clip_scores(
    samples: List[GeneratedSample],
    clip_model_id: str,
    device: torch.device,
    batch_size: int,
) -> List[float]:
    # 使用 CLIP(ViT-B/16) 计算每张生成图和对应 prompt 的图文相似度分数。
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for CLIP score computation. "
            "Please install the project dependencies first."
        ) from exc

    model = CLIPModel.from_pretrained(clip_model_id).to(device)
    processor = CLIPProcessor.from_pretrained(clip_model_id)
    scores: List[float] = []

    for sample_batch in batched(samples, batch_size):
        texts = [sample.prompt for sample in sample_batch]
        images = [load_rgb_image(sample.generated_path) for sample in sample_batch]
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
        inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}
        image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
        text_features = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        batch_scores = 2.5*torch.clamp((image_features * text_features).sum(dim=-1), min=0.0)
        scores.extend(batch_scores.detach().cpu().tolist())
    return scores


def compute_ssim_scores(samples: List[GeneratedSample]) -> List[Tuple[str, float]]:
    # 对每张生成图与其参考图分别计算 SSIM。
    scores: List[Tuple[str, float]] = []
    for sample in samples:
        if sample.ref_image_path is None:
            continue
        if not sample.ref_image_path.exists():
            warnings.warn(f"Reference image not found for SSIM: {sample.ref_image_path}")
            continue
        generated = load_rgb_image(sample.generated_path)
        reference = load_rgb_image(sample.ref_image_path)
        if generated.size != reference.size:
            generated = generated.resize(reference.size, Image.BICUBIC)
        score = compute_ssim_from_pil(generated, reference)
        scores.append((sample.sample_id, score))
    return scores


def compute_ssim_from_pil(image_a: Image.Image, image_b: Image.Image) -> float:
    from skimage.metrics import structural_similarity as ssim_sk 
    
    # 尺寸对齐（保留原逻辑）
    if image_a.size != image_b.size:
        image_a = image_a.resize(image_b.size, Image.BICUBIC)
    # 转为 numpy 数组并计算标准 SSIM
    arr_a = np.asarray(image_a.convert("RGB"))
    arr_b = np.asarray(image_b.convert("RGB"))
    # data_range=255 适用于 0-255 的 uint8 图像
    return float(ssim_sk(arr_a, arr_b, data_range=255, channel_axis=-1))


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    # 将 PIL 图像转成 [1, C, H, W] 的 float tensor，范围为 [0, 1]。
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
def load_imagereward(model_name: str = "ImageReward-v1.0"):
        ms_image_reward_dir = "/root/autodl-tmp/modelscope_models/imagereward"
        ms_bert_dir = "/root/autodl-tmp/modelscope_models/bert_base_uncased"

        # ImageReward：本地必须存在（不建议再走 snapshot_download("zai-org/ImageReward")）
        if not Path(ms_image_reward_dir).exists():
            ms_image_reward_dir = "/home/gdf/prune_sd3/RL_obs/ImageReward"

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
        return RM.load(model_name,download_root="/root/autodl-tmp/modelscope_models/imagereward")



def compute_imagereward_scores(samples: List[GeneratedSample], model_name: str) -> List[float]:
    # 调用 ImageReward 模型，逐张计算生成图的奖励分数。
    
    rm_model = load_imagereward()
    scores: List[float] = []
    for sample in samples:
        image = load_rgb_image(sample.generated_path)
        score = rm_model.score(sample.prompt, image)
        if isinstance(score, torch.Tensor):
            score = score.item()
        scores.append(float(score))
    return scores


@torch.inference_mode()
def compute_fid(
    real_image_paths: List[Path],
    generated_image_paths: List[Path],
    device: torch.device,
    
) -> float:
    # 使用 Inception 特征计算真实图分布与生成图分布之间的 FID。
    # 使用 clean-fid 计算 FID，支持 GPU 加速
    fid_value = fid.compute_fid(
        str(real_image_paths), str(generated_image_paths),
        device=device,      # 传递设备
        
    )
    return float(fid_value)


def load_inception_backbone(device: torch.device):
    # 加载 FID 使用的 Inception-V3，并移除分类头，只保留特征提取部分。
    try:
        from torchvision.models import Inception_V3_Weights, inception_v3
    except ImportError as exc:
        raise RuntimeError(
            "torchvision is required for FID computation. "
            "Please install torchvision that matches your PyTorch version."
        ) from exc

    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, aux_logits=True, transform_input=False)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model, weights.transforms()


@torch.inference_mode()
def extract_inception_features(
    image_paths: List[Path],
    model: nn.Module,
    preprocess,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    # 批量提取图像的 Inception 特征。
    features: List[np.ndarray] = []
    for image_batch in batched(image_paths, batch_size):
        tensors = [preprocess(load_rgb_image(path)) for path in image_batch]
        batch_tensor = torch.stack(tensors, dim=0).to(device)
        
        outputs = model(batch_tensor)
       
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        features.append(outputs.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(features, axis=0)


def sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    # 对半正定矩阵做特征分解并计算矩阵平方根，用于 FID 公式。
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def compute_generation_flops(
    pipe,
    prompt: str,
    device: torch.device,
    height: int,
    width: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int,
    negative_prompt: Optional[str],
) -> float:
    # 对单次生成过程做 profiler 统计，返回该次生成的 FLOPs。
    try:
        from torch.profiler import ProfilerActivity, profile
    except ImportError as exc:
        raise RuntimeError("torch.profiler is required to compute FLOPs.") from exc

    activities = [ProfilerActivity.CPU]
    
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    generator = make_generator(device, seed)
    with torch.inference_mode():
        with profile(activities=activities, with_flops=True, profile_memory=False, record_shapes=False) as prof:
            call_kwargs: Dict[str, Any] = {
                "prompt": prompt,
                "height": height,
                "width": width,
                "guidance_scale": guidance_scale,
                "num_inference_steps": num_inference_steps,
                "generator": generator,
            }
            if negative_prompt is not None:
                call_kwargs["negative_prompt"] = negative_prompt
            pipe(**call_kwargs)
    print("have finish a flops")
    total_flops = 0.0
    for event in prof.key_averages():
        if getattr(event, "flops", None) is not None:
            total_flops += float(event.flops)
    return total_flops


def build_flops_prompts(
    samples: List[GeneratedSample],
    fallback_prompt: Optional[str],
    num_images: int,
) -> List[str]:
    # 构造用于 FLOPs 统计的 prompt 列表：
    # - 若指定了 flops_prompt，则重复使用该 prompt
    # - 否则循环使用生成样本中的 prompt，直到凑满 num_images
    if num_images <= 0:
        raise ValueError("--flops_num_images must be greater than 0.")

    prompt_pool = [sample.prompt for sample in samples]
    if fallback_prompt is not None:
        prompt_pool = [fallback_prompt]

    if not prompt_pool:
        raise RuntimeError("No prompts available for FLOPs computation.")

    return [prompt_pool[index % len(prompt_pool)] for index in range(num_images)]


def compute_average_generation_flops(
    pipe,
    prompts: Sequence[str],
    device: torch.device,
    height: int,
    width: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int,
    negative_prompt: Optional[str],
) -> float:
    # 多次统计单次生成 FLOPs，再对结果取平均。
    flops_values = [
        compute_generation_flops(
            pipe=pipe,
            prompt=prompt,
            device=device,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=seed + index,
            negative_prompt=negative_prompt,
        )
        for index, prompt in enumerate(prompts)
    ]
    return float(np.mean(flops_values))


def load_rgb_image(path: Path) -> Image.Image:
    # 统一按 RGB 方式读取图片，避免通道数不一致。
    with Image.open(path) as image:
        return image.convert("RGB")


if __name__ == "__main__":
    main()
