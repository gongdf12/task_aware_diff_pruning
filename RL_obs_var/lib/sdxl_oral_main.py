import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch_pruning as tp
import transformers
from diffusers import StableDiffusionXLPipeline

from dataloader import get_loaders
from prune import (
    _apply_sdxl_attention_pruning,
    _apply_sdxl_ffn_pruning,
    _get_generator_device,
    _infer_attention_headsize,
    callback_on_step_end,
    check_size,
    create_hook_fn,
    find_layers,
    get_module_by_name,
    group_modules_with_parallelism,
    iter_sdxl_transformer_blocks,
    step_info,
    truncate_prompts_for_clip,
)


SDXL_TARGET_MODULES = ["ff.net.2", "attn1.to_out.0", "attn2.to_out.0"]

DEBUG = False

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class OBS_Diff_Structured(object):
    def __init__(self, layer, layer_idx, args):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()

        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.sum_weight = 0

        self.args = args
        self.no_compensate = args.no_compensate

    def add_batch(self, inp, out, W_new, blocksize=1024):
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        W_old = self.sum_weight
        W_total = W_old + W_new
        self.H *= W_old / W_total
        self.sum_weight = W_total

        norm_factor = math.sqrt(2 / self.sum_weight)
        inp = norm_factor * inp.float()
        self.H += inp.matmul(inp.t())

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        
        assert self.columns % headsize == 0

        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        H = self.H
        del self.H

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if percdamp > 0:
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp

        column_mask = torch.zeros(self.columns, dtype=torch.bool, device=self.dev)
        pruned_columns = column_mask.count_nonzero()
        target_columns = round(self.columns // headsize * sparsity) * headsize

        if headsize > 1:
            blocksize = None
        else:
            blocksize = (target_columns - 512) // 2

        while pruned_columns < target_columns:
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
            if headsize > 1:
                Hinv_diag = torch.stack([Hinv[i:i + headsize, i:i + headsize] for i in range(0, self.columns, headsize)])
                Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag = Hinv_diag ** 2
            else:
                Hinv_diag = Hinv.diag()

            error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0)
            error[column_mask] = torch.inf
            if headsize > 1:
                head_sort_idx = error.view(-1, headsize).sum(1).argsort()
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
                cnt = headsize
            else:
                column_sort_idx = error.argsort()
                cnt = min(target_columns - pruned_columns, max(blocksize, 64), 1024)

            W = W[:, column_sort_idx]
            Hinv = Hinv[column_sort_idx, :][:, column_sort_idx]
            Hinv = torch.linalg.cholesky(Hinv, upper=True)[:cnt]

            W1 = W[:, :cnt].clone()
            Hinv1 = Hinv[:, :cnt]
            Err1 = torch.zeros_like(W1)

            for i in range(cnt):
                Err1[:, i:i + 1] = W1[:, i:i + 1] / Hinv1[i, i]
                if not self.no_compensate:
                    W1[:, i:] -= Err1[:, i:i + 1].matmul(Hinv1[i:i + 1, i:])

            W[:, :cnt] = 0
            if not self.no_compensate:
                end = self.columns - pruned_columns
                W[:, cnt:end] -= Err1.matmul(Hinv[:, cnt:end])

            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W = W[:, column_sort_idx_inv]

            pruned_idx = column_sort_idx[:cnt]
            H[pruned_idx, :] = H[:, pruned_idx] = 0
            H[pruned_idx, pruned_idx] = 1
            column_mask[pruned_idx] = 1
            pruned_columns += cnt

            if headsize > 1:
                pass
            else:
                blocksize = (blocksize - 512) // 2


        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        
        if DEBUG:
            out_gap = torch.mean((self.layer(self.inp1) - self.out1) ** 2).item()
            out = torch.mean(self.out1 ** 2).item()
            print('output_gap: %f, output: %f, output_gap / output: %f' % (out_gap, out, out_gap / out))

        pruned_indices = torch.where(column_mask)[0]
        return pruned_indices

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()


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


def resolve_layer_range(args, num_layers):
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

    if args.minlayer >= args.maxlayer:
        raise ValueError(f"Invalid layer range: minlayer={args.minlayer}, maxlayer={args.maxlayer}")


def set_pipeline_eval(pipe):
    for name in ("unet", "vae", "text_encoder", "text_encoder_2"):
        module = getattr(pipe, name, None)
        if module is not None and hasattr(module, "eval"):
            module.eval()
    return pipe


def parse_args():
    parser = argparse.ArgumentParser(description="SDXL OBS one-shot pruning using an uploaded OBS_Diff_Structured class.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the SDXL diffusers model.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--sparsity_ratio", type=float, required=True, help="Structured sparsity ratio.")
    parser.add_argument("--dataset", type=str, default="gcc3m", choices=["gcc3m", "task"], help="Calibration prompt dataset.")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of calibration prompts.")
    parser.add_argument("--batch_size", type=int, default=1, help="Calibration batch size.")
    parser.add_argument("--height", type=int, default=1024, help="Generation height.")
    parser.add_argument("--width", type=int, default=1024, help="Generation width.")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="Guidance scale.")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of denoising steps.")
    parser.add_argument("--num_pruned_groups", type=int, default=1, help="Number of module groups to prune sequentially.")
    parser.add_argument("--minlayer", type=int, default=None, help="Minimum flattened SDXL transformer block index.")
    parser.add_argument("--maxlayer", type=int, default=None, help="Maximum flattened SDXL transformer block index.")
    parser.add_argument("--no_compensate", action="store_true", help="Disable OBS compensation update.")
    parser.add_argument("--percdamp", type=float, default=0.01, help="Hessian damping ratio.")
    parser.add_argument(
        "--timestep_weight_strategy",
        type=str,
        default="linear_decrease",
        choices=["uniform", "linear_increase", "linear_decrease", "log_increase", "log_decrease"],
        help="Timestep weighting strategy.",
    )
    parser.add_argument("--timestep_min_weight", type=float, default=0.8, help="Minimum timestep weight.")
    parser.add_argument("--timestep_max_weight", type=float, default=1.2, help="Maximum timestep weight.")
    parser.add_argument("--save_model", type=str, default=None, help="Directory to save the pruned UNet.")
    parser.add_argument("--demo_evaluate", action="store_true", help="Run one demo generation after pruning.")
    parser.add_argument("--demo_dir", type=str, default="sdxl_obs_oneshot.png", help="Demo image filename.")
    parser.add_argument("--sparsity_type")
    return parser.parse_args()


@torch.no_grad()
def prune_obs_oneshot_sdxl(args):
    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    print(f"loading SDXL model from {args.model_path}")
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    pipe = set_pipeline_eval(pipe.to(device))

    timestep_weight = build_timestep_weight(args)  # 时间步
    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)  # 导入数据
    if not dataloader:
        raise RuntimeError(f"No calibration prompts loaded from dataset={args.dataset}")

    block_records = iter_sdxl_transformer_blocks(pipe.unet)
    resolve_layer_range(args, len(block_records))
    block_records = block_records[args.minlayer:args.maxlayer]
    block_map = {block_idx: block for block_idx, _, block in block_records}

    target_pruned_modules = []
    for block_idx, _, block in block_records:
        all_module_dict = find_layers(block)
        for name in SDXL_TARGET_MODULES:
            if name in all_module_dict:
                target_pruned_modules.append((block_idx, name))

    if not target_pruned_modules:
        raise RuntimeError("No SDXL target modules were found in the requested layer range.")

    modules_groups = group_modules_with_parallelism(target_pruned_modules, max(1, int(args.num_pruned_groups)))
    generator_device = _get_generator_device(device)

    print("using embedded OBS_Diff_Structured class")
    print(f"layer range: [{args.minlayer}, {args.maxlayer})")
    print(f"target modules: {SDXL_TARGET_MODULES}")
    print(f"num groups: {len(modules_groups)}")

    for g_idx, group_modules in enumerate(modules_groups):
        print(f"group {g_idx + 1}/{len(modules_groups)}: {group_modules}")
        pruner_dict = {}
        hooks = []

        for block_idx, module_name in group_modules:
            block = block_map[block_idx]
            module = find_layers(block)[module_name]
            pruner_dict[(block_idx, module_name)] = OBS_Diff_Structured(module, block_idx, args)
            hook_fn = create_hook_fn(block_idx, module_name, pruner_dict, timestep_weight)
            hooks.append(module.register_forward_hook(hook_fn))

        num_batches = (len(dataloader) + args.batch_size - 1) // args.batch_size
        for i in range(num_batches):
            prompts = dataloader[i * args.batch_size:(i + 1) * args.batch_size]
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

        for block_idx, module_name in group_modules:
            block = block_map[block_idx]
            print(f"pruning block {block_idx}: {module_name}")
            if module_name in {"attn1.to_out.0", "attn2.to_out.0"}:
                attn_name = module_name.split(".")[0]
                attn_module = get_module_by_name(block, attn_name)
                to_out = get_module_by_name(block, module_name)
                headsize = _infer_attention_headsize(attn_module, to_out)
                # print (headsize)
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=args.sparsity_ratio,
                    percdamp=args.percdamp,
                    headsize=headsize,
                )
                _apply_sdxl_attention_pruning(block, attn_name, idx, headsize)
            elif module_name == "ff.net.2":
                idx = pruner_dict[(block_idx, module_name)].struct_prune(
                    sparsity=args.sparsity_ratio,
                    percdamp=args.percdamp,
                )
                _apply_sdxl_ffn_pruning(block, idx)
            else:
                raise ValueError(f"Unsupported SDXL target module: {module_name}")

            pruner_dict[(block_idx, module_name)].free()

        
        torch.cuda.empty_cache()

    check_size(pipe.unet, SDXL_TARGET_MODULES)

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
        out_path = os.path.join("./eval_output", args.demo_dir)
        image.save(out_path)
        print(f"saved demo image to {out_path}")

    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True)
        save_path = os.path.join(args.save_model, f"pruned_unet_oral_{args.sparsity_ratio}.pt")
        torch.save(pipe.unet, save_path)
        print(f"saved pruned unet to {save_path}")


def main():
    args = parse_args()
    prune_obs_oneshot_sdxl(args)


if __name__ == "__main__":
    main()
