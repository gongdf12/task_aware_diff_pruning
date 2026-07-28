import torch
from dataloader import get_loaders
"这个是扩展的diff-pruning算法"
def _linear_col_taylor_score(layer):
    weight = getattr(layer, "weight", None)
    if weight is None:
        return None
    grad = weight.grad
    if grad is None:
        print("grad is none")
        return torch.zeros(weight.shape[1], device=weight.device, dtype=torch.float32)
    return torch.sum(torch.abs(weight.detach().float() * grad.detach().float()), dim=0)


def _linear_row_taylor_score(layer):
    weight = getattr(layer, "weight", None)
    if weight is None:
        return None
    grad = weight.grad
    if grad is None:
        return torch.zeros(weight.shape[0], device=weight.device, dtype=torch.float32)
    return torch.sum(torch.abs(weight.detach().float() * grad.detach().float()), dim=1)


def _merge_channel_scores(scores, target_len, device):
    out = torch.zeros(int(target_len), device=device, dtype=torch.float32)
    for score in scores:
        if score is None:
            continue
        if score.numel() == 0:
            continue
        n = min(int(target_len), int(score.numel()))
        out[:n] += score[:n].to(device=device, dtype=torch.float32)
    return out


def _get_generator_device(dev):
    return dev.type if hasattr(dev, "type") else "cuda"


def _resolve_timesteps(pipe, args, dev):
    scheduler = getattr(pipe, "scheduler", None)
    timesteps = None
    if scheduler is not None and hasattr(scheduler, "set_timesteps") and hasattr(scheduler, "timesteps"):
        scheduler.set_timesteps(int(args.num_inference_steps), device=dev)
        timesteps = scheduler.timesteps
    if timesteps is None or len(timesteps) == 0:
        timesteps = torch.arange(int(args.num_inference_steps), device=dev, dtype=torch.long)
    max_steps = min(int(getattr(args, "diff_pruning_max_steps", 1000)), int(len(timesteps)))
    return timesteps, max_steps


def _build_sd3_fallback_latents(pipe, args, dev, dtype, batch):
    transformer = pipe.transformer
    cfg = getattr(transformer, "config", None)
    in_channels = int(getattr(cfg, "in_channels", 16))
    vae_scale = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    latent_h = max(1, int(args.height) // vae_scale)
    latent_w = max(1, int(args.width) // vae_scale)
    return torch.randn(batch, in_channels, latent_h, latent_w, device=dev, dtype=dtype)


def _build_sdxl_fallback_latents(pipe, args, dev, dtype, batch):
    unet = pipe.unet
    cfg = getattr(unet, "config", None)
    in_channels = int(getattr(cfg, "in_channels", 4))
    vae_scale = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    latent_h = max(1, int(args.height) // vae_scale)
    latent_w = max(1, int(args.width) // vae_scale)
    return torch.randn(batch, in_channels, latent_h, latent_w, device=dev, dtype=dtype)


@torch.no_grad()
def _latents_from_prompts_sd3(pipe, prompts, args, dev, dtype, seed_offset):
    gen = torch.Generator(_get_generator_device(dev)).manual_seed(int(args.seed) + int(seed_offset))
    out = pipe(
        prompt=prompts,
        prompt_2=prompts,
        prompt_3=prompts,
        height=int(args.height),
        width=int(args.width),
        num_inference_steps=int(args.num_inference_steps),
        guidance_scale=float(args.guidance_scale),
        output_type="latent",
        generator=gen,
    )
    latents = getattr(out, "images", None)
    if not torch.is_tensor(latents):
        raise RuntimeError("SD3 pipeline did not return tensor latents for output_type='latent'.")
    return latents.to(device=dev, dtype=dtype)


@torch.no_grad()
def _latents_from_prompts_sdxl(pipe, prompts, args, dev, dtype, seed_offset):
    gen = torch.Generator(_get_generator_device(dev)).manual_seed(int(args.seed) + int(seed_offset))
    out = pipe(
        prompt=prompts,
        prompt_2=prompts,
        height=int(args.height),
        width=int(args.width),
        num_inference_steps=int(args.num_inference_steps),
        guidance_scale=float(args.guidance_scale),
        output_type="latent",
        generator=gen,
    )
    latents = getattr(out, "images", None)
    if not torch.is_tensor(latents):
        raise RuntimeError("SDXL pipeline did not return tensor latents for output_type='latent'.")
    return latents.to(device=dev, dtype=dtype)


@torch.no_grad()
def _encode_prompts_sd3(pipe, prompts, dev, dtype):
    transformer = pipe.transformer
    cfg = getattr(transformer, "config", None)
    batch = len(prompts)
    prompt_embeds = None
    pooled = None
    try:
        encoded = pipe.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            prompt_3=prompts,
            device=dev,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        if isinstance(encoded, tuple):
            if len(encoded) >= 1:
                prompt_embeds = encoded[0]
            if len(encoded) >= 3:
                pooled = encoded[2]
    except Exception:
        prompt_embeds = None
        pooled = None

    if prompt_embeds is None:
        seq_len = 77
        tok = getattr(pipe, "tokenizer", None)
        if tok is not None and hasattr(tok, "model_max_length"):
            try:
                seq_len = int(tok.model_max_length)
            except Exception:
                seq_len = 77
        joint_dim = int(
            getattr(cfg, "joint_attention_dim", None)
            or getattr(cfg, "cross_attention_dim", None)
            or getattr(cfg, "caption_projection_dim", None)
            or 2048
        )
        prompt_embeds = torch.randn(batch, seq_len, joint_dim, device=dev, dtype=dtype)
    else:
        prompt_embeds = prompt_embeds.to(device=dev, dtype=dtype)
        if prompt_embeds.shape[0] != batch:
            prompt_embeds = prompt_embeds[:1].repeat(batch, 1, 1)

    if pooled is None:
        pooled_dim = int(
            getattr(cfg, "pooled_projection_dim", None)
            or getattr(cfg, "caption_projection_dim", None)
            or getattr(cfg, "joint_attention_dim", None)
            or 2048
        )
        pooled = torch.randn(batch, pooled_dim, device=dev, dtype=dtype)
    else:
        pooled = pooled.to(device=dev, dtype=dtype)
        if pooled.shape[0] != batch:
            pooled = pooled[:1].repeat(batch, 1)

    return prompt_embeds, pooled


@torch.no_grad()
def _encode_prompts_sdxl(pipe, prompts, dev, dtype):
    unet = pipe.unet
    cfg = getattr(unet, "config", None)
    batch = len(prompts)
    prompt_embeds = None
    pooled = None
    try:
        encoded = pipe.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            device=dev,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        if isinstance(encoded, tuple):
            if len(encoded) >= 1:
                prompt_embeds = encoded[0]
            if len(encoded) >= 3:
                pooled = encoded[2]
    except Exception:
        prompt_embeds = None
        pooled = None

    if prompt_embeds is None:
        seq_len = 77
        cross_dim = int(getattr(cfg, "cross_attention_dim", 2048))
        prompt_embeds = torch.randn(batch, seq_len, cross_dim, device=dev, dtype=dtype)
    else:
        prompt_embeds = prompt_embeds.to(device=dev, dtype=dtype)
        if prompt_embeds.shape[0] != batch:
            prompt_embeds = prompt_embeds[:1].repeat(batch, 1, 1)

    if pooled is None:
        pooled_dim = int(getattr(cfg, "projection_class_embeddings_input_dim", 1280))
        pooled = torch.randn(batch, pooled_dim, device=dev, dtype=dtype)
    else:
        pooled = pooled.to(device=dev, dtype=dtype)
        if pooled.shape[0] != batch:
            pooled = pooled[:1].repeat(batch, 1)

    return prompt_embeds, pooled


@torch.enable_grad()
def _prune_diff_pruning_sd3(
    args,
    pipe,
    target_modules,
    dev,
    *,
    get_module_by_name,
    find_layers,
    infer_attention_headsize,
    apply_sd3_attention_pruning,
    apply_sd3_ffn_pruning,
    truncate_prompts,
):
    if not hasattr(pipe, "transformer") or not hasattr(pipe.transformer, "transformer_blocks"):
        raise ValueError("diff-pruning (SD3) expects a pipeline with `transformer.transformer_blocks`.")
    if args.sparsity_type != "structured":
        raise ValueError("diff-pruning in this repo currently supports `--sparsity_type structured` only.")

    print("Starting Diff-Pruning (SD3 structured) ...")
    transformer = pipe.transformer
    transformer.train()
    transformer.zero_grad(set_to_none=True)

    try:
        model_dtype = next(transformer.parameters()).dtype
    except StopIteration:
        model_dtype = torch.float32
    if hasattr(dev, "type") and dev.type == "cpu" and model_dtype == torch.float16:
        model_dtype = torch.float32

    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)
    batch_size = max(1, int(args.batch_size))
    num_batches = (len(dataloader) + batch_size - 1) // batch_size
    timesteps, max_steps = _resolve_timesteps(pipe, args, dev)
    thr = float(getattr(args, "diff_pruning_thr", 0.05))
    ran_steps = 0
    for batch_idx in range(num_batches):
        prompts = dataloader[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        if len(prompts) == 0:
            continue
        if truncate_prompts is not None:
            prompts = truncate_prompts(pipe, prompts)

        encoder_hidden_states, pooled_projections = _encode_prompts_sd3(pipe, prompts, dev, model_dtype)

        try:
            clean_hidden = _latents_from_prompts_sd3(pipe, prompts, args, dev, model_dtype, seed_offset=batch_idx)
        except Exception:
            clean_hidden = _build_sd3_fallback_latents(pipe, args, dev, model_dtype, len(prompts))
        noise = torch.randn_like(clean_hidden)

        loss_max = 0.0
        for step_idx in range(max_steps):
            t = timesteps[step_idx]
            t_batch = t.expand(clean_hidden.shape[0]).to(device=dev)

            scheduler = getattr(pipe, "scheduler", None)
            if scheduler is not None and hasattr(scheduler, "add_noise"):
                noisy_hidden = scheduler.add_noise(clean_hidden, noise, t_batch)
            else:
                alpha = float(step_idx + 1) / float(max_steps)
                noisy_hidden = clean_hidden + alpha * noise

            out = transformer(
                hidden_states=noisy_hidden,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=t_batch,
                return_dict=True,
            )
            pred = out.sample if hasattr(out, "sample") else out[0]
            loss = torch.mean((pred.float() - noise.float()) ** 2)
            loss.backward()
            ran_steps += 1

            loss_val = float(loss.detach().item())
            if loss_val > loss_max:
                loss_max = loss_val
            if loss_val < loss_max*thr:
                break

    print(f"Diff-Pruning gradient accumulation steps: {ran_steps}")

    blocks = transformer.transformer_blocks
    for block_idx in range(args.minlayer, args.maxlayer):
        block = blocks[block_idx]
        all_module_dict = find_layers(block)

        for module_name in target_modules:
            if module_name not in all_module_dict:
                continue

            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            sparsity = float(max(0.0, min(1.0, sparsity)))
            if sparsity <= 0.0:
                continue

            if module_name == "attn.to_out.0":
                attn_module = get_module_by_name(block, "attn")
                to_out = get_module_by_name(block, "attn.to_out.0")
                headsize = infer_attention_headsize(attn_module, to_out)
                inner_dim = int(getattr(to_out, "in_features", 0))
                if inner_dim <= 0 or headsize <= 0 or inner_dim % headsize != 0:
                    continue

                channel_scores = _merge_channel_scores(
                    scores=[
                        _linear_col_taylor_score(get_module_by_name(block, "attn.to_out.0")),
                        _linear_col_taylor_score(get_module_by_name(block, "attn.to_add_out")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.to_q")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.to_k")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.to_v")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.add_k_proj")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.add_q_proj")),
                        _linear_row_taylor_score(get_module_by_name(block, "attn.add_v_proj")),
                    ],
                    target_len=inner_dim,
                    device=to_out.weight.device,
                )

                n_heads = inner_dim // headsize
                max_prunable_heads = max(n_heads - 1, 0)
                target_heads = min(int(round(n_heads * sparsity)), max_prunable_heads)
                if target_heads <= 0:
                    continue

                head_scores = channel_scores.view(n_heads, headsize).sum(dim=1)
                prune_heads = torch.topk(head_scores, target_heads, largest=False).indices.tolist()
                idx = torch.hstack(
                    [
                        torch.arange(h * headsize, h * headsize + headsize, device=to_out.weight.device, dtype=torch.long)
                        for h in prune_heads
                    ]
                )
                apply_sd3_attention_pruning(block, idx.sort().values, headsize)

            elif module_name in {"ff.net.2", "ff_context.net.2"}:
                target_layer = get_module_by_name(block, module_name)
                in_ch = int(getattr(target_layer, "in_features", 0))
                max_prunable = max(in_ch - 1, 0)
                target_pruned = min(int(round(in_ch * sparsity)), max_prunable)
                if target_pruned <= 0:
                    continue

                col_score = _linear_col_taylor_score(target_layer)
                idx = torch.topk(col_score, target_pruned, largest=False).indices.sort().values
                apply_sd3_ffn_pruning(block, module_name, idx)

    transformer.zero_grad(set_to_none=True)
    transformer.eval()
    torch.cuda.empty_cache()
    print("Diff-Pruning (SD3 structured) completed.")


@torch.enable_grad()
def _prune_diff_pruning_sdxl(
    args,
    pipe,
    target_modules,
    dev,
    *,
    get_module_by_name,
    find_layers,
    iter_sdxl_transformer_blocks,
    infer_attention_headsize,
    apply_sdxl_attention_pruning,
    apply_sdxl_ffn_pruning,
    truncate_prompts,
):
    if not hasattr(pipe, "unet") or pipe.unet is None:
        raise ValueError("diff-pruning (SDXL) expects a pipeline with `unet`.")
    if args.sparsity_type != "structured":
        raise ValueError("diff-pruning in this repo currently supports `--sparsity_type structured` only.")

    print("Starting Diff-Pruning (SDXL structured) ...")
    unet = pipe.unet
    unet.train()
    unet.zero_grad(set_to_none=True)

    try:
        model_dtype = next(unet.parameters()).dtype
    except StopIteration:
        model_dtype = torch.float32
    if hasattr(dev, "type") and dev.type == "cpu" and model_dtype == torch.float16:
        model_dtype = torch.float32

    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)
    batch_size = max(1, int(args.batch_size))
    num_batches = (len(dataloader) + batch_size - 1) // batch_size
    timesteps, max_steps = _resolve_timesteps(pipe, args, dev)
    thr = float(getattr(args, "diff_pruning_thr", 0.05))
    ran_steps = 0
    for batch_idx in range(num_batches):
        prompts = dataloader[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        if len(prompts) == 0:
            continue
        if truncate_prompts is not None:
            prompts = truncate_prompts(pipe, prompts)

        prompt_embeds, pooled_prompt_embeds = _encode_prompts_sdxl(pipe, prompts, dev, model_dtype)
        add_time_ids = torch.tensor(
            [[int(args.height), int(args.width), 0, 0, int(args.height), int(args.width)]],
            device=dev,
            dtype=pooled_prompt_embeds.dtype,
        ).repeat(len(prompts), 1)

        try:
            clean_hidden = _latents_from_prompts_sdxl(pipe, prompts, args, dev, model_dtype, seed_offset=batch_idx)
        except Exception:
            clean_hidden = _build_sdxl_fallback_latents(pipe, args, dev, model_dtype, len(prompts))
        noise = torch.randn_like(clean_hidden)

        loss_max = 0.0
        for step_idx in range(max_steps):
            t = timesteps[step_idx]
            t_batch = t.expand(clean_hidden.shape[0]).to(device=dev)

            scheduler = getattr(pipe, "scheduler", None)
            if scheduler is not None and hasattr(scheduler, "add_noise"):
                noisy_hidden = scheduler.add_noise(clean_hidden, noise, t_batch)
            else:
                alpha = float(step_idx + 1) / float(max_steps)
                noisy_hidden = clean_hidden + alpha * noise

            out = unet(
                sample=noisy_hidden,
                timestep=t_batch,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids},
                return_dict=True,
            )
            pred = out.sample if hasattr(out, "sample") else out[0]
            loss = torch.mean((pred.float() - noise.float()) ** 2)
            loss.backward()
            ran_steps += 1

            loss_val = float(loss.detach().item())
            if loss_val > loss_max:
                loss_max = loss_val
            if loss_max > 0.0 and (loss_val / loss_max) < thr:
                break

    print(f"Diff-Pruning gradient accumulation steps: {ran_steps}")

    block_records = iter_sdxl_transformer_blocks(unet)
    block_map = {idx: block for idx, _, block in block_records}
    for block_idx in range(args.minlayer, args.maxlayer):
        block = block_map[block_idx]
        all_module_dict = find_layers(block)

        for module_name in target_modules:
            if module_name not in all_module_dict:
                continue

            sparsity = args.sparsity_ratio[block_idx] if isinstance(args.sparsity_ratio, list) else args.sparsity_ratio
            sparsity = float(max(0.0, min(1.0, sparsity)))
            if sparsity <= 0.0:
                continue

            if module_name in {"attn1.to_out.0", "attn2.to_out.0"}:
                attn_name = module_name.split(".")[0]
                attn_module = get_module_by_name(block, attn_name)
                to_out = get_module_by_name(block, module_name)
                headsize = infer_attention_headsize(attn_module, to_out)
                inner_dim = int(getattr(to_out, "in_features", 0))
                if inner_dim <= 0 or headsize <= 0 or inner_dim % headsize != 0:
                    continue

                channel_scores = _merge_channel_scores(
                    scores=[
                        _linear_col_taylor_score(get_module_by_name(block, module_name)),
                        _linear_row_taylor_score(get_module_by_name(block, f"{attn_name}.to_q")),
                        _linear_row_taylor_score(get_module_by_name(block, f"{attn_name}.to_k")),
                        _linear_row_taylor_score(get_module_by_name(block, f"{attn_name}.to_v")),
                    ],
                    target_len=inner_dim,
                    device=to_out.weight.device,
                )

                n_heads = inner_dim // headsize
                max_prunable_heads = max(n_heads - 1, 0)
                target_heads = min(int(round(n_heads * sparsity)), max_prunable_heads)
                if target_heads <= 0:
                    continue

                head_scores = channel_scores.view(n_heads, headsize).sum(dim=1)
                prune_heads = torch.topk(head_scores, target_heads, largest=False).indices.tolist()
                idx = torch.hstack(
                    [
                        torch.arange(h * headsize, h * headsize + headsize, device=to_out.weight.device, dtype=torch.long)
                        for h in prune_heads
                    ]
                )
                apply_sdxl_attention_pruning(block, attn_name, idx.sort().values, headsize)

            elif module_name == "ff.net.2":
                target_layer = get_module_by_name(block, module_name)
                in_ch = int(getattr(target_layer, "in_features", 0))
                max_prunable = max(in_ch - 1, 0)
                target_pruned = min(int(round(in_ch * sparsity)), max_prunable)
                if target_pruned <= 0:
                    continue

                col_score = _linear_col_taylor_score(target_layer)
                idx = torch.topk(col_score, target_pruned, largest=False).indices.sort().values
                apply_sdxl_ffn_pruning(block, idx)

    unet.zero_grad(set_to_none=True)
    unet.eval()
    torch.cuda.empty_cache()
    print("Diff-Pruning (SDXL structured) completed.")


def prune_diff_pruning(
    args,
    pipe,
    target_modules,
    dev,
    *,
    model_family,
    get_module_by_name,
    find_layers,
    iter_sdxl_transformer_blocks,
    infer_attention_headsize,
    apply_sd3_attention_pruning,
    apply_sd3_ffn_pruning,
    apply_sdxl_attention_pruning,
    apply_sdxl_ffn_pruning,
    truncate_prompts,
):
    family = str(model_family).lower()
    if family == "sd3":
        return _prune_diff_pruning_sd3(
            args,
            pipe,
            target_modules,
            dev,
            get_module_by_name=get_module_by_name,
            find_layers=find_layers,
            infer_attention_headsize=infer_attention_headsize,
            apply_sd3_attention_pruning=apply_sd3_attention_pruning,
            apply_sd3_ffn_pruning=apply_sd3_ffn_pruning,
            truncate_prompts=truncate_prompts,
        )
    if family == "sdxl":
        return _prune_diff_pruning_sdxl(
            args,
            pipe,
            target_modules,
            dev,
            get_module_by_name=get_module_by_name,
            find_layers=find_layers,
            iter_sdxl_transformer_blocks=iter_sdxl_transformer_blocks,
            infer_attention_headsize=infer_attention_headsize,
            apply_sdxl_attention_pruning=apply_sdxl_attention_pruning,
            apply_sdxl_ffn_pruning=apply_sdxl_ffn_pruning,
            truncate_prompts=truncate_prompts,
        )
    raise ValueError(f"Unsupported model family for diff-pruning: {model_family}")
