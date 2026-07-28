import math
import time
import os
import torch
import torch.nn as nn
import transformers
import numpy as np 
import matplotlib.pyplot as plt
import torch_pruning as tp
import torch_pruning.pruner.function as tfun
import logging
from typing import Literal
DEBUG = False 

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    finite_mask = torch.isfinite(x)
    
    if finite_mask.sum() == 0:
        return x
    
    # 用布尔索引取视图，不创建新 tensor
    x_finite = x[finite_mask]
    x_min = x_finite.min()
    x_max = x_finite.max()
    
    if x_max - x_min < eps:
        x[finite_mask] = 0.0
        return x
    
    # in-place 归一化
    x[finite_mask] -= x_min
    x[finite_mask] /= (x_max - x_min + eps)
    
    return x

def zscore_normalize_with_inf(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Z-score 归一化，已剪过的列（值为 inf）不参与归一化，保持为 torch.inf。
    """
    finite_mask = torch.isfinite(x)
    
    # 全是 inf，直接返回
    if finite_mask.sum() == 0:
        return x
    
    # 只对有限数计算均值和标准差
    x_finite = x[finite_mask]
    mean = x_finite.mean()
    std = x_finite.std()
    
    # 标准差为 0（所有有限值相等），置为 0
    if std < eps:
        x[finite_mask] = 0.0
        return x
    
    # in-place Z-score 归一化
    x[finite_mask] -= mean
    x[finite_mask] /= (std + eps)
    
    return x
def rank_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Rank 归一化：按数值排序的百分位位置映射到 [0, 1]
    """
    finite_mask = torch.isfinite(x)
    
    if finite_mask.sum() == 0:
        return x
    
    # 只对有限数排序
    x_finite = x[finite_mask]
    
    # 获取排序位置（argsort 的 argsort）
    sorted_indices = x_finite.argsort()
    ranks = torch.zeros_like(sorted_indices, dtype=torch.float32)
    ranks[sorted_indices] = torch.arange(len(x_finite), dtype=torch.float32,device=x_finite.device)
    
    # 归一化到 [0, 1]
    ranks = ranks / (len(x_finite) - 1 + eps)
    
    result = torch.zeros_like(x)
    result[finite_mask] = ranks
    result[~finite_mask] = torch.inf
    
    return result

def sigmoid_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Sigmoid 归一化：用 sigmoid 函数映射到 [0, 1]
    需要先标准化（Z-score），再用 sigmoid
    """
    finite_mask = torch.isfinite(x)
    
    if finite_mask.sum() == 0:
        return x
    
    x_finite = x[finite_mask]
    
    # Z-score 标准化
    mean = x_finite.mean()
    std = x_finite.std()
    
    if std < eps:
        x_finite_normalized = torch.zeros_like(x_finite)
    else:
        x_finite_normalized = (x_finite - mean) / std
    
    # Sigmoid 映射到 (0, 1)
    x_finite_sigmoid = torch.sigmoid(x_finite_normalized)
    
    result = torch.zeros_like(x)
    result[finite_mask] = x_finite_sigmoid
    result[~finite_mask] = torch.inf
    
    return result










"下面是关于特定任务的代码"
def reciprocal_rank_fusion(rankings: list, k: int = 60):
    """Use reciprocal rank fusion to merge multiple ranking lists."""
    fused_scores = {}
    for rank_list in rankings:
        for rank, item in enumerate(rank_list):
            if item not in fused_scores:
                fused_scores[item] = 0
            fused_scores[item] += 1 / (k + rank + 1)
    return fused_scores


def get_module_by_name(layer, name):
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)
    return module


def reciprocal_rank_fusion(rankings: list, k: int = 60):
    """Use reciprocal rank fusion to merge multiple ranking lists."""
    fused_scores = {}
    for rank_list in rankings:
        for rank, item in enumerate(rank_list):
            if item not in fused_scores:
                fused_scores[item] = 0
            fused_scores[item] += 1 / (k + rank + 1)
    return fused_scores


def get_module_by_name(layer, name):
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)
    return module

def _apply_group_update(W, Hinv, cnt, end, no_compensate):
    Wd = W[:, :cnt].clone()
    if no_compensate:
        W[:, :cnt] = 0
        return

    # Exact grouped OBS update: delta W = -W_d (G^{-1}_{dd})^{-1} G^{-1}_{d:}.
    group_coeff = torch.linalg.solve(Hinv[:cnt, :cnt], Hinv[:cnt, :end])
    W[:, :end] -= Wd.matmul(group_coeff)
    W[:, :cnt] = 0

def _is_conv1d(layer):
    return transformers is not None and isinstance(layer, transformers.Conv1D)


def _block_diag_inverse_cost(Hinv: torch.Tensor, W: torch.Tensor, block_size: int) -> torch.Tensor:
    """
    Equation (11):
        L_K = sum_i W_{i,K} (H^{-1}_{K,K})^{-1} W_{i,K}^T
    Returns one scalar cost per block.
    """
    num_cols = W.shape[1]
    num_blocks = num_cols // block_size
    costs = []
    for block_id in range(num_blocks):
        start = block_id * block_size
        end = start + block_size
        w_block = W[:, start:end]
        hinv_block = Hinv[start:end, start:end]
        metric = torch.linalg.pinv(hinv_block)
        block_cost = torch.sum((w_block @ metric) * w_block)
        costs.append(block_cost)
    return torch.stack(costs)


def _block_delta_from_hessian(H_G: torch.Tensor, H_T: torch.Tensor, block_size: int, args) -> torch.Tensor:
    """
    Equation (13):
        Delta_K = ||H_K^G||_F^2 - ||H_K^T||_F^2
    Returns one scalar score per block.
    """
    # print("------------------------------------")
    num_cols = H_G.shape[0]
    num_blocks = num_cols // block_size
    delta_scores = []
    for block_id in range(num_blocks):
        start = block_id * block_size
        end = start + block_size
        hg_block = H_G[start:end, start:end]
        ht_block = H_T[start:end, start:end]
        delta_k = args.gamma1*torch.norm(hg_block, p="fro").pow(2) - args.gamma2*torch.norm(ht_block, p="fro").pow(2)
        delta_scores.append(delta_k)
    return torch.stack(delta_scores)

def _block_param_energy(W: torch.Tensor, block_size: int) -> torch.Tensor:
    """
    Per-block parameter magnitude:
        sum_i W_{i,K} W_{i,K}^T
    Returns one scalar per block.
    """
    num_cols = W.shape[1]
    num_blocks = num_cols // block_size
    energies = []
    for block_id in range(num_blocks):
        start = block_id * block_size
        end = start + block_size
        w_block = W[:, start:end]
        energies.append(torch.sum(w_block.square()))
    return torch.stack(energies)

class Diff_Structured_task_aware(object):
    """
    只修改两部分:
    1. error -> block-level OBS loss L_K
    2. S     -> block-level Delta_K

    保持不变:
    1. concept score 融合逻辑
    2. _apply_group_update 结构化补偿
    """

    def __init__(self, layer, layer_idx, args):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()

        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if _is_conv1d(self.layer):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H_G = torch.zeros((self.columns, self.columns), device=self.dev)
        self.H_T = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.sum_weight = 0
        self.dataloader_name = "normal"
        self.args = args
        self.no_compensate = args.no_compensate
        #self.concept_layer = concept_layer

    def set_name(self, name: Literal["normal", "task"] = "normal"):
        self.dataloader_name = name

    def add_batch(self, inp, out, W_new, blocksize=1024):
        del blocksize
        if self.dataloader_name == "normal":
            if DEBUG:
                self.inp1 = inp
                self.out1 = out
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            if isinstance(self.layer, nn.Linear) or _is_conv1d(self.layer):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()

            W_old = self.sum_weight
            W_total = W_old + W_new
            self.H_G *= W_old / W_total
            self.sum_weight = W_total

            norm_factor = math.sqrt(2 / self.sum_weight)
            inp = norm_factor * inp.float()
            self.H_G += inp.matmul(inp.t())

        if self.dataloader_name == "task":
            if DEBUG:
                self.inp1 = inp
                self.out1 = out
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            if isinstance(self.layer, nn.Linear) or _is_conv1d(self.layer):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()

            W_old = self.sum_weight
            W_total = W_old + W_new
            self.H_T *= W_old / W_total
            self.sum_weight = W_total

            norm_factor = math.sqrt(2 / self.sum_weight)
            inp = norm_factor * inp.float()
            self.H_T += inp.matmul(inp.t())

    def task_hook(self, timestep_weight, step_info):
        def fn(module, input, output):
            del module
            step = step_info["current"]
            input_data = input[0].data
            current_weight = timestep_weight[step]
            num_samples = input_data.shape[0]
            W_new = current_weight * num_samples
            input_data = input_data * np.sqrt(current_weight)
            self.add_batch(input_data, output.data, W_new)

        return fn

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        del layer_idx
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if _is_conv1d(self.layer):
            W = W.t()
        W = W.float()

        H_G = self.H_G
        H_T = self.H_T
        H = 0.2*H_G+0.8*H_T
        del self.H_G
        del self.H_T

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
            blocksize = headsize
        else:
            blocksize = (target_columns - 512) // 2

        while pruned_columns < target_columns:
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))

            if headsize > 1:
                block_obs = _block_diag_inverse_cost(Hinv, W, headsize)
                block_delta = _block_delta_from_hessian(H_G, H_T, headsize,self.args)
                block_weight = _block_param_energy(W, headsize)
                block_delta = block_delta * block_weight
                block_mask = column_mask.view(-1, headsize).all(dim=1)
                block_obs[block_mask] = torch.inf
                block_delta[block_mask] = torch.inf

                # concept = torch.sum(self.concept_layer, dim=0)
                # concept = concept.view(-1, headsize).sum(dim=1)
                # concept[block_mask] = torch.inf

                err_norm = zscore_normalize_with_inf(block_obs)
                S_norm = zscore_normalize_with_inf(block_delta)
                # concept_norm = zscore_normalize_with_inf(concept)
                Score = self.args.lambda1 * err_norm - self.args.lambda2 * S_norm #+ self.args.lambda3 * concept_norm
                head_sort_idx = Score.argsort()
                column_sort_idx = torch.hstack(
                    [torch.arange(x * headsize, x * headsize + headsize, device=self.dev) for x in head_sort_idx]
                )
                cnt = headsize
                # Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, self.columns, headsize)]) # 提取对角块（）
                # Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1) # 对块进行分解，取对角
                # Hinv_diag = Hinv_diag ** 2 
                # error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0) # 计算代价
                # error[column_mask] = torch.inf
                # head_sort_idx = error.view(-1, headsize).sum(1).argsort() # 排序代价，小到大
                # column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
                # # 得到最终的列索引顺序
                # cnt = headsize
            else:
                error = _block_diag_inverse_cost(Hinv, W, 1)
                S = _block_delta_from_hessian(H_G, H_T, 1,self.args)
                S = S * _block_param_energy(W, 1)
                error[column_mask] = torch.inf
                S[column_mask] = torch.inf

                # concept = torch.sum(self.concept_layer, dim=0)
                # concept[column_mask] = torch.inf

                err_norm = zscore_normalize_with_inf(error)
                S_norm = zscore_normalize_with_inf(S)
                # concept_norm = zscore_normalize_with_inf(concept)
                Score = self.args.lambda1 * err_norm - self.args.lambda2 * S_norm #+ self.args.lambda3 * concept_norm
                column_sort_idx = Score.argsort()
                cnt = min(target_columns - pruned_columns, max(blocksize, 64), 1024)

            W = W[:, column_sort_idx]
            Hinv = Hinv[column_sort_idx, :][:, column_sort_idx]
            end = self.columns - pruned_columns
            _apply_group_update(W, Hinv, cnt, end, self.no_compensate)
            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W = W[:, column_sort_idx_inv]

            pruned_idx = column_sort_idx[:cnt]
            H[pruned_idx, :] = H[:, pruned_idx] = 0
            H[pruned_idx, pruned_idx] = 1
            column_mask[pruned_idx] = 1
            pruned_columns += cnt

            if headsize == 1:
                blocksize = (blocksize - 512) // 2

        if _is_conv1d(self.layer):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

        if DEBUG:
            out_gap = torch.mean((self.layer(self.inp1) - self.out1) ** 2).item()
            out = torch.mean(self.out1 ** 2).item()
            print("output_gap: %f, output: %f, output_gap / output: %f" % (out_gap, out, out_gap / out))

        return torch.where(column_mask)[0]

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H_G = None
        self.H_T = None
        torch.cuda.empty_cache()


class Diff_Structured_Join_Attn_task_aware(object):
    """
    只修改两部分:
    1. error_1/error_2 -> block-level OBS loss L_K
    2. S1/S2           -> block-level Delta_K

    保持不变:
    1. concept score 融合逻辑
    2. reciprocal_rank_fusion 融合排序
    3. _apply_group_update 结构化补偿
    """

    def __init__(self, layer, layer_2, layer_idx, args):
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2
        self.dev = self.layer_to_out.weight.device

        self.dataloader_name = "normal"
        self.to_out_columns = layer.weight.data.shape[1]
        self.to_add_out_columns = layer_2.weight.data.shape[1]
        self.H_G_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_T_to_add_out = torch.zeros(
            (self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev
        )
        self.H_T_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_G_to_add_out = torch.zeros(
            (self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev
        )
        self.nsamples_to_out = 0
        self.nsamples_to_add_out = 0

        self.sum_weight_to_out = 0
        self.sum_weight_to_add_out = 0
        self.dataloader_name = "normal"
        self.args = args
        self.no_compensate = args.no_compensate
        # self.concept_layer = concept_layer
        # self.concept_layer2 = concept_layer2

    def set_name(self, name: Literal["normal", "task"] = "normal"):
        self.dataloader_name = name

    def add_batch(self, inp, out, layer_name, W_new):
        if self.dataloader_name == "normal":
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            if layer_name == "attn.to_out.0":
                if isinstance(self.layer_to_out, nn.Linear) or _is_conv1d(self.layer_to_out):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()
            elif layer_name == "attn.to_add_out":
                if isinstance(self.layer_to_add_out, nn.Linear) or _is_conv1d(self.layer_to_add_out):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()

            if layer_name == "attn.to_out.0":
                W_old = self.sum_weight_to_out
                W_total = W_old + W_new
                self.H_G_to_out *= W_old / W_total
                self.sum_weight_to_out = W_total
                norm_factor = math.sqrt(2 / self.sum_weight_to_out)
                inp = norm_factor * inp.float()
                self.H_G_to_out += inp.matmul(inp.t())
            elif layer_name == "attn.to_add_out":
                W_old = self.sum_weight_to_add_out
                W_total = W_old + W_new
                self.H_G_to_add_out *= W_old / W_total
                self.sum_weight_to_add_out = W_total
                norm_factor = math.sqrt(2 / self.sum_weight_to_add_out)
                inp = norm_factor * inp.float()
                self.H_G_to_add_out += inp.matmul(inp.t())

        if self.dataloader_name == "task":
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            if layer_name == "attn.to_out.0":
                if isinstance(self.layer_to_out, nn.Linear) or _is_conv1d(self.layer_to_out):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()
            elif layer_name == "attn.to_add_out":
                if isinstance(self.layer_to_add_out, nn.Linear) or _is_conv1d(self.layer_to_add_out):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()

            if layer_name == "attn.to_out.0":
                W_old = self.sum_weight_to_out
                W_total = W_old + W_new
                self.H_T_to_out *= W_old / W_total
                self.sum_weight_to_out = W_total
                norm_factor = math.sqrt(2 / self.sum_weight_to_out)
                inp = norm_factor * inp.float()
                self.H_T_to_out += inp.matmul(inp.t())
            elif layer_name == "attn.to_add_out":
                W_old = self.sum_weight_to_add_out
                W_total = W_old + W_new
                self.H_T_to_add_out *= W_old / W_total
                self.sum_weight_to_add_out = W_total
                norm_factor = math.sqrt(2 / self.sum_weight_to_add_out)
                inp = norm_factor * inp.float()
                self.H_T_to_add_out += inp.matmul(inp.t())

    def task_hook(self, layer_name, timestep_weight, step_info):
        def fn(module, input, output):
            del module
            step = step_info["current"]
            input_data = input[0].data
            current_weight = timestep_weight[step]
            num_samples = input_data.shape[0]
            W_new = current_weight * num_samples
            input_data = input_data * np.sqrt(current_weight)
            self.add_batch(input_data, output.data, layer_name, W_new)

        return fn

    def _get_head_ranking(self, layer, H, headsize):
        W = layer.weight.data.clone().float()

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp

        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
        block_obs = _block_diag_inverse_cost(Hinv, W, headsize)
        return block_obs.argsort().tolist()

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        del layer_idx
        assert self.to_out_columns % headsize == 0
        assert self.to_add_out_columns % headsize == 0

        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        H1_G = self.H_G_to_out
        H2_G = self.H_G_to_add_out
        H1_T = self.H_T_to_out
        H2_T = self.H_T_to_add_out

        del self.H_G_to_out, self.H_T_to_add_out, self.H_G_to_add_out, self.H_T_to_out
        H1 = 0.2 * H1_G + 0.8 * H1_T
        H2 = 0.2 * H2_G + 0.8 * H2_T

        dead_1 = torch.diag(H1) == 0
        H1[dead_1, dead_1] = 1
        W1[:, dead_1] = 0

        dead_2 = torch.diag(H2) == 0
        H2[dead_2, dead_2] = 1
        W2[:, dead_2] = 0

        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H1))
            diag = torch.arange(H1.size(0), device=self.dev)
            H1[diag, diag] += damp

        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H2))
            diag = torch.arange(H2.size(0), device=self.dev)
            H2[diag, diag] += damp

        column_mask = torch.zeros(self.to_out_columns, dtype=torch.bool, device=self.dev)
        pruned_columns = column_mask.count_nonzero()
        target_columns = round(self.to_out_columns // headsize * sparsity) * headsize

        while pruned_columns < target_columns:
            Hinv_1 = torch.cholesky_inverse(torch.linalg.cholesky(H1))
            Hinv_2 = torch.cholesky_inverse(torch.linalg.cholesky(H2))

            if headsize > 1:
                block_obs_1 = _block_diag_inverse_cost(Hinv_1, W1, headsize)
                block_obs_2 = _block_diag_inverse_cost(Hinv_2, W2, headsize)
                block_delta_1 = _block_delta_from_hessian(H1_G, H1_T, headsize,self.args)
                block_delta_2 = _block_delta_from_hessian(H2_G, H2_T, headsize,self.args)
                block_delta_1 = block_delta_1 * _block_param_energy(W1, headsize)
                block_delta_2 = block_delta_2 * _block_param_energy(W2, headsize)

                block_mask = column_mask.view(-1, headsize).all(dim=1)
                block_obs_1[block_mask] = torch.inf
                block_obs_2[block_mask] = torch.inf
                block_delta_1[block_mask] = torch.inf
                block_delta_2[block_mask] = torch.inf

                # concept1 = torch.sum(self.concept_layer, dim=0).view(-1, headsize).sum(dim=1)
                # concept2 = torch.sum(self.concept_layer2, dim=0).view(-1, headsize).sum(dim=1)
                # concept1[block_mask] = torch.inf
                # concept2[block_mask] = torch.inf

                error_1 = zscore_normalize_with_inf(block_obs_1)
                error_2 = zscore_normalize_with_inf(block_obs_2)
                S1 = zscore_normalize_with_inf(block_delta_1)
                S2 = zscore_normalize_with_inf(block_delta_2)
                # concept1 = zscore_normalize_with_inf(concept1)
                # concept2 = zscore_normalize_with_inf(concept2)
                Score1 = self.args.lambda1 * error_1 - self.args.lambda2 * S1 #+ self.args.lambda3 * concept1
                Score2 = self.args.lambda1 * error_2 - self.args.lambda2 * S2 #+ self.args.lambda3 * concept2
                
                head_sort_idx_1 = Score1.argsort()
                head_sort_idx_2 = Score2.argsort()
                head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()])
                sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
                column_sort_idx = torch.hstack(
                    [torch.arange(x * headsize, x * headsize + headsize, device=self.dev) for x in sorted_heads]
                )
                
                cnt = headsize
                # Hinv_diag_1 = torch.stack([Hinv_1[i:i+headsize, i:i+headsize] for i in range(0, self.to_out_columns, headsize)])
                # Hinv_diag_1 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_1), dim1=-2, dim2=-1).reshape(-1)
                # Hinv_diag_1 = Hinv_diag_1 ** 2
                # Hinv_diag_2 = torch.stack([Hinv_2[i:i+headsize, i:i+headsize] for i in range(0, self.to_add_out_columns, headsize)])
                # Hinv_diag_2 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_2), dim1=-2, dim2=-1).reshape(-1)
                # Hinv_diag_2 = Hinv_diag_2 ** 2
                # error_1 = torch.sum(W1 ** 2 / Hinv_diag_1.unsqueeze(0), dim=0)
                # error_2 = torch.sum(W2 ** 2 / Hinv_diag_2.unsqueeze(0), dim=0)
                # head_sort_idx_1 = error_1.view(-1, headsize).sum(1).argsort()
                # head_sort_idx_2 = error_2.view(-1, headsize).sum(1).argsort()
                # head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()]) 
                # # print(f"head_merge_sort_idx: {head_merge_sort_idx}")
                # sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
                # # print(f"sorted_heads: {sorted_heads}")
                # column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in sorted_heads])
                # cnt = headsize
            else:
                error_1 = _block_diag_inverse_cost(Hinv_1, W1, 1)
                error_2 = _block_diag_inverse_cost(Hinv_2, W2, 1)
                S1 = _block_delta_from_hessian(H1_G, H1_T, 1)
                S2 = _block_delta_from_hessian(H2_G, H2_T, 1)
                S1 = S1 * _block_param_energy(W1, 1)
                S2 = S2 * _block_param_energy(W2, 1)
                # concept1 = torch.sum(self.concept_layer, dim=0)
                # concept2 = torch.sum(self.concept_layer2, dim=0)
                error_1[column_mask] = torch.inf
                error_2[column_mask] = torch.inf
                S1[column_mask] = torch.inf
                S2[column_mask] = torch.inf
                # concept1[column_mask] = torch.inf
                # concept2[column_mask] = torch.inf

                error_1 = zscore_normalize_with_inf(error_1)
                error_2 = zscore_normalize_with_inf(error_2)
                S1 = zscore_normalize_with_inf(S1)
                S2 = zscore_normalize_with_inf(S2)
                # concept1 = zscore_normalize_with_inf(concept1)
                # concept2 = zscore_normalize_with_inf(concept2)
                Score1 = self.args.lambda1 * error_1 - self.args.lambda2 * S1 #+ self.args.lambda3 * concept1
                Score2 = self.args.lambda1 * error_2 - self.args.lambda2 * S2 #+ self.args.lambda3 * concept2

                rank_fused = reciprocal_rank_fusion([Score1.argsort().tolist(), Score2.argsort().tolist()])
                sorted_cols = sorted(rank_fused.keys(), key=lambda h: rank_fused[h], reverse=True)
                column_sort_idx = torch.tensor(sorted_cols, device=self.dev, dtype=torch.long)
                cnt = 1

            W1 = W1[:, column_sort_idx]
            W2 = W2[:, column_sort_idx]
            Hinv_1 = Hinv_1[column_sort_idx, :][:, column_sort_idx]
            Hinv_2 = Hinv_2[column_sort_idx, :][:, column_sort_idx]
            end = self.to_out_columns - pruned_columns
            _apply_group_update(W1, Hinv_1, cnt, end, self.no_compensate)
            _apply_group_update(W2, Hinv_2, cnt, end, self.no_compensate)

            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W1 = W1[:, column_sort_idx_inv]
            W2 = W2[:, column_sort_idx_inv]

            pruned_idx = column_sort_idx[:cnt]
            H1[pruned_idx, :] = H1[:, pruned_idx] = 0
            H1[pruned_idx, pruned_idx] = 1
            H2[pruned_idx, :] = H2[:, pruned_idx] = 0
            H2[pruned_idx, pruned_idx] = 1
            column_mask[pruned_idx] = 1
            pruned_columns += cnt

        if _is_conv1d(self.layer_to_out):
            W1 = W1.t()
        if _is_conv1d(self.layer_to_add_out):
            W2 = W2.t()

        self.layer_to_out.weight.data = W1.reshape(self.layer_to_out.weight.shape).to(self.layer_to_out.weight.data.dtype)
        self.layer_to_add_out.weight.data = W2.reshape(self.layer_to_add_out.weight.shape).to(
            self.layer_to_add_out.weight.data.dtype
        )
        return torch.where(column_mask)[0]

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H_G_to_add_out = None
        self.H_G_to_out = None
        self.H_T_to_add_out = None
        self.H_T_to_out = None
        torch.cuda.empty_cache()

