# 这个类用来实现wanda算法，
import time 
import heapq 
import transformers
import torch 
import torch.nn as nn 
from collections import defaultdict
from dataloader import get_loaders 
from collections import OrderedDict
import numpy as np
import torch_pruning as tp
from  rl  import RLStructuredOBSPruner, RLSearchConfig, ReplayEntry
import gc

class WandaDiffPruner:
    def __init__(self, layer):
        # 对齐官方 Wanda：为每个输入通道维护 scaler_row，
        # 后续使用 |W| * sqrt(scaler_row) 作为打分。
        self.layer = layer
        self.dev = self.layer.weight.device
        W = self.layer.weight.data
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.columns = W.shape[1]
        self.scaler_row = torch.zeros(self.columns, device=self.dev, dtype=torch.float32)
        self.nsamples = 0.0

    def add_batch(self, inp, out, W_new=None):
        # 这里只统计输入激活，不依赖输出值；保留 out 参数是为了兼容现有 hook 接口。
        # 这里按官方 WrappedGPT 的思路，维护 scaler_row 的滑动平均。
        del out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, (nn.Linear, transformers.Conv1D)):
            inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        elif isinstance(self.layer, nn.Conv2d):
            inp = inp.flatten(2)
            inp = inp.permute(1, 0, 2).reshape(inp.shape[1], -1)
        else:
            inp = inp.reshape((-1, inp.shape[-1])).t()

        # 扩散模型里额外引入 timestep 权重；当权重为 1 时就退化为官方实现。
        sample_weight = float(W_new) if W_new is not None else 1.0
        effective_tmp = tmp * sample_weight
        if effective_tmp <= 0:
            return

        if self.nsamples > 0:
            self.scaler_row *= self.nsamples / (self.nsamples + effective_tmp)
        self.nsamples += effective_tmp
        inp = inp.type(torch.float32)
        self.scaler_row += (torch.norm(inp, p=2, dim=1) ** 2) / self.nsamples * sample_weight

    def fasterprune(self, sparsity, prunen=0, prunem=0):
        # 将层权重转成二维矩阵视图，统一处理 Linear / Conv1D / Conv2d。
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        if self.nsamples <= 0:
            raise RuntimeError("Wanda calibration did not collect any activations.")

        # Wanda 打分：权重绝对值 × sqrt(scaler_row)。
        metric = torch.abs(W) * torch.sqrt(self.scaler_row.reshape((1, -1)))
        mask = torch.zeros_like(metric, dtype=torch.bool)

        if prunen != 0:
            # N:M 模式下，在每个局部分组里裁掉分数最小的 prunen 个权重。
            for start in range(0, self.columns, prunem):
                end = min(start + prunem, self.columns)
                local_metric = metric[:, start:end]
                k = min(prunen, local_metric.shape[1])
                if k <= 0:
                    continue
                idx = torch.topk(local_metric, k, dim=1, largest=False).indices
                mask[:, start:end].scatter_(1, idx, True)
        else:
            # 对齐官方 Wanda：按每个输出通道（每一行）分别排序并裁剪。
            num_pruned_per_row = int(metric.shape[1] * sparsity)
            if num_pruned_per_row > 0:
                sort_res = torch.sort(metric, dim=-1, stable=True)
                indices = sort_res[1][:, :num_pruned_per_row]
                mask.scatter_(1, indices, True)

        W[mask] = 0
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

    def free(self):
        self.scaler_row = None
        torch.cuda.empty_cache()


class WandaStructuredPruner(WandaDiffPruner):
    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        # 结构化扩展仍然使用标准 Wanda 的逐权重分数：
        # |W| * sqrt(scaler_row)，只是再把它聚合成列 / head 分数。
        del percdamp, layer_idx
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        if self.nsamples <= 0:
            raise RuntimeError("Wanda structured calibration did not collect any activations.")

        assert W.shape[1] % headsize == 0
        metric = torch.abs(W) * torch.sqrt(self.scaler_row.reshape((1, -1)))
        column_score = torch.sum(metric, dim=0)

        if headsize > 1:
            head_score = column_score.view(-1, headsize).sum(dim=1)
            target_heads = round(head_score.numel() * sparsity)
            if target_heads <= 0:
                return torch.empty(0, dtype=torch.long, device=self.dev)
            prune_heads = torch.topk(head_score, target_heads, largest=False).indices
            pruned_indices = torch.hstack(
                [torch.arange(h * headsize, h * headsize + headsize, device=self.dev) for h in prune_heads.tolist()]
            )
            return pruned_indices.sort().values

        target_columns = round(column_score.numel() * sparsity)
        if target_columns <= 0:
            return torch.empty(0, dtype=torch.long, device=self.dev)
        return torch.topk(column_score, target_columns, largest=False).indices.sort().values


class WandaStructuredJointAttnPruner:
    def __init__(self, layer, layer_2, layer_idx, args):
        del layer_idx, args
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2
        self.dev = self.layer_to_out.weight.device

        self.to_out_columns = self.layer_to_out.weight.data.shape[1]
        self.to_add_out_columns = self.layer_to_add_out.weight.data.shape[1]
        if self.to_out_columns != self.to_add_out_columns:
            raise ValueError("SD3 joint attention expects matched inner dimensions for to_out and to_add_out.")

        self.scaler_row_to_out = torch.zeros(self.to_out_columns, device=self.dev, dtype=torch.float32)
        self.scaler_row_to_add_out = torch.zeros(self.to_add_out_columns, device=self.dev, dtype=torch.float32)
        self.nsamples_to_out = 0.0
        self.nsamples_to_add_out = 0.0

    def add_batch(self, inp, out, layer_name, sample_weight=1.0):
        del out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        inp = inp.reshape((-1, inp.shape[-1])).t().type(torch.float32)

        sample_weight = float(sample_weight)
        effective_tmp = tmp * sample_weight
        if effective_tmp <= 0:
            return

        if layer_name == "attn.to_out.0":
            if self.nsamples_to_out > 0:
                self.scaler_row_to_out *= self.nsamples_to_out / (self.nsamples_to_out + effective_tmp)
            self.nsamples_to_out += effective_tmp
            self.scaler_row_to_out += (torch.norm(inp, p=2, dim=1) ** 2) / self.nsamples_to_out * sample_weight
        elif layer_name == "attn.to_add_out":
            if self.nsamples_to_add_out > 0:
                self.scaler_row_to_add_out *= self.nsamples_to_add_out / (self.nsamples_to_add_out + effective_tmp)
            self.nsamples_to_add_out += effective_tmp
            self.scaler_row_to_add_out += (torch.norm(inp, p=2, dim=1) ** 2) / self.nsamples_to_add_out * sample_weight
        else:
            raise ValueError(f"Unsupported layer_name for joint Wanda attention: {layer_name}")

    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None):
        # joint attention 版本对两条输出分支分别计算标准 Wanda 分数，再相加做 head 排序。
        del percdamp, layer_idx
        if self.nsamples_to_out <= 0 or self.nsamples_to_add_out <= 0:
            raise RuntimeError("Wanda structured joint attention calibration did not collect any activations.")

        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        assert W1.shape[1] % headsize == 0
        assert W2.shape[1] % headsize == 0

        metric_1 = torch.abs(W1) * torch.sqrt(self.scaler_row_to_out.reshape((1, -1)))
        metric_2 = torch.abs(W2) * torch.sqrt(self.scaler_row_to_add_out.reshape((1, -1)))
        column_score = torch.sum(metric_1, dim=0) + torch.sum(metric_2, dim=0)

        if headsize > 1:
            head_score = column_score.view(-1, headsize).sum(dim=1)
            target_heads = round(head_score.numel() * sparsity)
            if target_heads <= 0:
                return torch.empty(0, dtype=torch.long, device=self.dev)
            prune_heads = torch.topk(head_score, target_heads, largest=False).indices
            pruned_indices = torch.hstack(
                [torch.arange(h * headsize, h * headsize + headsize, device=self.dev) for h in prune_heads.tolist()]
            )
            return pruned_indices.sort().values

        target_columns = round(column_score.numel() * sparsity)
        if target_columns <= 0:
            return torch.empty(0, dtype=torch.long, device=self.dev)
        return torch.topk(column_score, target_columns, largest=False).indices.sort().values

    def free(self):
        self.scaler_row_to_out = None
        self.scaler_row_to_add_out = None
        torch.cuda.empty_cache()
