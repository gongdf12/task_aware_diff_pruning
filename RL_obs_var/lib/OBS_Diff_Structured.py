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
class OBS_Diff_Structured(object):
    def __init__(self, layer, layer_idx,concept_layer,args): 
        # 这个类的对象是定义在线性层的某个id的参数上的，初始化时需要先确定这两个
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
        self.concept_layer = concept_layer

    def add_batch(self, inp, out, W_new, blocksize=1024):
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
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

    # Structured pruning
    def struct_prune(
        self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, 
    ):
        assert self.columns % headsize == 0
        # 按照头去减
        tick = time.time()
        W = self.layer.weight.data.clone() # 取出当前的权重
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)  # 展平
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()   #  HuggingFace 的 transformers.Conv1D（其实就是一个线性层的变体）权重存储方向和 nn.Linear 常常相反。
        W = W.float()   #  转成 float32 做数值计算（Cholesky、求逆、除法等）更稳定。

        H = self.H      #  将H取出来
        del self.H      #  释放这个大矩阵的内存

        # Handle the elements on the diagonal of the Hessian matrix that are 0
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0  # 这表示某些输入通道在校准里几乎从不激活/信息为 0，会导致 Hessian 奇异；把它们当作“无效通道”，权重也直接清零。

        # Regularize the Hessian matrix
        if percdamp > 0:
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp

        column_mask = torch.zeros(self.columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()
        value = self.columns // headsize * sparsity
        if torch.is_tensor(value):
            target_columns = torch.round(value).to(torch.int64) * headsize
        else:
            target_columns = round(value) * headsize # 要减的通道总数
        # target_columns = math.ceil(self.columns // headsize * sparsity) * headsize
        
        # 这个是按照向上取整进行修剪
        groups = self.columns // headsize
        target_groups = math.ceil(groups * sparsity)
        target_groups = max(0, min(target_groups, groups))  # 防止越界
        target_columns = target_groups * headsize

        
        
        if headsize > 1:
            pass
        else:
            blocksize = (target_columns - 512) // 2

        while pruned_columns < target_columns:     
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))  # 求逆
            if headsize > 1:
                Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, self.columns, headsize)]) # 提取对角块（）
                Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1) # 对块进行分解，取对角
                Hinv_diag = Hinv_diag ** 2 
            else:
                Hinv_diag = Hinv.diag() # 取对角

            error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0) # 计算代价
            error[column_mask] = torch.inf # 已经剪了不参与排序
            if headsize > 1:
                head_sort_idx = error.view(-1, headsize).sum(1).argsort() # 排序代价，小到大
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
                # 得到最终的列索引顺序
                cnt = headsize
            else:
                column_sort_idx = error.argsort()
                cnt = min(target_columns - pruned_columns, max(blocksize, 64), 1024) # 一次剪cnt列

            W = W[:, column_sort_idx] # 矩阵按照column_sort_idx的索引序列重新排序
            Hinv = Hinv[column_sort_idx, :][:, column_sort_idx]
            Hinv = torch.linalg.cholesky(Hinv, upper=True)[:cnt]  # 注意这里变量名叫 Hinv，但此时更像是 U（上三角因子），并只取前 cnt 行用于更新。
            
            W1 = W[:, :cnt].clone() # 待剪的那 cnt 列。
            Hinv1 = Hinv[:, :cnt]
            Err1 = torch.zeros_like(W1)

            for i in range(cnt):
                Err1[:, i:i+1] = W1[:, i:i+1] / Hinv1[i, i]
                if not self.no_compensate:
                    W1[:, i:] -= Err1[:, i:i+1].matmul(Hinv1[i:i+1, i:])  # local update
                    # 局部的补偿
            W[:, :cnt] = 0   # 真正的裁剪
            if not self.no_compensate:
                end = self.columns - pruned_columns
                W[:, cnt:end] -= Err1.matmul(Hinv[:, cnt:end])  # global update
                # 全局的补偿
            # 把 W 的列顺序恢复回原顺序
            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W = W[:, column_sort_idx_inv]
            # 记录哪些列被剪，并且更新H让他们下一轮不被选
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
        '''这里把“置零后的权重”写回模型，但注意：这一步只是置零，并没有改层的 in_features。
真正把维度裁掉是在 prune.py (line 438) / prune.py (line 439) 里用 torch_pruning 做的删 ff.net.2 的 in_channels同时删 ff.net.0.proj 的 out_channels这才会让 inner_dim 变小、计算量下降。'''
        print('pruned columns %d/%d' % ((self.layer.weight.sum(0) == 0).sum().item(), self.layer.weight.size(1)))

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

"下面是关于头补偿类的代码修改"
class OBS_Diff_Structured_main(object):
    def __init__(self, layer, layer_idx, args): 
        # 这个类的对象是定义在线性层的某个id的参数上的，初始化时需要先确定这两个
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
        tmp = inp.shape[0]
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

    # Structured pruning
    def struct_prune(
        self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, 
    ):
        assert self.columns % headsize == 0
        # 按照头去减
        tick = time.time()
        W = self.layer.weight.data.clone() # 取出当前的权重
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)  # 展平
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()   #  HuggingFace 的 transformers.Conv1D（其实就是一个线性层的变体）权重存储方向和 nn.Linear 常常相反。
        W = W.float()   #  转成 float32 做数值计算（Cholesky、求逆、除法等）更稳定。

        H = self.H      #  将H取出来
        del self.H      #  释放这个大矩阵的内存

        # Handle the elements on the diagonal of the Hessian matrix that are 0
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0  # 这表示某些输入通道在校准里几乎从不激活/信息为 0，会导致 Hessian 奇异；把它们当作“无效通道”，权重也直接清零。

        # Regularize the Hessian matrix
        if percdamp > 0:
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp

        column_mask = torch.zeros(self.columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()
        target_columns = round(self.columns // headsize * sparsity) * headsize  # 要减的通道总数
        # target_columns = math.ceil(self.columns // headsize * sparsity) * headsize
        
        # 这个是按照向上取整进行修剪
        groups = self.columns // headsize
        target_groups = math.ceil(groups * sparsity)
        target_groups = max(0, min(target_groups, groups))  # 防止越界
        target_columns = target_groups * headsize

        
        
        if headsize > 1:
            pass
        else:
            blocksize = (target_columns - 512) // 2

        while pruned_columns < target_columns:     
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))  # 求逆
            
            # print(Hinv[1:4,1:4])
            # assert False
            if headsize > 1:
                Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, self.columns, headsize)]) # 提取对角块（）
                Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1) # 对块进行分解，取对角
                Hinv_diag = Hinv_diag ** 2 
            else:
                Hinv_diag = Hinv.diag() # 取对角

            error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0) # 计算代价
            error[column_mask] = torch.inf # 已经剪了不参与排序
            if headsize > 1:
                head_sort_idx = error.view(-1, headsize).sum(1).argsort() # 排序代价，小到大
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
                # 得到最终的列索引顺序
                cnt = headsize
            else:
                column_sort_idx = error.argsort()
                cnt = min(target_columns - pruned_columns, max(blocksize, 64), 1024) # 一次剪cnt列

            W = W[:, column_sort_idx] # 矩阵按照column_sort_idx的索引序列重新排序
            Hinv = Hinv[column_sort_idx, :][:, column_sort_idx]
            Wd= W[:,:cnt].clone() # 待剪矩阵块
            end = self.columns - pruned_columns
            group_coeff = torch.linalg.solve(Hinv[:cnt, :cnt], Hinv[:cnt, :end])
            W[:, :end] -= Wd.matmul(group_coeff)
            W[:, :cnt] = 0
                
            # 把 W 的列顺序恢复回原顺序
            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W = W[:, column_sort_idx_inv]
            # 记录哪些列被剪，并且更新H让他们下一轮不被选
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
        print('pruned columns %d/%d' % ((self.layer.weight.sum(0) == 0).sum().item(), self.layer.weight.size(1)))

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

class OBS_Diff_Structured_Joint_Attn_main(object):  
    def __init__(self, layer, layer_2, layer_idx, args):
        
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2

        self.dev = self.layer_to_out.weight.device
        
        
        self.to_out_columns = layer.weight.data.shape[1]
        self.to_add_out_columns = layer_2.weight.data.shape[1]
        self.H_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_to_add_out = torch.zeros((self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev)
        
        self.nsamples_to_out = 0
        self.nsamples_to_add_out = 0

        self.sum_weight_to_out = 0
        self.sum_weight_to_add_out = 0

        self.args = args
        self.no_compensate = args.no_compensate
    
    
    def add_batch(self, inp, out, layer_name, W_new):
        # 维持img和txt 两套H
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if layer_name == "attn.to_out.0":
            if isinstance(self.layer_to_out, nn.Linear) or isinstance(self.layer_to_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()  # [hsize, seqlen]
        elif layer_name == "attn.to_add_out":
            if isinstance(self.layer_to_add_out, nn.Linear) or isinstance(self.layer_to_add_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()  # [hsize, seqlen]

        if layer_name == "attn.to_out.0":
            W_old = self.sum_weight_to_out
            W_total = W_old + W_new
            self.H_to_out *= W_old / W_total
            self.sum_weight_to_out = W_total
            norm_factor = math.sqrt(2 / self.sum_weight_to_out)
            inp = norm_factor * inp.float()
            self.H_to_out += inp.matmul(inp.t())
        elif layer_name == "attn.to_add_out":
            W_old = self.sum_weight_to_add_out
            W_total = W_old + W_new
            self.H_to_add_out *= W_old / W_total
            self.sum_weight_to_add_out = W_total
            norm_factor = math.sqrt(2 / self.sum_weight_to_add_out)
            inp = norm_factor * inp.float()
            self.H_to_add_out += inp.matmul(inp.t())

    def _get_head_ranking(self, layer, H, headsize):
        """Calculate the importance ranking of the heads based on the Hessian matrix."""
        W = layer.weight.data.clone().float()
        
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        
        # Regularize the Hessian matrix
        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp
            
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))

        Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, layer.weight.data.shape[1], headsize)])
        Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1)
        Hinv_diag = Hinv_diag ** 2
        error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0)
        
        head_errors = error.view(-1, headsize).sum(dim=1)
        return head_errors.argsort().tolist()


    # Structured pruning
    def struct_prune(
        self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, 
    ):
        assert self.to_out_columns % headsize == 0
        assert self.to_add_out_columns % headsize == 0

        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        # print(W2.shape)
        H1 = self.H_to_out
        H2 = self.H_to_add_out

        del self.H_to_out, self.H_to_add_out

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

        column_mask = torch.zeros(self.to_out_columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()

        target_columns = round(self.to_out_columns // headsize * sparsity) * headsize

       

        while pruned_columns < target_columns:     
            Hinv_1 = torch.cholesky_inverse(torch.linalg.cholesky(H1))
            Hinv_2 = torch.cholesky_inverse(torch.linalg.cholesky(H2))

            if headsize > 1:
                Hinv_diag_1 = torch.stack([Hinv_1[i:i+headsize, i:i+headsize] for i in range(0, self.to_out_columns, headsize)])
                Hinv_diag_1 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_1), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_1 = Hinv_diag_1 ** 2
                Hinv_diag_2 = torch.stack([Hinv_2[i:i+headsize, i:i+headsize] for i in range(0, self.to_add_out_columns, headsize)])
                Hinv_diag_2 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_2), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_2 = Hinv_diag_2 ** 2

            error_1 = torch.sum(W1 ** 2 / Hinv_diag_1.unsqueeze(0), dim=0)
            error_2 = torch.sum(W2 ** 2 / Hinv_diag_2.unsqueeze(0), dim=0)

            error_1[column_mask] = torch.inf
            error_2[column_mask] = torch.inf
            if headsize > 1:
                head_sort_idx_1 = error_1.view(-1, headsize).sum(1).argsort()
                head_sort_idx_2 = error_2.view(-1, headsize).sum(1).argsort()
                head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()]) 
                # print(f"head_merge_sort_idx: {head_merge_sort_idx}")
                sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
                # print(f"sorted_heads: {sorted_heads}")
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in sorted_heads])
                cnt = headsize
           
            W1 = W1[:, column_sort_idx]
            W2 = W2[:, column_sort_idx]
            Hinv_1 = Hinv_1[column_sort_idx, :][:, column_sort_idx]
            Hinv_2 = Hinv_2[column_sort_idx, :][:, column_sort_idx]
            Hinv_1 = torch.linalg.cholesky(Hinv_1, upper=True)[:cnt]
            Hinv_2 = torch.linalg.cholesky(Hinv_2, upper=True)[:cnt]
            end = self.to_out_columns - pruned_columns
            _apply_group_update(W1,Hinv_1,cnt,end,self.no_compensate)
            _apply_group_update(W1,Hinv_1,cnt,end,self.no_compensate)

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

            if headsize > 1:
                pass
            else:
                blocksize = (blocksize - 512) // 2

        if isinstance(self.layer_to_out, transformers.Conv1D):
            W1 = W1.t()
        if isinstance(self.layer_to_add_out, transformers.Conv1D):
            W2 = W2.t()

        self.layer_to_out.weight.data = W1.reshape(self.layer_to_out.weight.shape).to(self.layer_to_out.weight.data.dtype)
        self.layer_to_add_out.weight.data = W2.reshape(self.layer_to_add_out.weight.shape).to(self.layer_to_add_out.weight.data.dtype)
        
        print('pruned columns %d/%d' % ((self.layer_to_out.weight.sum(0) == 0).sum().item(), self.layer_to_out.weight.size(1)))
        print('pruned columns %d/%d' % ((self.layer_to_add_out.weight.sum(0) == 0).sum().item(), self.layer_to_add_out.weight.size(1)))

       
        pruned_indices = torch.where(column_mask)[0]

        return pruned_indices
        
        
    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()



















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

class OBS_Diff_Structured_Joint_Attn(object):  
    def __init__(self, layer, layer_2, layer_idx, args):
        
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2

        self.dev = self.layer_to_out.weight.device
        
        
        self.to_out_columns = layer.weight.data.shape[1]
        self.to_add_out_columns = layer_2.weight.data.shape[1]
        self.H_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_to_add_out = torch.zeros((self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev)
        
        self.nsamples_to_out = 0
        self.nsamples_to_add_out = 0

        self.sum_weight_to_out = 0
        self.sum_weight_to_add_out = 0

        self.args = args
        self.no_compensate = args.no_compensate
    
    
    def add_batch(self, inp, out, layer_name, W_new):
        # 维持img和txt 两套H
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if layer_name == "attn.to_out.0":
            if isinstance(self.layer_to_out, nn.Linear) or isinstance(self.layer_to_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()  # [hsize, seqlen]
        elif layer_name == "attn.to_add_out":
            if isinstance(self.layer_to_add_out, nn.Linear) or isinstance(self.layer_to_add_out, transformers.Conv1D):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()  # [hsize, seqlen]

        if layer_name == "attn.to_out.0":
            W_old = self.sum_weight_to_out
            W_total = W_old + W_new
            self.H_to_out *= W_old / W_total
            self.sum_weight_to_out = W_total
            norm_factor = math.sqrt(2 / self.sum_weight_to_out)
            inp = norm_factor * inp.float()
            self.H_to_out += inp.matmul(inp.t())
        elif layer_name == "attn.to_add_out":
            W_old = self.sum_weight_to_add_out
            W_total = W_old + W_new
            self.H_to_add_out *= W_old / W_total
            self.sum_weight_to_add_out = W_total
            norm_factor = math.sqrt(2 / self.sum_weight_to_add_out)
            inp = norm_factor * inp.float()
            self.H_to_add_out += inp.matmul(inp.t())

    def _get_head_ranking(self, layer, H, headsize):
        """Calculate the importance ranking of the heads based on the Hessian matrix."""
        W = layer.weight.data.clone().float()
        
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        
        # Regularize the Hessian matrix
        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp
            
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))

        Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, layer.weight.data.shape[1], headsize)])
        Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1)
        Hinv_diag = Hinv_diag ** 2
        error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0)
        
        head_errors = error.view(-1, headsize).sum(dim=1)
        return head_errors.argsort().tolist()


    # Structured pruning
    def struct_prune(
        self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, 
    ):
        assert self.to_out_columns % headsize == 0
        assert self.to_add_out_columns % headsize == 0

        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        # print(W2.shape)
        H1 = self.H_to_out
        H2 = self.H_to_add_out

        del self.H_to_out, self.H_to_add_out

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

        column_mask = torch.zeros(self.to_out_columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()

        target_columns = torch.round(self.to_out_columns // headsize * sparsity) * headsize

       

        while pruned_columns < target_columns:     
            Hinv_1 = torch.cholesky_inverse(torch.linalg.cholesky(H1))
            Hinv_2 = torch.cholesky_inverse(torch.linalg.cholesky(H2))

            if headsize > 1:
                Hinv_diag_1 = torch.stack([Hinv_1[i:i+headsize, i:i+headsize] for i in range(0, self.to_out_columns, headsize)])
                Hinv_diag_1 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_1), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_1 = Hinv_diag_1 ** 2
                Hinv_diag_2 = torch.stack([Hinv_2[i:i+headsize, i:i+headsize] for i in range(0, self.to_add_out_columns, headsize)])
                Hinv_diag_2 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_2), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_2 = Hinv_diag_2 ** 2

            error_1 = torch.sum(W1 ** 2 / Hinv_diag_1.unsqueeze(0), dim=0)
            error_2 = torch.sum(W2 ** 2 / Hinv_diag_2.unsqueeze(0), dim=0)

            error_1[column_mask] = torch.inf
            error_2[column_mask] = torch.inf
            if headsize > 1:
                head_sort_idx_1 = error_1.view(-1, headsize).sum(1).argsort()
                head_sort_idx_2 = error_2.view(-1, headsize).sum(1).argsort()
                head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()]) 
                # print(f"head_merge_sort_idx: {head_merge_sort_idx}")
                sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
                # print(f"sorted_heads: {sorted_heads}")
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in sorted_heads])
                cnt = headsize
           
            W1 = W1[:, column_sort_idx]
            W2 = W2[:, column_sort_idx]
            Hinv_1 = Hinv_1[column_sort_idx, :][:, column_sort_idx]
            Hinv_2 = Hinv_2[column_sort_idx, :][:, column_sort_idx]
            Hinv_1 = torch.linalg.cholesky(Hinv_1, upper=True)[:cnt]
            Hinv_2 = torch.linalg.cholesky(Hinv_2, upper=True)[:cnt]
            
            W1_prune = W1[:, :cnt].clone()
            W2_prune = W2[:, :cnt].clone()
            Hinv1 = Hinv_1[:, :cnt]
            Hinv2 = Hinv_2[:, :cnt]
            Err1 = torch.zeros_like(W1_prune)
            Err2 = torch.zeros_like(W2_prune)

            for i in range(cnt):
                Err1[:, i:i+1] = W1_prune[:, i:i+1] / Hinv1[i, i]
                Err2[:, i:i+1] = W2_prune[:, i:i+1] / Hinv2[i, i]
                if not self.no_compensate:
                    W1_prune[:, i:] -= Err1[:, i:i+1].matmul(Hinv1[i:i+1, i:])  # local update
                    W2_prune[:, i:] -= Err2[:, i:i+1].matmul(Hinv2[i:i+1, i:])  # local update

            W1[:, :cnt] = 0
            W2[:, :cnt] = 0
            if not self.no_compensate:
                end = self.to_out_columns - pruned_columns
                
                W1[:, cnt:end] -= Err1.matmul(Hinv_1[:, cnt:end])  # global update
                W2[:, cnt:end] -= Err2.matmul(Hinv_2[:, cnt:end])  # global update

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

            if headsize > 1:
                pass
            else:
                blocksize = (blocksize - 512) // 2

        if isinstance(self.layer_to_out, transformers.Conv1D):
            W1 = W1.t()
        if isinstance(self.layer_to_add_out, transformers.Conv1D):
            W2 = W2.t()

        self.layer_to_out.weight.data = W1.reshape(self.layer_to_out.weight.shape).to(self.layer_to_out.weight.data.dtype)
        self.layer_to_add_out.weight.data = W2.reshape(self.layer_to_add_out.weight.shape).to(self.layer_to_add_out.weight.data.dtype)
        
        print('pruned columns %d/%d' % ((self.layer_to_out.weight.sum(0) == 0).sum().item(), self.layer_to_out.weight.size(1)))
        print('pruned columns %d/%d' % ((self.layer_to_add_out.weight.sum(0) == 0).sum().item(), self.layer_to_add_out.weight.size(1)))

       
        pruned_indices = torch.where(column_mask)[0]

        return pruned_indices
        
        
    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()


class Diff_Structured_task_aware(object):
      # 这个类在打分上进行改进，主要是计算通用分数，特定任务分数，混合评分与区分特定的通道
    def __init__(self, layer, layer_idx, concept_layer, args):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()

        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H_G = torch.zeros((self.columns, self.columns), device=self.dev)
        self.H_T = torch.zeros((self.columns, self.columns), device=self.dev)  # 两个H矩阵用于存储不同数据集的矩阵
        self.nsamples = 0
        self.sum_weight = 0
        self.dataloader_name = "normal"
        self.args = args
        self.no_compensate = args.no_compensate
        self.concept_layer = concept_layer

    def set_name(self,name:Literal['normal','task']='normal'):
        self.dataloader_name = name

    def add_batch(self, inp, out, W_new, blocksize=1024):
        if self.dataloader_name == 'normal':
            if DEBUG:
                self.inp1 = inp
                self.out1 = out
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            tmp = inp.shape[0]
            if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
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
        if self.dataloader_name == 'task':
            if DEBUG:
                self.inp1 = inp
                self.out1 = out
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            tmp = inp.shape[0]
            if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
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

    def task_hook(self, timestep_weight,step_info): #这个钩子和OBS的一样只用于计算self.H
        def fn(module, input, output):
            step = step_info["current"]
            # pruner = pruner_dict[(block_idx, layer_name)]
                
            # get the input data
            input_data = input[0].data

            current_weight = timestep_weight[step]
            num_samples = input_data.shape[0]
            W_new = current_weight * num_samples
            
            input_data = input_data * np.sqrt(current_weight) #等价于让 Hessian 累积变成带权的 Σ w * x x^T
            # call add_batch, pass the weighted input data
            self.add_batch(input_data, output.data, W_new)
        return fn


    
    def struct_prune(self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, ):
        # 使用两个不同的激活H计算S
        W = self.layer.weight.data.clone() # 取出当前的权重
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)  # 展平
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()   #  HuggingFace 的 transformers.Conv1D（其实就是一个线性层的变体）权重存储方向和 nn.Linear 常常相反。
        W = W.float() 
        H_G = self.H_G
        H_T = self.H_T
        # S_G = torch.square(W)*self.H_G
        # S_T = torch.square(W)*self.H_T
        # S = torch.sum(S_G + S_T,dim=0)
        #H =   (0.2*self.H_G+0.8*self.H_T)
        H = H_G
        del self.H_G
        del self.H_T
        H_G_d = torch.diagonal(H_G,0)
        H_T_d = torch.diagonal(H_T,0)
        # S_G = torch.square(W)*H_G_d.unsqueeze(0)
        # S_T = torch.square(W)*H_T_d.unsqueeze(0)
        # S = torch.sum(S_G+S_T,dim=0)



        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0  # 这表示某些输入通道在校准里几乎从不激活/信息为 0，会导致 Hessian 奇异；把它们当作“无效通道”，权重也直接清零。

        # Regularize the Hessian matrix
        if percdamp > 0:
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp

        column_mask = torch.zeros(self.columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()
        target_columns = round(self.columns // headsize * sparsity) * headsize  # 要减的通道总数
        # 这个是按照向上取整进行修剪
        # groups = self.columns // headsize
        # target_groups = math.ceil(groups * sparsity)
        # target_groups = max(0, min(target_groups, groups))  # 防止越界
        # target_columns = target_groups * headsize
        # print(target_columns,sparsity,self.columns,"观察是否有超出的危险")
        
        if headsize > 1:
            pass
        else:
            blocksize = (target_columns - 512) // 2
        while pruned_columns < target_columns:     
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))  # 求逆
            # print(Hinv.shape,"Hinv_diag的shape1")
            if headsize > 1:
                Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, self.columns, headsize)]) # 提取对角块（）
                Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1) # 对块进行分解，取对角
                Hinv_diag = Hinv_diag ** 2 
            else:
                Hinv_diag = Hinv.diag() # 取对角
            # print(Hinv_diag.shape,"Hinv_diag的shape2")
            error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0) # 计算代价
            error[column_mask] = torch.inf # 已经剪了不参与排序
            S_G = torch.square(W)*H_G_d.unsqueeze(0)
            S_T = torch.square(W)*H_T_d.unsqueeze(0)
            S = torch.sum(S_G-S_T,dim=0)
            S[column_mask] = torch.inf
            concept = torch.sum(self.concept_layer,dim=0)
            concept[column_mask] = torch.inf
            err_norm = zscore_normalize_with_inf(error)
            S_norm = zscore_normalize_with_inf(S)
            concept_norm = zscore_normalize_with_inf(concept)
            print(self.args.lambda1,self.args.lambda2,self.args.lambda3,"--------------------这一轮测试的超参数")
            Score = (self.args.lambda1*err_norm - self.args.lambda2*S_norm + self.args.lambda3*concept_norm)
            # Score = (error+ S + concept)
            if headsize > 1:
                head_sort_idx = Score.view(-1, headsize).sum(1).argsort() # 排序代价，小到大
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in head_sort_idx])
                # 得到最终的列索引顺序
                cnt = headsize
            else:
                column_sort_idx = Score.argsort()
                cnt = min(target_columns - pruned_columns, max(blocksize, 64), 1024) # 一次剪cnt列

            W = W[:, column_sort_idx] # 矩阵按照column_sort_idx的索引序列重新排序
            Hinv = Hinv[column_sort_idx, :][:, column_sort_idx]
            end = self.columns - pruned_columns
            _apply_group_update(W, Hinv, cnt, end, self.no_compensate)
            column_sort_idx_inv = torch.argsort(column_sort_idx)
            W = W[:, column_sort_idx_inv]
            # 记录哪些列被剪，并且更新H让他们下一轮不被选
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
        print('pruned columns %d/%d' % ((self.layer.weight.sum(0) == 0).sum().item(), self.layer.weight.size(1)))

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
        self.H_G = None
        self.H_T = None
        torch.cuda.empty_cache() 

class Diff_Structured_Join_Attn_task_aware(object):
    def __init__(self, layer, layer_2, layer_idx,concept_layer,concept_layer2, args):
        
        self.layer_to_out = layer
        self.layer_to_add_out = layer_2

        self.dev = self.layer_to_out.weight.device
        
        self.dataloader_name = "normal"
        self.to_out_columns = layer.weight.data.shape[1]  # 这个是最开始的初始化的函数决定的
        self.to_add_out_columns = layer_2.weight.data.shape[1]
        self.H_G_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_T_to_add_out = torch.zeros((self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev)
        self.H_T_to_out = torch.zeros((self.layer_to_out.in_features, self.layer_to_out.in_features), device=self.dev)
        self.H_G_to_add_out = torch.zeros((self.layer_to_add_out.in_features, self.layer_to_add_out.in_features), device=self.dev)
        self.nsamples_to_out = 0
        self.nsamples_to_add_out = 0

        self.sum_weight_to_out = 0
        self.sum_weight_to_add_out = 0
        self.dataloader_name = 'normal' # 默认为normal
        self.args = args
        self.no_compensate = args.no_compensate
        self.concept_layer = concept_layer
        self.concept_layer2 = concept_layer2

    def set_name(self,name:Literal['normal','task']='normal'):
        self.dataloader_name = name

    
    def add_batch(self, inp, out, layer_name, W_new):
       
        if self.dataloader_name == "normal" :
            # 维持img和txt 两套H
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            tmp = inp.shape[0]
            if layer_name == "attn.to_out.0":
                if isinstance(self.layer_to_out, nn.Linear) or isinstance(self.layer_to_out, transformers.Conv1D):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()  # [hsize, seqlen]
            elif layer_name == "attn.to_add_out":
                if isinstance(self.layer_to_add_out, nn.Linear) or isinstance(self.layer_to_add_out, transformers.Conv1D):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()  # [hsize, seqlen]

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
        if self.dataloader_name == "task" :
            # 维持img和txt 两套H
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            tmp = inp.shape[0]
            if layer_name == "attn.to_out.0":
                if isinstance(self.layer_to_out, nn.Linear) or isinstance(self.layer_to_out, transformers.Conv1D):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()  # [hsize, seqlen]
            elif layer_name == "attn.to_add_out":
                if isinstance(self.layer_to_add_out, nn.Linear) or isinstance(self.layer_to_add_out, transformers.Conv1D):
                    if len(inp.shape) == 3:
                        inp = inp.reshape((-1, inp.shape[-1]))
                    inp = inp.t()  # [hsize, seqlen]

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
    def task_hook(self, layer_name,timestep_weight,step_info): #这个钩子和OBS的一样只用于计算self.H
        def fn(module, input, output):
            step = step_info["current"]
            # pruner = pruner_dict[(block_idx, layer_name)]
            

            # get the input data
            input_data = input[0].data

            current_weight = timestep_weight[step]
            num_samples = input_data.shape[0]
            W_new = current_weight * num_samples
            
            input_data = input_data * np.sqrt(current_weight) #等价于让 Hessian 累积变成带权的 Σ w * x x^T
            # call add_batch, pass the weighted input data
            self.add_batch(input_data, output.data, layer_name, W_new)
        return fn
    def _get_head_ranking(self, layer, H, headsize):
        """Calculate the importance ranking of the heads based on the Hessian matrix."""
        W = layer.weight.data.clone().float()
        
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        
        # Regularize the Hessian matrix
        if self.args.percdamp > 0:
            damp = self.args.percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.size(0), device=self.dev)
            H[diag, diag] += damp
            
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))

        Hinv_diag = torch.stack([Hinv[i:i+headsize, i:i+headsize] for i in range(0, layer.weight.data.shape[1], headsize)])
        Hinv_diag = torch.diagonal(torch.linalg.cholesky(Hinv_diag), dim1=-2, dim2=-1).reshape(-1)
        Hinv_diag = Hinv_diag ** 2
        error = torch.sum(W ** 2 / Hinv_diag.unsqueeze(0), dim=0)
        
        head_errors = error.view(-1, headsize).sum(dim=1)
        return head_errors.argsort().tolist()


    # Structured pruning
    def struct_prune(
        self, sparsity, headsize=1, percdamp=0.0, layer_idx=None, 
    ):
        assert self.to_out_columns % headsize == 0
        assert self.to_add_out_columns % headsize == 0

        W1 = self.layer_to_out.weight.data.clone().float()
        W2 = self.layer_to_add_out.weight.data.clone().float()
        # print(W2.shape,"w2的形状============================")
        H1_G = self.H_G_to_out
        H2_G = self.H_G_to_add_out
        H1_T = self.H_T_to_out
        H2_T = self.H_T_to_add_out

        del self.H_G_to_out, self.H_T_to_add_out, self.H_G_to_add_out, self.H_T_to_out
        H1 = (0.2*H1_G+0.8*H1_T)
        H2 = (0.2*H2_G+0.8*H2_T)
        H1_d = torch.diagonal(H1,0).unsqueeze(0)
        H2_d = torch.diagonal(H2,0).unsqueeze(0)
        H1_G_d = torch.diagonal(H1_G,0).unsqueeze(0)
        H2_G_d = torch.diagonal(H2_G,0).unsqueeze(0)
        H1_T_d = torch.diagonal(H1_T,0).unsqueeze(0)
        H2_T_d = torch.diagonal(H2_T,0).unsqueeze(0)
        # S1 = torch.sum(torch.square(W1)*H1_d,dim=0)

        # S2 = torch.sum(torch.square(W2)*H2_d,dim=0)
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

        column_mask = torch.zeros(self.to_out_columns, dtype=torch.bool, device=self.dev) # 1 for remove
        pruned_columns = column_mask.count_nonzero()
        target_columns = round(self.to_out_columns // headsize * sparsity) * headsize
        print(target_columns,sparsity,self.to_out_columns,"观察是否有超出的危险")
       

        while pruned_columns < target_columns:     
            Hinv_1 = torch.cholesky_inverse(torch.linalg.cholesky(H1))
            Hinv_2 = torch.cholesky_inverse(torch.linalg.cholesky(H2))

            if headsize > 1:
                Hinv_diag_1 = torch.stack([Hinv_1[i:i+headsize, i:i+headsize] for i in range(0, self.to_out_columns, headsize)])
                Hinv_diag_1 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_1), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_1 = Hinv_diag_1 ** 2
                Hinv_diag_2 = torch.stack([Hinv_2[i:i+headsize, i:i+headsize] for i in range(0, self.to_add_out_columns, headsize)])
                Hinv_diag_2 = torch.diagonal(torch.linalg.cholesky(Hinv_diag_2), dim1=-2, dim2=-1).reshape(-1)
                Hinv_diag_2 = Hinv_diag_2 ** 2

            error_1 = torch.sum(W1 ** 2 / Hinv_diag_1.unsqueeze(0), dim=0)
            error_2 = torch.sum(W2 ** 2 / Hinv_diag_2.unsqueeze(0), dim=0)
            S1_G = torch.square(W1)*H1_G_d
            S2_G = torch.square(W1)*H2_G_d
            S1_T = torch.square(W1)*H1_T_d
            S2_T = torch.square(W1)*H2_T_d
            S1 = torch.sum(S1_G-S1_T,dim=0)
            S2 = torch.sum(S2_G-S2_T,dim=0)
            # S1 = torch.sum(torch.square(W1)*H1_d,dim=0)
            # S2 = torch.sum(torch.square(W2)*H2_d,dim=0)
            concept1 = torch.sum(self.concept_layer,dim=0)
            concept2 = torch.sum(self.concept_layer2,dim=0)
            error_1[column_mask] = torch.inf
            error_2[column_mask] = torch.inf
            S1[column_mask] = torch.inf
            S2[column_mask] = torch.inf
            concept1[column_mask] = torch.inf
            concept2[column_mask] = torch.inf

            # 归一化
            error_1 = zscore_normalize_with_inf(error_1)
            error_2 = zscore_normalize_with_inf(error_2)
            S1 = zscore_normalize_with_inf(S1)
            S2 = zscore_normalize_with_inf(S2)
            concept1 = zscore_normalize_with_inf(concept1)
            concept2 = zscore_normalize_with_inf(concept2)
            Score1 = (self.args.lambda1*error_1-self.args.lambda2*S1+self.args.lambda3*concept1)
            Score2 = (self.args.lambda1*error_2-self.args.lambda2*S2+self.args.lambda3*concept2)
            if headsize > 1:
                head_sort_idx_1 = Score1.view(-1, headsize).sum(1).argsort()
                head_sort_idx_2 = Score2.view(-1, headsize).sum(1).argsort()
                head_merge_sort_idx = reciprocal_rank_fusion([head_sort_idx_1.tolist(), head_sort_idx_2.tolist()]) 
                # print(f"head_merge_sort_idx: {head_merge_sort_idx}")
                sorted_heads = sorted(head_merge_sort_idx.keys(), key=lambda h: head_merge_sort_idx[h], reverse=True)
                # print(f"sorted_heads: {sorted_heads}")
                column_sort_idx = torch.hstack([torch.arange(x * headsize, x * headsize + headsize) for x in sorted_heads])
                cnt = headsize
            
            W1 = W1[:, column_sort_idx]
            W2 = W2[:, column_sort_idx]
            Hinv_1 = Hinv_1[column_sort_idx, :][:, column_sort_idx]
            Hinv_2 = Hinv_2[column_sort_idx, :][:, column_sort_idx]
            # Hinv_1 = torch.linalg.cholesky(Hinv_1, upper=True)[:cnt]
            # Hinv_2 = torch.linalg.cholesky(Hinv_2, upper=True)[:cnt]
            
            # W1_prune = W1[:, :cnt].clone()
            # W2_prune = W2[:, :cnt].clone()
            # Hinv1 = Hinv_1[:, :cnt]
            # Hinv2 = Hinv_2[:, :cnt]
            # Err1 = torch.zeros_like(W1_prune)
            # Err2 = torch.zeros_like(W2_prune)

            # for i in range(cnt):
            #     Err1[:, i:i+1] = W1_prune[:, i:i+1] / Hinv1[i, i]
            #     Err2[:, i:i+1] = W2_prune[:, i:i+1] / Hinv2[i, i]
            #     if not self.no_compensate:
            #         W1_prune[:, i:] -= Err1[:, i:i+1].matmul(Hinv1[i:i+1, i:])  # local update
            #         W2_prune[:, i:] -= Err2[:, i:i+1].matmul(Hinv2[i:i+1, i:])  # local update

            # W1[:, :cnt] = 0
            # W2[:, :cnt] = 0
            # if not self.no_compensate:
            #     end = self.to_out_columns - pruned_columns
                
            #     W1[:, cnt:end] -= Err1.matmul(Hinv_1[:, cnt:end])  # global update
            #     W2[:, cnt:end] -= Err2.matmul(Hinv_2[:, cnt:end])  # global update
            end = self.to_out_columns - pruned_columns
            _apply_group_update(W1,Hinv_1,cnt,end,self.no_compensate)
            _apply_group_update(W2,Hinv_2,cnt,end,self.no_compensate)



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

            if headsize > 1:
                pass
            else:
                blocksize = (blocksize - 512) // 2

        if isinstance(self.layer_to_out, transformers.Conv1D):
            W1 = W1.t()
        if isinstance(self.layer_to_add_out, transformers.Conv1D):
            W2 = W2.t()

        self.layer_to_out.weight.data = W1.reshape(self.layer_to_out.weight.shape).to(self.layer_to_out.weight.data.dtype)
        self.layer_to_add_out.weight.data = W2.reshape(self.layer_to_add_out.weight.shape).to(self.layer_to_add_out.weight.data.dtype)
        
        print('pruned columns %d/%d' % ((self.layer_to_out.weight.sum(0) == 0).sum().item(), self.layer_to_out.weight.size(1)))
        print('pruned columns %d/%d' % ((self.layer_to_add_out.weight.sum(0) == 0).sum().item(), self.layer_to_add_out.weight.size(1)))

       
        pruned_indices = torch.where(column_mask)[0]

        return pruned_indices
        
        
    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H_G_to_add_out = None
        self.H_G_to_out = None
        self.H_T_to_add_out = None
        self.H_T_to_out = None
        torch.cuda.empty_cache()

