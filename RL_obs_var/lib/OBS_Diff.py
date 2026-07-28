import math
import time

import torch
import torch.nn as nn
import transformers


DEBUG = False 

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class OBS_Diff:

    def __init__(self, layer, args):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        # 统一变成 【out , in】模式
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)  
            '''如果是二维卷积层,那么W的形状可能是[out_channels, in_channels, kernel_height, kernel_width]，使用flatten(1)后，形状变成[out_channels, in_channels * kernel_height * kernel_width]。'''
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1] 
        # 初始化 Hessian 近似矩阵 H，大小是 [in_features, in_features]；后面会累加 x x^T
        
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.arg = args
        self.no_compensate = args.no_compensate
        self.sum_weight = 0
    def add_batch(self, inp, out, W_new, blocksize=1024):
        # 把本次 forward 的输入激活 inp（在 hook 里已做 timestep-aware 加权）累积进 Hessian 近似 H
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
                # [B, T, C] → [B*T, C]，把 token 维展平
            inp = inp.t()


        W_old = self.sum_weight

        W_total = W_old + W_new
        self.H *= W_old / W_total #把旧的 H 按权重比例缩放，相当于做一个加权平均/融合（避免不同批次权重不同导致尺度不一致）。

        self.sum_weight = W_total
        
        norm_factor = math.sqrt(2 / self.sum_weight)
        inp = norm_factor * inp.float()
        self.H += inp.matmul(inp.t()) # 核心：H += x x^T，得到输入的二阶统计（Hessian/Gram 近似
    
    def fasterprune(
        self, sparsity, prunen=0, prunem=0, blocksize=128, percdamp=.01
    ):
        # 在已经有 H 的前提下，求一个“在给定稀疏率下、输出扰动尽量小”的稀疏权重矩阵，并把结果写回 self.layer.weight
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()  # 剪枝过程用 float32 做数值稳定计算。

        tick = time.time()

        H = self.H
        del self.H 
        dead = torch.diag(H) == 0  # 如果某些输入维从没出现过（或被屏蔽），会导致对角为 0，H 不可逆。
        H[dead, dead] = 1
        W[:, dead] = 0

        Losses = torch.zeros(self.rows, device=self.dev)  # 记录每个输出通道累计损失（主要是 debug/分析用）。

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp # 给 Hessian 对角加阻尼，提升可逆性/稳定性
        H = torch.linalg.cholesky(H)  # H = L（下三角），满足 L L^T = H。

        H = torch.cholesky_inverse(H) # 变成 H^{-1}。
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        mask = None

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prunen == 0: 
                if mask is not None:
                    mask1 = mask[:, i1:i2]
                else:
                    # 重要性的计算
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                    # 找到要删除的阈值
                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                    mask1 = tmp <= thresh # 创建一个布尔掩码，标记出tmp中小于等于阈值的元素。这些位置将被认为是需要剪枝的（即置为零）。
            else: # 说明走 N:M
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prunen != 0 and i % prunem == 0:
                    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
                    # 对每一行（每个 out 通道），在这 M 个里挑 N 个置为 True（剪掉）
                q = w.clone()
                q[mask1[:, i]] = 0


                Q1[:, i] = q  # 把结果写到输出块里
                Losses1[:, i] = (w - q) ** 2 / d ** 2
                # 接下来的部分是误差补偿
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            Losses += torch.sum(Losses1, 1) / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

            if DEBUG:
                self.layer.weight.data[:, :i2] = W[:, :i2]
                self.layer.weight.data[:, i2:] = W[:, i2:]
                print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))
                print(torch.sum(Losses))

        torch.cuda.synchronize()
        print('time %.2f' % (time.time() - tick))

        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()