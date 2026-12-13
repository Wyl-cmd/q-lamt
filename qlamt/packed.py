# -*- coding: utf-8 -*-
"""三值打包基座：2-bit codes + 每 128 块 fp16 scale 的 Linear 实现。

设计目标（对齐 Q-LAMT 的 splice 语义）：
- 基座权重**始终以打包形式保存**，不展开成 dense bf16（内存 ~2.1bit/权重）
- 前向/反向按输出行分块反量化，峰值显存只与 chunk 大小有关
- 只有 "嫁接行" (graft) 是 fp16 可训练参数，其余全部冻结
- 写回时只需要新三值化嫁接行，更新对应 codes
"""
from __future__ import annotations

try:
    from .cuda_dequant import dequant_cuda as _cuda_dequant
except Exception:
    _cuda_dequant = None

import torch
import torch.nn as nn
import torch.nn.functional as F


# 256 字节 -> 4 个码 的查表（避免逐位运算）
_LUT = None


def _lut(device):
    global _LUT
    if _LUT is None or _LUT.device != device:
        idx = torch.arange(256, device=device, dtype=torch.long)
        t = torch.stack([(idx >> 0) & 3, (idx >> 2) & 3, (idx >> 4) & 3, (idx >> 6) & 3], dim=-1)
        _LUT = (t - 1).to(torch.float32)  # (256,4) ∈ {-1,0,1}
    return _LUT


def unpack_fast(packed: torch.Tensor, inn: int) -> torch.Tensor:
    """uint8 (rows, inn/4) -> float32 (rows, inn)，查表法。"""
    rows = packed.shape[0]
    lut = _lut(packed.device)
    v = lut[packed.long()]                 # (rows, inn/4, 4)
    return v.reshape(rows, inn)


def hadamard_fast(x: torch.Tensor) -> torch.Tensor:
    """快速 Walsh-Hadamard 变换（未归一化），x: (..., 1024) -> 同行形状。"""
    n = x.shape[-1]
    h = 1
    y = x.contiguous()
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2)
        y = y.reshape(*x.shape[:-1], n)
        h *= 2
    return y

QK = 128
BLOCK = 1024
CHUNK_ROWS = 1024


# ---------------------------------------------------------------- 打包/解包
def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """int8 {-1,0,1} (out, in) -> uint8 (out, in/4)。"""
    out, inn = codes.shape
    c = (codes.to(torch.int16) + 1).to(torch.uint8).reshape(out, inn // 4, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()


def unpack_codes(packed: torch.Tensor, inn: int) -> torch.Tensor:
    """uint8 (out, in/4) -> int8 (out, in)。"""
    out = packed.shape[0]
    p = packed.to(torch.int16)
    c = torch.stack([(p >> 0) & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=-1)
    return (c.reshape(out, inn) - 1).to(torch.int8)


def dequant_range(packed: torch.Tensor, scales: torch.Tensor, r0: int, r1: int,
                  inn: int, out_dtype=torch.bfloat16,
                  signs: torch.Tensor | None = None,
                  H: torch.Tensor | None = None) -> torch.Tensor:
    """反量化 [r0:r1) 行 -> (rows, inn) 的**展开空间**权重。

    折叠码 -> 乘 scale -> 逆 Hadamard(unfold) -> 乘 signs。
    """
    if _cuda_dequant is not None and signs is not None:
        return _cuda_dequant(packed[r0:r1], signs, inn, out_dtype, scales[r0:r1])
    codes = unpack_fast(packed[r0:r1], inn)
    d = scales[r0:r1].float()
    w = (codes.reshape(r1 - r0, inn // QK, QK) * d.unsqueeze(-1)).reshape(r1 - r0, inn)
    if signs is not None:
        nb = inn // BLOCK
        w = (hadamard_fast(w.reshape(r1 - r0, nb, BLOCK)) * signs.reshape(1, -1, BLOCK)).reshape(r1 - r0, inn)
        w = w / (BLOCK ** 0.5)
    return w.to(out_dtype)


def dequant_rows(packed, scales, rows, inn, out_dtype=torch.bfloat16,
                 signs=None, H=None):
    """按任意行索引反量化（展开空间）。"""
    idx = torch.as_tensor(rows, dtype=torch.long, device=packed.device)
    if _cuda_dequant is not None and signs is not None:
        return _cuda_dequant(packed.index_select(0, idx).contiguous(), signs, inn, out_dtype, scales.index_select(0, idx).contiguous())
    codes = unpack_fast(packed[idx], inn)
    d = scales[idx].float()
    w = (codes.reshape(len(idx), inn // QK, QK) * d.unsqueeze(-1)).reshape(len(idx), inn)
    if signs is not None:
        nb = inn // BLOCK
        w = (hadamard_fast(w.reshape(len(idx), nb, BLOCK)) * signs.reshape(1, -1, BLOCK)).reshape(len(idx), inn)
        w = w / (BLOCK ** 0.5)
    return w.to(out_dtype)


# ---------------------------------------------------------------- autograd


def quantize_rows_ste(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """把若干行量化到三值网格（fold -> tern(128) -> unfold），返回 float32。

    用于 graft 行：保证"训练时的有效权重"就是"写回后的部署权重"。
    """
    n, inn = w.shape
    nb = inn // BLOCK
    H = _H_cached(w.device)
    wb = w.reshape(n, nb, BLOCK)
    sb = signs.reshape(1, nb, BLOCK)
    fold = (wb * sb) @ H
    v = fold.reshape(n, inn // QK, QK)
    d = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    codes = torch.clamp(torch.round(v / d), -1, 1)
    vq = (codes * d).reshape(n, nb, BLOCK)
    unfold = (vq @ H) * sb
    return unfold.reshape(n, inn)


_H_CACHE = {}


def _H_cached(device):
    key = str(device)
    if key not in _H_CACHE:
        import math
        n = BLOCK
        h = torch.ones((1, 1), dtype=torch.float32, device=device)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H_CACHE[key] = h / math.sqrt(n)
    return _H_CACHE[key]


class PackedLinearFn(torch.autograd.Function):
    """y = x @ W^T (+ graft 修正)，W 由 2-bit 包按块反量化得到。"""

    @staticmethod
    def forward(ctx, x, packed, scales, graft_rows, graft_w, bias, signs, H):
        inn = x.shape[-1]
        out_rows = packed.shape[0]
        ys = []
        with torch.no_grad():
            for r0 in range(0, out_rows, CHUNK_ROWS):
                r1 = min(r0 + CHUNK_ROWS, out_rows)
                w = dequant_range(packed, scales, r0, r1, inn, x.dtype, signs, H)
                ys.append(F.linear(x, w))
        y = torch.cat(ys, dim=-1)
        if graft_rows is not None and graft_rows.numel():
            base = dequant_rows(packed, scales, graft_rows, inn, x.dtype, signs, H)
            gw = quantize_rows_ste(graft_w.detach().float(), signs) if signs is not None else graft_w
            corr = F.linear(x, (gw - base.float()).to(x.dtype))
            y = y.index_add(-1, graft_rows, corr)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(x, packed, scales, graft_rows, graft_w, signs)
        ctx.inn = inn
        return y

    @staticmethod
    def backward(ctx, g):
        x, packed, scales, graft_rows, graft_w, signs = ctx.saved_tensors
        inn = ctx.inn
        out_rows = packed.shape[0]
        dx = torch.zeros_like(x)
        with torch.no_grad():
            for r0 in range(0, out_rows, CHUNK_ROWS):
                r1 = min(r0 + CHUNK_ROWS, out_rows)
                w = dequant_range(packed, scales, r0, r1, inn, x.dtype, signs, None)
                dx += F.linear(g[..., r0:r1], w.t())
        dgraft = None
        if graft_rows is not None and graft_rows.numel():
            # graft 行的有效权重是 graft_w（不是 base），dX 必须补上这一项
            base = dequant_rows(packed, scales, graft_rows, inn, x.dtype, signs, None)
            dx = dx + torch.matmul(g[..., graft_rows],
                                   (graft_w - base.float()).to(x.dtype))
            dgraft = torch.einsum("...o,...i->oi", g[..., graft_rows], x)
        # apply 有 8 个入参：x, packed, scales, graft_rows, graft_w, bias, signs, H
        return dx, None, None, None, dgraft, None, None, None


# ---------------------------------------------------------------- module
class PackedTernaryLinear(nn.Module):
    """三值打包 Linear。graft_rows 指定的行由 fp16 参数替换并可训练。"""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        assert in_features % 4 == 0 and in_features % QK == 0
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("codes", torch.zeros(out_features, in_features // 4, dtype=torch.uint8))
        self.register_buffer("scales", torch.zeros(out_features, in_features // QK, dtype=torch.float16))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.graft_rows = None
        self.graft_w = None
        self.signs = None
        self.H = None

    # ---- 权重装载
    def load_packed(self, codes: torch.Tensor, scales: torch.Tensor):
        self.codes.copy_(codes)
        self.scales.copy_(scales)

    def set_signs(self, signs: torch.Tensor, H: torch.Tensor):
        self.signs = signs
        self.H = H

    def set_graft(self, rows, values: torch.Tensor | None = None):
        """rows 指定的行嫁接为 fp16 参数（可训练）。"""
        rows = torch.as_tensor(sorted({int(r) for r in rows}), dtype=torch.long,
                               device=self.codes.device)
        if values is None:
            values = dequant_rows(self.codes, self.scales, rows, self.in_features,
                                  torch.float32, self.signs, self.H).to(self.scales.device)
        self.graft_rows = rows
        self.graft_w = nn.Parameter(values.float().to(self.codes.device), requires_grad=True)

    def clear_graft(self):
        self.graft_rows = None
        self.graft_w = None

    # ---- 便捷读取
    def row_values(self, rows) -> torch.Tensor:
        return dequant_rows(self.codes, self.scales, rows, self.in_features, torch.float32,
                            self.signs, self.H)

    @property
    def weight(self):
        """全量展开（仅用于兼容旧 hook / 检查；慢，勿在训练循环中调用）。"""
        return dequant_range(self.codes, self.scales, 0, self.out_features,
                             self.in_features, torch.float32, self.signs, self.H)

    def forward(self, x):
        return PackedLinearFn.apply(x, self.codes, self.scales,
                                    self.graft_rows, self.graft_w, self.bias,
                                    self.signs, self.H)

    def extra_repr(self):
        g = 0 if self.graft_rows is None else self.graft_rows.numel()
        return f"in={self.in_features}, out={self.out_features}, graft={g}, packed=2bit"


class PackedTernaryEmbedding(nn.Module):
    """2-bit 打包的词嵌入（冻结，前向按 token 行反量化）。"""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("codes", torch.zeros(num_embeddings, embedding_dim // 4, dtype=torch.uint8))
        self.register_buffer("scales", torch.zeros(num_embeddings, embedding_dim // QK, dtype=torch.float16))
        self.signs = None
        self.H = None

    def set_signs(self, signs, H):
        self.signs = signs
        self.H = H

    def load_packed(self, codes, scales):
        self.codes.copy_(codes)
        self.scales.copy_(scales)

    def forward(self, ids):
        flat = ids.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        w = dequant_rows(self.codes, self.scales, uniq, self.embedding_dim,
                         torch.float32, self.signs, self.H)
        out = w[inv].to(self.codes.device, dtype=torch.float32)
        return out.reshape(*ids.shape, self.embedding_dim).to(torch.bfloat16)
