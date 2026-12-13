# -*- coding: utf-8 -*-
"""ctypes 绑定：pq2.dll（2-bit 解包 + 逆 Hadamard）。"""
from __future__ import annotations

import ctypes
import os

import torch

_LIB = None
PATH = os.path.join(os.path.dirname(__file__), "csrc", "build", "pq2.dll")


def lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(PATH)
        _LIB.pq2_dequant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _LIB.pq2_dequant.restype = None
    return _LIB


def dequant_cuda(packed: torch.Tensor, signs: torch.Tensor, inn: int,
                 out_dtype=torch.float32, scales: torch.Tensor | None = None) -> torch.Tensor:
    """packed uint8 (rows, inn/4) + signs (inn,) -> (rows, inn) 展开权重。"""
    assert packed.is_cuda and packed.dtype == torch.uint8 and packed.is_contiguous()
    rows = packed.shape[0]
    out = torch.empty((rows, inn), dtype=torch.float32, device=packed.device)
    assert scales is not None and scales.dtype == torch.float16
    lib().pq2_dequant(ctypes.c_void_p(packed.data_ptr()),
                      ctypes.c_void_p(signs.data_ptr()),
                      ctypes.c_void_p(scales.data_ptr()),
                      ctypes.c_void_p(out.data_ptr()),
                      rows, inn)
    return out.to(out_dtype) if out_dtype != torch.float32 else out
