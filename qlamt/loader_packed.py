# -*- coding: utf-8 -*-
"""用 2-bit 打包权重构建 HF 模型（不展开 dense 权重）。

流程：
1. init_empty_weights 下 from_config 建空模型
2. 把 manifest 里的折叠 Linear 换成 PackedTernaryLinear
3. 其余张量（embed/norm/lm_head 等）从原 HF 分片按需装载
"""
from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .packed import PackedTernaryLinear, PackedTernaryEmbedding


def _shard_index(hf_dir: str) -> dict[str, str]:
    idx = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        return json.load(open(idx, encoding="utf-8"))["weight_map"]
    return {}


def _set_module(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, leaf, new)


def load_packed_model(cfg, manifest_path: str, packed_dir: str,
                      device: str = "cuda", dtype=torch.bfloat16,
                      log=print, exclude: set[str] | None = None) -> nn.Module:
    """返回一个 base=2bit 打包、非折叠张量为 dtype 的模型。"""
    from transformers import AutoModelForCausalLM

    hf_dir = cfg.model_path
    signs, folded = _load_manifest(manifest_path)
    wm = _shard_index(hf_dir)
    if not wm:
        raise RuntimeError("需要 model.safetensors.index.json")

    log("[packed] 载入原模型（一次性，随后替换并释放 dense 权重）")
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=dtype, low_cpu_mem_usage=True,
        trust_remote_code=getattr(cfg, "trust_remote_code", True),
        attn_implementation=getattr(cfg, "attn_implementation", "eager"))

    # 1) 替换折叠 Linear
    packed_shards = {f: load_file(os.path.join(packed_dir, f)) for f in sorted(os.listdir(packed_dir))
                     if f.endswith(".safetensors")}
    n_rep = 0
    excluded = exclude or set()
    for name in sorted(folded):
        if name not in wm or not name.endswith(".weight"):
            continue
        if name in excluded:
            continue
        key = name[:-len(".weight")]
        mod = None
        try:
            mod = model.get_submodule(key)
        except AttributeError:
            continue
        if not isinstance(mod, nn.Linear):
            continue
        shard = os.path.basename(wm[name])
        sd = packed_shards.get(shard)
        if sd is None:
            # 找到包含该 tensor 的 packed 分片
            for f, d in packed_shards.items():
                if name + ".codes" in d:
                    sd = d
                    break
        if sd is None or name + ".codes" not in sd:
            log(f"[warn] {name} 未找到 packed 数据")
            continue
        new = PackedTernaryLinear(mod.in_features, mod.out_features,
                                  bias=mod.bias is not None).to(device)
        new.load_packed(sd[name + ".codes"].to(device), sd[name + ".scales"].to(device))
        _sg = signs.get(mod.in_features)
        if _sg is not None:
            new.set_signs(_sg.to(device), None)
        if mod.bias is not None:
            new.bias.data.copy_(mod.bias.data.to(device))
        _set_module(model, key, new)
        n_rep += 1
    log(f"[packed] 替换 {n_rep} 个 Linear 为 2-bit")

    # embedding 也打包（token_embd 在 GGUF 里同样是 PQ2）
    emb_name = "model.embed_tokens.weight"
    try:
        emb_mod = model.get_submodule("model.embed_tokens")
        if isinstance(emb_mod, nn.Embedding):
            sd = None
            for d in packed_shards.values():
                if emb_name + ".codes" in d:
                    sd = d
                    break
            if sd is not None:
                new_emb = PackedTernaryEmbedding(emb_mod.num_embeddings, emb_mod.embedding_dim).to(device)
                new_emb.load_packed(sd[emb_name + ".codes"].to(device), sd[emb_name + ".scales"].to(device))
                _sg = signs.get(emb_mod.embedding_dim)
                if _sg is not None:
                    new_emb.set_signs(_sg.to(device), None)
                _set_module(model, "model.embed_tokens", new_emb)
                log("[packed] embedding 也替换为 2-bit")
    except AttributeError:
        pass

    if getattr(cfg, "grad_checkpoint", False):
        try:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            log("[packed] gradient checkpointing 已启用（use_cache=False）")
        except Exception as e:
            log(f"[warn] gradient checkpointing 启用失败: {e}")

    # 基座全部冻结：只有 set_graft() 新建的 graft_w 需要梯度。
    # 否则 lm_head(1.5GB bf16) 等会每步产生无用梯度，白白吃掉 1.5GB+ 显存。
    n_frozen = 0
    for p in model.parameters():
        if p.requires_grad:
            p.requires_grad_(False)
            n_frozen += 1
    log(f"[packed] 冻结 {n_frozen} 个基座参数（只训练 graft 行）")

    model.eval()
    model.to(device) if device != "cpu" else None
    return model


def _H():
    import ternary_release as _tr
    return _tr.hadamard(1024)


def _load_manifest(path: str):
    import sys
    sys.path.insert(0, r"H:\work\models\q-lamt-ternary")
    import ternary_release as tr
    return tr.load_manifest(path)
