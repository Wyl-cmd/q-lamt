# -*- coding: utf-8 -*-
"""把 updated_rows.pt 的新 codes 写进 PQ2_0 GGUF（按行补丁）。

PQ2_0 块布局（34B）：[d_fp16 2B | 32B 2-bit 码]，每块 128 个值。
块索引 = row * (in/128) + block。

支持的张量（HF 名 -> GGUF 名，行序一致）：
  mlp.{down,gate,up}_proj -> ffn_{down,gate,up}
  self_attn.{q,k,v,o}_proj -> attn_{q,k,v,output}
  linear_attn.out_proj -> ssm_out
（linear_attn.in_proj_qkv/in_proj_z 在转换时做过行置换，跳过以保证安全）
"""
from __future__ import annotations

import json
import os
import shutil
import struct

import numpy as np
import torch

MAP = {
    "mlp.down_proj": "ffn_down",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.out_proj": "ssm_out",
}
QK = 128
BLK = 34


class R:
    def __init__(self, f): self.f = f
    def u32(self): return struct.unpack("<I", self.f.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.f.read(8))[0]
    def s(self):
        n = self.u64(); return self.f.read(n).decode("utf-8", "replace")
    def skip(self, t):
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if t in sz: self.f.read(sz[t])
        elif t == 8: self.s()
        elif t == 9:
            et = self.u32(); n = self.u64()
            for _ in range(n): self.skip(et)
        else: raise ValueError(t)


def read_infos(path):
    """返回 {gguf_name: (dims, type, data_offset)} 与数据段起点。"""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4)  # version
    r = R(f)
    n_t = r.u64(); n_kv = r.u64()
    for _ in range(n_kv):
        r.s(); r.skip(r.u32())
    rows = []
    for _ in range(n_t):
        name = r.s(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
        tt = r.u32(); off = r.u64()
        rows.append((name, dims, tt, off))
    pos = f.tell()
    data_start = (pos + 31) // 32 * 32
    f.close()
    return {n: (d, t, o, data_start) for n, d, t, o in rows}


def hf_to_gguf(name: str) -> str | None:
    """"model.layers.4.mlp.down_proj.weight" -> "blk.4.ffn_down.weight" """
    if name.endswith(".weight"):
        name = name[:-len(".weight")]
    parts = name.split(".")
    if len(parts) < 5 or parts[0] != "model" or parts[1] != "layers":
        return None
    layer = parts[2]
    suffix = ".".join(parts[3:])
    gg = MAP.get(suffix)
    if gg is None:
        return None
    return f"blk.{layer}.{gg}.weight"


def patch(gguf_in: str, gguf_out: str, updated_path: str, dry_run=False):
    upd = torch.load(updated_path, weights_only=False)
    infos = read_infos(gguf_in)
    if not dry_run:
        shutil.copy2(gguf_in, gguf_out)
        os.chmod(gguf_out, 0o666)   # 归档源可能只读，副本要可写
    f = open(gguf_out, "r+b") if not dry_run else None
    stats = {"patched": 0, "skipped": [], "blocks": 0}
    for hf_name, rec in upd.items():
        gname = hf_to_gguf(hf_name)
        if gname is None or gname not in infos:
            stats["skipped"].append(hf_name)
            continue
        dims, tt, off, data_start = infos[gname]
        if tt != 142:
            stats["skipped"].append(f"{hf_name} (type={tt})")
            continue
        n_in = int(dims[0])
        nb = n_in // QK
        codes = rec["codes"]          # (rows, in/4) uint8
        scales = rec["scales"]        # (rows, in/128) fp16
        for i, row in enumerate(rec["rows"]):
            base = data_start + off + int(row) * nb * BLK
            for b in range(nb):
                d = scales[i, b].numpy().astype(np.float16)
                qs = codes[i, b * 32:(b + 1) * 32].numpy().astype(np.uint8)
                if not dry_run:
                    f.seek(base + b * BLK)
                    f.write(d.tobytes())
                    f.write(qs.tobytes())
                stats["blocks"] += 1
        stats["patched"] += 1
    if f:
        f.close()
    return stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--updated", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    st = patch(a.gguf, a.out, a.updated, a.dry_run)
    print(json.dumps(st, ensure_ascii=False, indent=1))
