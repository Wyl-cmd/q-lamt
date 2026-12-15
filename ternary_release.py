# -*- coding: utf-8 -*-
"""三值化模型的写回与复量化验证工具（Q-LAMT 适配层）。

Q-LAMT 原生面向 NF4：行增量写回 fp16 主账本后重新量化即可生效。
三值化模型（PQ2_0 / PTQ1_0）的权重是 1024 块 Hadamard 折叠 + 128 值三值网格：
行增量必须能让至少一个 trit 翻转，否则写回后会被网格直接抹掉。
本工具做三件事：
  1) flipcheck：比较原始/修改后的 HF 权重，统计折叠+三值化后的 trit 翻转率；
  2) apply：把行编辑（JSON）写回 HF 分片副本；
  3) pack：折叠 -> convert -> fixedgrid_pack（调用既有流水线脚本）。

用法示例：
  python ternary_release.py flipcheck --orig <hf_orig> --new <hf_new> --manifest hadamard_packing.json
  python ternary_release.py apply --base <hf> --edits edits.json --out <hf_out>
  python ternary_release.py pack --hf <hf_folded_input> --manifest ... --template base-PQ2.gguf --out out.gguf
"""
import argparse
import json
import os
import subprocess
import sys

import torch

BLOCK = 1024
QK = 128


def load_manifest(path):
    m = json.load(open(path, encoding="utf-8"))
    signs = {int(k): torch.tensor(v, dtype=torch.float32) for k, v in m["signs"].items()}
    names = set()
    for r in m["tensors"]:
        n = r["name"]
        if n.startswith("model.language_model."):
            n = n.replace("model.language_model.", "model.", 1)
        names.add(n)
    return signs, names


def hadamard(n):
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / (n ** 0.5)


def fold_rows(w, signs):
    """w: [r, in] fp32; 按 1024 块折叠。"""
    r, i = w.shape
    h = hadamard(BLOCK).to(w.device)
    wb = w.reshape(r, i // BLOCK, BLOCK)
    sb = signs[i].to(w.device).reshape(1, -1, BLOCK)
    return ((wb * sb) @ h).reshape(r, i)


def tern_codes(w, qk=QK):
    """折叠空间权重 -> 三值码 (-1/0/1)，按 qk 块 absmax。"""
    r, i = w.shape
    v = w.reshape(r, i // qk, qk)
    d = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    return torch.clamp(torch.round(v / d), -1, 1)


def shard_map(hf_dir):
    idx = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx, encoding="utf-8"))["weight_map"]
        return {k: os.path.join(hf_dir, v) for k, v in wm.items()}
    single = os.path.join(hf_dir, "model.safetensors")
    if os.path.exists(single):
        from safetensors import safe_open
        with safe_open(single, framework="pt") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError("no safetensors found in " + hf_dir)


def read_tensor(path, name):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return f.get_tensor(name)


def flipcheck(orig_dir, new_dir, manifest, only=None):
    signs, folded = load_manifest(manifest)
    om, nm = shard_map(orig_dir), shard_map(new_dir)
    names = sorted(set(om) & set(nm))
    if only:
        names = [n for n in names if n in only]
    report = {"tensors": 0, "rows_compared": 0, "rows_with_flip": 0,
              "elems": 0, "flips": 0, "details": []}
    for name in names:
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        if not name.endswith(".weight") or name not in folded:
            continue
        w0 = read_tensor(om[name], name).float()
        w1 = read_tensor(nm[name], name).float()
        if w0.shape != w1.shape or w0.dim() != 2 or w0.shape[1] % BLOCK:
            continue
        diff = (w0 != w1).any(dim=1)
        rows = torch.nonzero(diff).flatten().tolist()
        if not rows:
            continue
        f0 = fold_rows(w0[rows], signs)
        f1 = fold_rows(w1[rows], signs)
        c0, c1 = tern_codes(f0), tern_codes(f1)
        n_flip = int((c0 != c1).sum())
        rows_flip = int(((c0 != c1).any(dim=1)).sum())
        report["tensors"] += 1
        report["rows_compared"] += len(rows)
        report["rows_with_flip"] += rows_flip
        report["elems"] += c0.numel()
        report["flips"] += n_flip
        if n_flip:
            report["details"].append({"tensor": name, "rows": len(rows),
                                      "rows_with_flip": rows_flip,
                                      "flips": n_flip, "elems": c0.numel()})
    report["ok"] = report["flips"] > 0
    report["note"] = ("有 trit 翻转，写回可在三值网格中保留" if report["ok"]
                      else "没有 trit 翻转：行增量会被三值网格抹掉，必须增大步长/放大增量或改更多行")
    return report


def flipcheck_deltas(base_dir, deltas_path, manifest, scale=1.0):
    """delta 模式：edited_row = base_row + ΔR。直接按行计算 trit 翻转，不复制模型。"""
    signs, folded = load_manifest(manifest)
    edits = json.load(open(deltas_path, encoding="utf-8"))
    smap = shard_map(base_dir)
    rep = {"tensors": 0, "rows": 0, "rows_with_flip": 0, "elems": 0, "flips": 0,
           "details": []}
    for name, rows in edits.items():
        full = name if name.endswith(".weight") else name + ".weight"
        if full not in smap or full not in folded:
            continue
        w = read_tensor(smap[full], full)
        idx = sorted(int(r) for r in rows)
        base = w[idx].float()
        delta = torch.tensor([rows[str(r)] for r in idx], dtype=torch.float32) * float(scale)
        new = base + delta
        f0 = fold_rows(base, signs)
        f1 = fold_rows(new, signs)
        c0, c1 = tern_codes(f0), tern_codes(f1)
        n_flip = int((c0 != c1).sum())
        rf = int(((c0 != c1).any(dim=1)).sum())
        rep["tensors"] += 1
        rep["rows"] += len(idx)
        rep["rows_with_flip"] += rf
        rep["elems"] += c0.numel()
        rep["flips"] += n_flip
        rep["details"].append({"tensor": full, "rows": len(idx), "rows_with_flip": rf,
                               "flips": n_flip, "elems": c0.numel(),
                               "delta_absmax": float(delta.abs().max()),
                               "base_absmax": float(base.abs().max())})
    rep["ok"] = rep["flips"] > 0
    rep["note"] = ("有 trit 翻转，增量可在三值网格中保留" if rep["ok"]
                   else "无 trit 翻转，增量会被网格抹掉")
    return rep


def plan_scales(base_dir, deltas_path, manifest, max_ratio=0.05):
    """为每行选择最小的可翻转 scale，并限制翻转比例 <= max_ratio。
    返回 {tensor: {row: {"scale":..., "flips":..., "ratio":..., "ok":...}}}。"""
    signs, folded = load_manifest(manifest)
    edits = json.load(open(deltas_path, encoding="utf-8"))
    smap = shard_map(base_dir)
    scales = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
    out = {"tensors": {}, "summary": {"rows": 0, "ok_rows": 0, "over_budget": 0}}
    for name, rows in edits.items():
        full = name if name.endswith(".weight") else name + ".weight"
        if full not in smap or full not in folded:
            continue
        w = read_tensor(smap[full], full)
        idx = sorted(int(r) for r in rows)
        base = w[idx].float()
        delta = torch.tensor([rows[str(r)] for r in idx], dtype=torch.float32)
        c0 = tern_codes(fold_rows(base, signs))
        per_row = {}
        for j, r in enumerate(idx):
            budget = max(1, int((c0.numel() // c0.shape[0]) * max_ratio))
            chosen = None
            for sc in scales:
                c1 = tern_codes(fold_rows((base[j:j+1] + sc * delta[j:j+1]), signs))
                flips = int((c0[j:j+1] != c1).sum())
                if flips == 0:
                    continue
                if flips <= budget:
                    chosen = {"scale": sc, "flips": flips, "ratio": flips / (c0.numel() // c0.shape[0]), "ok": True}
                    break
                if chosen is None:
                    chosen = {"scale": sc, "flips": flips, "ratio": flips / (c0.numel() // c0.shape[0]), "ok": False}
            if chosen is None:
                chosen = {"scale": 0.0, "flips": 0, "ratio": 0.0, "ok": False}
            per_row[str(int(r))] = chosen
            out["summary"]["rows"] += 1
            out["summary"]["ok_rows"] += int(chosen["ok"])
            out["summary"]["over_budget"] += int(not chosen["ok"])
        out["tensors"][full] = per_row
    return out


def apply_deltas(base_dir, deltas_path, out_dir, scale=1.0):
    """delta 模式写回：W[row] += scale * ΔR[row]；未改动分片用硬链接。"""
    import shutil
    from safetensors.torch import load_file, save_file
    edits = json.load(open(deltas_path, encoding="utf-8"))
    smap = shard_map(base_dir)
    by_shard = {}
    for name, rows in edits.items():
        full = name if name.endswith(".weight") else name + ".weight"
        if full not in smap:
            continue
        by_shard.setdefault(os.path.basename(smap[full]), {})[full] = rows
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(base_dir):
        src = os.path.join(base_dir, f)
        if os.path.isdir(src):
            continue
        dst = os.path.join(out_dir, f)
        if os.path.exists(dst):
            os.remove(dst)
        if f in by_shard:
            continue
        if f.endswith(".safetensors"):
            try:
                os.link(src, dst)  # NTFS 硬链接，省 100GB
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
    for shard_name, items in by_shard.items():
        src = os.path.join(base_dir, shard_name)
        sd = load_file(src, device="cpu")
        for full, rows in items.items():
            w = sd[full].float()
            for r, vals in rows.items():
                w[int(r)] = w[int(r)] + torch.tensor(vals, dtype=torch.float32) * float(scale)
            sd[full] = w.to(torch.bfloat16)
        save_file(sd, os.path.join(out_dir, shard_name), metadata={"format": "pt"})
        print(f"[apply-deltas] patched {shard_name}: {len(items)} tensors", flush=True)


def apply_edits(base_dir, edits_path, out_dir):
    """edits.json: {"tensor.name": {"row": [values...]}, ...}"""
    import shutil
    from safetensors.torch import load_file, save_file
    edits = json.load(open(edits_path, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(base_dir):
        if not f.endswith(".safetensors"):
            shutil.copy2(os.path.join(base_dir, f), os.path.join(out_dir, f))
    smap = shard_map(base_dir)
    by_shard = {}
    for name, rows in edits.items():
        shard = smap[name]
        by_shard.setdefault(shard, {})[name] = rows
    for shard, items in by_shard.items():
        sd = load_file(shard, device="cpu")
        for name, rows in items.items():
            w = sd[name].float()
            for r, vals in rows.items():
                w[int(r)] = torch.tensor(vals, dtype=torch.float32)
            sd[name] = w.to(torch.bfloat16)
        save_file(sd, os.path.join(out_dir, os.path.basename(shard)),
                  metadata={"format": "pt"})
    print(f"[apply] {len(edits)} tensors -> {out_dir}")


def pack(hf_dir, manifest, template, out_gguf, fold_script, convert_script, pack_script):
    work = os.path.join(os.path.dirname(out_gguf), "_folded")
    env = dict(os.environ)
    for cmd in (
        [sys.executable, fold_script, "--model", hf_dir, "--out", work, "--manifest", manifest],
        [sys.executable, convert_script, work, "--outfile", out_gguf + ".f16.gguf",
         "--outtype", "f16", "--no-mtp"],
        [sys.executable, pack_script, out_gguf + ".f16.gguf", template, out_gguf],
    ):
        print("[pack]", " ".join(cmd[:3]), flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            raise SystemExit(f"pack step failed: {cmd[1]}")
    print("[pack] done", out_gguf)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("flipcheck-deltas")
    d.add_argument("--base", required=True)
    d.add_argument("--deltas", required=True)
    d.add_argument("--scale", type=float, default=1.0)
    d.add_argument("--manifest", required=True)
    d.add_argument("--out", default="")
    f = sub.add_parser("flipcheck")
    f.add_argument("--orig", required=True)
    f.add_argument("--new", required=True)
    f.add_argument("--manifest", required=True)
    f.add_argument("--out", default="")
    ps = sub.add_parser("plan-scales")
    ps.add_argument("--base", required=True)
    ps.add_argument("--deltas", required=True)
    ps.add_argument("--manifest", required=True)
    ps.add_argument("--max-ratio", type=float, default=0.05)
    ps.add_argument("--out", default="")
    ad = sub.add_parser("apply-deltas")
    ad.add_argument("--base", required=True)
    ad.add_argument("--deltas", required=True)
    ad.add_argument("--out", required=True)
    ad.add_argument("--scale", type=float, default=1.0)
    a = sub.add_parser("apply")
    a.add_argument("--base", required=True)
    a.add_argument("--edits", required=True)
    a.add_argument("--out", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--hf", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold-script", required=True)
    p.add_argument("--convert-script", required=True)
    p.add_argument("--pack-script", required=True)
    args = ap.parse_args()

    if args.cmd == "flipcheck-deltas":
        rep = flipcheck_deltas(args.base, args.deltas, args.manifest, getattr(args, "scale", 1.0))
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if args.out:
            json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    if args.cmd == "flipcheck":
        rep = flipcheck(args.orig, args.new, args.manifest)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if args.out:
            json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    elif args.cmd == "plan-scales":
        rep = plan_scales(args.base, args.deltas, args.manifest, args.max_ratio)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if args.out:
            json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    elif args.cmd == "apply-deltas":
        apply_deltas(args.base, args.deltas, args.out, getattr(args, "scale", 1.0))
    elif args.cmd == "apply":
        apply_edits(args.base, args.edits, args.out)
    elif args.cmd == "pack":
        pack(args.hf, args.manifest, args.template, args.out,
             args.fold_script, args.convert_script, args.pack_script)


if __name__ == "__main__":
    main()
