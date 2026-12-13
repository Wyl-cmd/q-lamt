# -*- coding: utf-8 -*-
"""三值基座的版本管理：版本目录 / manifest / current 指针 / 回滚。

版本目录结构：
  versions/
    v1/
      manifest.json     基座 sha、failure、rows、指标、状态、父版本
      graft_trained.pt  训练后的 fp16 行
      updated_rows.pt   写回的新 codes
      undo_codes.pt     改动前的原始 codes（用于回滚）
    current.json        {"version": "v1"}
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

import torch


def _sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class VersionBook:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    # ---------------- 内部
    def _ids(self):
        out = []
        for d in os.listdir(self.root):
            if d.startswith("v") and d[1:].isdigit():
                out.append(int(d[1:]))
        return sorted(out)

    def next_id(self):
        ids = self._ids()
        return f"v{(ids[-1] + 1) if ids else 1}"

    def _current_path(self):
        return os.path.join(self.root, "current.json")

    # ---------------- 提交
    def commit(self, out_dir: str, failure: dict, rows: dict, metrics: dict,
               base_sha: str | None = None, parent: str | None = None,
               artifacts=("graft_trained.pt", "updated_rows.pt", "undo_codes.pt")) -> dict:
        vid = self.next_id()
        vdir = os.path.join(self.root, vid)
        os.makedirs(vdir, exist_ok=False)
        passed = bool(metrics.get("pass"))
        status = "accepted" if passed else "rejected"

        manifest = {
            "version": vid,
            "parent": parent or (self.current() or {}).get("version"),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "failure": failure,
            "rows": {k: [int(r) for r in v] for k, v in rows.items()},
            "metrics": metrics,
            "status": status,
            "base_sha256": base_sha,
            "artifacts": [],
        }
        for a in artifacts:
            src = os.path.join(out_dir, a)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(vdir, a))
                manifest["artifacts"].append({"name": a, "sha256": _sha256_file(src)})
        json.dump(manifest, open(os.path.join(vdir, "manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        if passed:
            json.dump({"version": vid, "updated": manifest["created"]},
                      open(self._current_path(), "w", encoding="utf-8"))
        return manifest

    # ---------------- 基座登记（初始化/手动回滚后校正 current 指针）
    def register_base(self, packed_dir: str, hf_index_json: str, note: str = "") -> dict:
        vdir = os.path.join(self.root, "v0")
        os.makedirs(vdir, exist_ok=True)
        idx = json.load(open(hf_index_json, encoding="utf-8"))
        shards = sorted(set(os.path.basename(p) for p in idx["weight_map"].values()))
        manifest = {
            "version": "v0",
            "parent": None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "failure": None,
            "rows": {},
            "metrics": {},
            "status": "base",
            "note": note,
            "packed_dir": packed_dir,
            "packed_shards": shards,
            "artifacts": [],
        }
        json.dump(manifest, open(os.path.join(vdir, "manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        json.dump({"version": "v0", "updated": manifest["created"]},
                  open(self._current_path(), "w", encoding="utf-8"))
        return manifest

    # ---------------- 查询
    def list(self):
        out = []
        for i in self._ids():
            p = os.path.join(self.root, f"v{i}", "manifest.json")
            if os.path.exists(p):
                out.append(json.load(open(p, encoding="utf-8")))
        return out

    def current(self):
        p = self._current_path()
        if not os.path.exists(p):
            return None
        return json.load(open(p, encoding="utf-8"))

    # ---------------- 回滚（把 undo_codes 写回 packed 分片）
    def rollback(self, version: str, packed_dir: str, hf_index_json: str) -> int:
        vdir = os.path.join(self.root, version)
        undo = torch.load(os.path.join(vdir, "undo_codes.pt"), weights_only=False)
        wm = json.load(open(hf_index_json, encoding="utf-8"))["weight_map"]
        by_shard = {}
        for name, rec in undo.items():
            shard = os.path.basename(wm[name + ".weight"])
            by_shard.setdefault(shard, []).append((name, rec))
        from safetensors.torch import load_file, save_file
        n = 0
        for shard, items in by_shard.items():
            path = os.path.join(packed_dir, shard)
            sd = load_file(path)
            for name, rec in items:
                key = name if name.endswith(".weight") else name + ".weight"
                rows = rec["rows"]
                sd[key + ".codes"][rows] = rec["codes"]
                sd[key + ".scales"][rows] = rec["scales"]
                n += 1
            save_file(sd, path)
        return n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="三值基座版本管理")
    ap.add_argument("--root", default=r"H:/work/models/TB27B/K9-V4-RSI/versions")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    sub.add_parser("current")
    bs = sub.add_parser("base")
    bs.add_argument("--note", default="")
    rb = sub.add_parser("rollback")
    rb.add_argument("--version", required=True)
    rb.add_argument("--packed", default=r"H:/work/models/TB27B/K9-V4-RSI/work/packed")
    rb.add_argument("--index", default=r"H:/work/models/TB27B/K9-V4-RSI/base/v4-final-rebuilt-hf/model.safetensors.index.json")
    a = ap.parse_args()
    book = VersionBook(a.root)
    if a.cmd == "list":
        for m in book.list():
            print(f"{m['version']:>4} {m['status']:<9} fix={m['metrics'].get('fix_ratio')} "
                  f"rows={sum(len(v) for v in m['rows'].values())} {m['created']}")
    elif a.cmd == "current":
        print(book.current())
    elif a.cmd == "base":
        m = book.register_base(a.packed, a.index, a.note)
        print("registered %s (%d shards)" % (m["version"], len(m["packed_shards"])))
    elif a.cmd == "rollback":
        n = book.rollback(a.version, a.packed, a.index)
        print(f"rolled back {n} modules to {a.version}")
    else:
        ap.print_help()
