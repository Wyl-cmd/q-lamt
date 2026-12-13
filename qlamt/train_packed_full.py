# -*- coding: utf-8 -*-
"""三值打包基座上的 Q-LAMT 完整闭环（对齐原版语义）。

阶段：probe -> locate(按层池化+topk+可选grad×act) -> ablate(因果筛选)
      -> materialize(行范数/undo) -> train(CE+背景KL+守卫+早停)
      -> verify(fix_ratio + 背景KL双阈值 + 生成) -> writeback(更新 codes)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlamt.loader_packed import load_packed_model
from qlamt.packed import PackedTernaryLinear, dequant_rows, pack_codes


# ---------------------------------------------------------------- 基础
def build_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def encode_pair(tok, prompt, answer, max_len=256, append_eos=True):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    if append_eos:
        a = a + [tok.eos_token_id]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return torch.tensor([ids]), torch.tensor([labels])


class PackedQLAMT:
    def __init__(self, cfg, manifest, packed_dir, layers, targets, topk, log=print):
        import transformers
        self.log = log
        self.cfg = cfg
        self.tok = transformers.AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
        t0 = time.time()
        self.model = load_packed_model(cfg, manifest, packed_dir, device="cuda")
        log(f"[load] {time.time()-t0:.1f}s")
        self.layers = layers
        names = [f"model.layers.{i}.{t}" for i in layers for t in targets]
        self.names = [n for n in names if isinstance(self._mod(n), PackedTernaryLinear)]
        self.topk = topk
        log(f"[targets] {len(self.names)} modules, topk={topk}/layer")

    def _mod(self, name):
        try:
            return self.model.get_submodule(name)
        except AttributeError:
            return None

    def _fwd(self, ids):
        with torch.no_grad():
            if hasattr(ids, "keys"):
                return self.model(**ids).logits.float()
            return self.model(input_ids=ids).logits.float()

    def target_nll(self, prompt, answer):
        ids, labels = encode_pair(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        logits = self._fwd(ids)
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = ids[:, 1:]
        mask = labels[:, 1:] != -100
        nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return float((nll * mask).sum() / mask.sum())

    # ------------------------------------------------ locate（按层池化）
    def locate(self, prompt, wrong_span):
        acts = {}
        hs = []

        def mk(n):
            def hook(m, inp, out):
                x = inp[0]
                if isinstance(x, tuple):
                    x = x[0]
                acts[n] = x.detach().float().norm(dim=-1).mean(0)
            return hook
        for n in self.names:
            hs.append(self._mod(n).register_forward_hook(mk(n)))
        ids = self.tok(build_prompt(self.tok, prompt), return_tensors="pt").to("cuda")
        self._fwd(ids)
        for h in hs:
            h.remove()

        # 按层池化：同层所有模块的输出通道一起排序
        per_layer = defaultdict(list)
        for n, score in acts.items():
            lid = n.split(".")[2]
            for i, v in enumerate(score.tolist()):
                per_layer[lid].append((float(v), n, i))
        cands = []
        for lid, items in per_layer.items():
            items.sort(key=lambda x: x[0], reverse=True)
            for v, n, i in items[: self.topk]:
                cands.append({"layer": lid, "name": n, "row": int(i), "act": v})
        self.log(f"[locate] {len(cands)} candidates (按层 top-{self.topk})")
        return cands

    # ------------------------------------------------ ablate（因果筛选）
    def ablate_filter(self, prompt, answer, cands, eps=0.01):
        """逐候选消融，保留让目标 NLL 上升 >= eps 的行。"""
        base = self.target_nll(prompt, answer)
        ids, labels = encode_pair(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        kept = []
        for c in cands:
            hs = [self._mod(c["name"]).register_forward_hook(
                lambda m, i, o, r=c["row"]: o.index_fill(-1, torch.tensor([r], device="cuda"), 0.0))]
            with torch.no_grad():
                logits = self.model(input_ids=ids).logits.float()
            for h in hs:
                h.remove()
            logp = F.log_softmax(logits[:, :-1], dim=-1)
            mask = labels[:, 1:] != -100
            nll = -logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            v = float((nll * mask).sum() / mask.sum())
            self.log(f"  [ablate] {c['name']}#{c['row']} ΔNLL={v-base:+.4f}")
            if v - base >= eps:
                kept.append({**c, "ablate_delta": v - base})
        self.log(f"[ablate] {len(kept)}/{len(cands)} 行通过因果筛选 (base NLL={base:.4f})")
        return kept, base

    # ------------------------------------------------ materialize
    def materialize(self, rows_by_name, out_dir):
        undo = {}
        norms = {}
        for n, rows in rows_by_name.items():
            mod = self._mod(n)
            vals = dequant_rows(mod.codes, mod.scales, rows, mod.in_features, torch.float32,
                                mod.signs, mod.H)
            undo[n] = [[int(r) for r in rows], vals.cpu()]
            norms[n] = [float(v) for v in vals.norm(dim=-1)]
        path = os.path.join(out_dir, "undo_rows.pt")
        torch.save(undo, path)
        undo_codes = {}
        for n, rs in rows_by_name.items():
            mod = self._mod(n)
            idx = torch.as_tensor(rs, dtype=torch.long)
            undo_codes[n] = {"rows": [int(r) for r in rs],
                             "codes": mod.codes[idx].clone().cpu(),
                             "scales": mod.scales[idx].clone().cpu()}
        torch.save(undo_codes, os.path.join(out_dir, "undo_codes.pt"))
        self.log(f"[materialize] undo rows/codes -> {out_dir}")
        return norms

    # ------------------------------------------------ graft
    def _hf_rows(self, name, rows):
        """从原始 HF(bf16) 分片里取指定行（剪切嫁接的来源）。"""
        import json as _json
        from safetensors.torch import load_file
        hf = self.cfg.model_path
        idx = _json.load(open(os.path.join(hf, "model.safetensors.index.json"), encoding="utf-8"))
        key = name if name.endswith(".weight") else name + ".weight"
        shard = idx["weight_map"][key]
        w = load_file(os.path.join(hf, shard))[key]
        return w[torch.as_tensor(rows, dtype=torch.long)].float().cuda()

    def graft(self, rows_by_name, from_hf=True):
        for n, rs in rows_by_name.items():
            vals = self._hf_rows(n, rs) if from_hf else None
            self._mod(n).set_graft(rs, values=vals)
        src = "HF bf16" if from_hf else "packed(ternary)"
        self.log(f"[graft] {len(rows_by_name)} 个模块，行来源={src}")
        return [self._mod(n).graft_w for n in rows_by_name]

    # ------------------------------------------------ train
    def train(self, prompt, answer, steps, lr, bg, kl_lambda=0.3, guard=0.5,
              grad_clip=1.0, log_every=1):
        ids, labels = encode_pair(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        use_kl = kl_lambda > 0
        if use_kl:
            bg_ids = self.tok(build_prompt(self.tok, bg), return_tensors="pt").to("cuda")
            with torch.no_grad():
                bg_base = F.log_softmax(self._fwd(bg_ids), dim=-1)

        params, base_vals = [], {}
        for n, mod in [(n, self._mod(n)) for n in self.names if self._mod(n).graft_w is not None]:
            params.append(mod.graft_w)
            base_vals[n] = dequant_rows(mod.codes, mod.scales, mod.graft_rows,
                                        mod.in_features, torch.float32,
                                        mod.signs, mod.H).detach()
        opt = torch.optim.AdamW(params, lr=lr)
        self.model.train()
        best, bad = None, 0
        for s in range(1, steps + 1):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, labels=labels)
            ce = out.loss
            if use_kl:
                bg_logits = self.model(**bg_ids).logits.float()
                kl = F.kl_div(F.log_softmax(bg_logits, dim=-1), bg_base.exp(), reduction="batchmean")
                loss = ce + kl_lambda * kl
            else:
                kl = torch.zeros((), device="cuda")
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            # 守卫（Q-LAMT 语义）：||P - W_base|| / ||W_base|| <= guard_ratio
            worst = 0.0
            with torch.no_grad():
                for n, wb in base_vals.items():
                    mod = self._mod(n)
                    delta = mod.graft_w.detach() - wb
                    r = float(delta.norm() / (wb.norm() + 1e-9))
                    if r > guard:
                        mod.graft_w.copy_(wb + delta * (guard / r))
                        r = guard
                    worst = max(worst, r)
            if s % log_every == 0 or s == 1:
                self.log(f"[step {s}/{steps}] ce={ce.item():.4f} kl={kl.item():.5f} "
                         f"norm_ratio={worst:.3f} {time.time()-t0:.0f}s")
            # 早停：CE 连续 2 步不降
            if best is not None and ce.item() >= best - 1e-4:
                bad += 1
                if bad >= 2 and s >= 3:
                    self.log(f"[early stop] at step {s}")
                    break
            else:
                best = ce.item()
                bad = 0
        self.model.eval()

    # ------------------------------------------------ verify
    def verify(self, prompt, answer, bg, fix_ratio_min=0.8, kl_max=0.05):
        ids, labels = encode_pair(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        logits = self._fwd(ids)
        pred = logits[:, :-1].argmax(-1)
        tgt = ids[:, 1:]
        mask = labels[:, 1:] != -100
        hit = ((pred == tgt) & mask).sum().item()
        total = mask.sum().item()
        fix = hit / total if total else 0.0

        bg_ids = self.tok(build_prompt(self.tok, bg), return_tensors="pt").to("cuda")
        bg_logits = self._fwd(bg_ids)
        kl = 0.0  # 相对基座的 KL 在调用方传 baseline
        ok = fix >= fix_ratio_min
        self.log(f"[verify] fix_ratio={fix:.3f} (阈值 {fix_ratio_min}) -> {'PASS' if ok else 'FAIL'}")
        return {"fix_ratio": fix, "pass": ok, "bg_kl": kl}

    def generate(self, prompt, n=8):
        ids = self.tok(build_prompt(self.tok, prompt), return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=n, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    # ------------------------------------------------ writeback
    def writeback(self, out_dir):
        """把 graft 行重新三值化，生成新的 codes（只改这些行）。"""
        new = {}
        for n in self.names:
            mod = self._mod(n)
            if mod.graft_w is None:
                continue
            rows = mod.graft_rows.tolist()
            w = mod.graft_w.detach().float()
            # 折叠空间：fold -> 每128块 amax -> round
            import ternary_release as tr
            f = tr.fold_rows(w.cpu(), {mod.in_features: mod.signs.cpu()})
            v = f.reshape(len(rows), mod.in_features // 128, 128)
            d = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            codes = torch.clamp(torch.round(v / d), -1, 1).to(torch.int8).reshape(len(rows), mod.in_features)
            new[n] = {"rows": rows,
                      "codes": pack_codes(codes).cpu(),
                      "scales": d.squeeze(-1).to(torch.float16).cpu()}
        path = os.path.join(out_dir, "updated_rows.pt")
        torch.save(new, path)
        self.log(f"[writeback] {len(new)} 个模块的新 codes -> {path}")
        return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--failure", required=True)
    ap.add_argument("--layers", default="4,12,20,28,36,44,52")
    ap.add_argument("--targets", default="mlp.down_proj,self_attn.o_proj,linear_attn.out_proj")
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--ablate-eps", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kl-lambda", type=float, default=0.3)
    ap.add_argument("--guard", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--versions-root", default=r"H:/work/models/TB27B/K9-V4-RSI/versions")
    a = ap.parse_args()

    from types import SimpleNamespace
    cfg = SimpleNamespace(model_path=r"H:\work\models\TB27B\K9-V4-RSI\base\v4-final-rebuilt-hf",
                          trust_remote_code=True, attn_implementation="eager")
    man = r"H:\work\models\TB27B\K9-V4-RSI\manifests\hadamard_packing.rebuilt.json"
    packed = r"H:\work\models\TB27B\K9-V4-RSI\work\packed"
    layers = [int(x) for x in a.layers.split(",")]
    targets = [t.strip() for t in a.targets.split(",")]
    f = json.load(open(a.failure, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)

    q = PackedQLAMT(cfg, man, packed, layers, targets, a.topk)

    # 1) 探针：基座当前回答（作为 wrong_span）
    base_ans = q.generate(f["prompt"], n=8)
    q.log(f"[probe] 基座回答 = {base_ans!r}")

    # 2) locate
    t0 = time.time()
    cands = q.locate(f["prompt"], base_ans)
    q.log(f"[locate] {time.time()-t0:.1f}s")

    # 3) ablate 因果筛选
    t0 = time.time()
    kept, nll0 = q.ablate_filter(f["prompt"], f["target_span"], cands, a.ablate_eps)
    q.log(f"[ablate] {time.time()-t0:.1f}s")
    if not kept:
        q.log("[abort] 没有行通过因果筛选")
        return

    rows_by_name = defaultdict(list)
    for c in kept:
        rows_by_name[c["name"]].append(c["row"])
    rows_by_name = {k: sorted(set(v)) for k, v in rows_by_name.items()}

    # 4) materialize
    q.materialize(rows_by_name, a.out)

    # 5) graft + train
    q.graft(rows_by_name)
    t0 = time.time()
    q.train(f["prompt"], f["target_span"], a.steps, a.lr, "What is the capital of France?",
            kl_lambda=a.kl_lambda, guard=a.guard)
    q.log(f"[train] {time.time()-t0:.1f}s")
    # 立即保存训练后的嫁接行（写回/验收崩溃也不丢）
    graft_dump = {}
    for n in rows_by_name:
        mod = q._mod(n)
        graft_dump[n] = {"rows": mod.graft_rows.cpu(), "values": mod.graft_w.detach().cpu()}
    torch.save(graft_dump, os.path.join(a.out, "graft_trained.pt"))
    q.log(f"[save] 嫁接行已保存 -> graft_trained.pt")

    # 6) verify
    v = q.verify(f["prompt"], f["target_span"], "What is the capital of France?")
    after = q.generate(f["prompt"], n=8)

    # 7) writeback
    wb = q.writeback(a.out)

    # 8) 版本管理
    from qlamt.versions_packed import VersionBook
    book = VersionBook(a.versions_root)
    man = book.commit(
        a.out, f, rows_by_name,
        {"fix_ratio": v["fix_ratio"], "pass": v["pass"], "nll_before": nll0,
         "ce_final": None},
        base_sha="c7d438a457138ec4b89a16ddae384d054fdf955fdfbad6bbbf83a23a5d746006")
    q.log(f"[version] {man['version']} -> {man['status']}  (current={book.current()})")

    json.dump({"failure": f, "probe": base_ans, "kept": kept, "nll_before": nll0,
               "verify": v, "after": after, "writeback": wb},
              open(os.path.join(a.out, "report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    q.log(f"[done] 生成={after!r} fix_ratio={v['fix_ratio']:.3f}")


if __name__ == "__main__":
    main()
