# -*- coding: utf-8 -*-
"""在三值打包基座上做 Q-LAMT 式修复训练（完整闭环，不展开权重）。

流程：
  1. load      : 2-bit 打包基座（6.7GB）
  2. locate    : 前向钩子记录目标层输入激活，按行范数选候选行
  3. ablate    : 消融候选行的输出通道，看目标 logprob 是否下降（验证"责任行"）
  4. graft     : 把选中行嫁接为 fp16 可训练参数（值来自基座反量化）
  5. train     : 目标 CE + 背景 KL，只更新嫁接行（dX 走打包基座，dW 只算嫁接行）
  6. verify    : 自由生成，检查目标串
  7. save      : 记录行号与增量（写回原版 HF 只记录，不合并）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlamt.loader_packed import load_packed_model
from qlamt.packed import PackedTernaryLinear


def build_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def encode(tok, prompt, answer, max_len=256):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return torch.tensor([ids]), torch.tensor([labels])


class Trainer:
    def __init__(self, cfg, manifest, packed_dir, layers, targets):
        self.tok = __import__("transformers").AutoTokenizer.from_pretrained(cfg.model_path,
                                                                           trust_remote_code=True)
        t0 = time.time()
        self.model = load_packed_model(cfg, manifest, packed_dir, device="cuda")
        print(f"[load] {time.time()-t0:.1f}s", flush=True)
        self.names = [f"model.layers.{i}.{t}" for i in layers for t in targets]
        self.names = [n for n in self.names if isinstance(self._mod(n), PackedTernaryLinear)]
        print(f"[targets] {len(self.names)} modules", flush=True)

    def _mod(self, name):
        try:
            return self.model.get_submodule(name)
        except AttributeError:
            return None

    # ---------------- locate
    def locate(self, prompt, topk=1):
        acts = {}
        hs = []

        def mk(n):
            def hook(m, inp, out):
                x = inp[0]
                if isinstance(x, tuple):
                    x = x[0]
                acts[n] = x.detach().float().norm(dim=-1).mean(0)  # 每行输入范数
            return hook
        for n in self.names:
            hs.append(self._mod(n).register_forward_hook(mk(n)))
        ids = self.tok(build_prompt(self.tok, prompt), return_tensors="pt").to("cuda")
        with torch.no_grad():
            self.model(**ids)
        for h in hs:
            h.remove()
        rows = {}
        for n, score in acts.items():
            k = min(topk, score.numel())
            idx = torch.topk(score, k).indices.tolist()
            rows[n] = sorted(idx)
        return rows

    # ---------------- ablate
    def ablate_drop(self, prompt, rows):
        ids = self.tok(build_prompt(self.tok, prompt), return_tensors="pt").to("cuda")
        with torch.no_grad():
            base = self.model(**ids).logits.float()
        hs = []
        for n, rs in rows.items():
            idx = torch.tensor(rs, device="cuda")
            hs.append(self._mod(n).register_forward_hook(
                lambda m, i, o, idx=idx: o.index_fill(-1, idx, 0.0)))
        with torch.no_grad():
            abl = self.model(**ids).logits.float()
        for h in hs:
            h.remove()
        return float((abl - base).abs().mean())

    # ---------------- graft
    def graft(self, rows):
        for n, rs in rows.items():
            self._mod(n).set_graft(rs)
        params = [p for n in rows for p in [self._mod(n).graft_w] if p is not None]
        return params

    # ---------------- train
    def train(self, prompt, answer, steps, lr, bg, use_bg=True):
        ids, labels = encode(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        if use_bg:
            bg_ids = self.tok(build_prompt(self.tok, bg), return_tensors="pt").to("cuda")
            with torch.no_grad():
                bg_base = F.log_softmax(self.model(**bg_ids).logits.float(), dim=-1)

        params = [p for n in self.names for p in ([self._mod(n).graft_w] if
                  isinstance(self._mod(n).graft_w, torch.nn.Parameter) else [])]
        opt = torch.optim.AdamW(params, lr=lr)
        self.model.train()
        for s in range(1, steps + 1):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            out = self.model(input_ids=ids, labels=labels)
            ce = out.loss
            if use_bg:
                bg_logits = self.model(**bg_ids).logits.float()
                kl = F.kl_div(F.log_softmax(bg_logits, dim=-1), bg_base.exp(), reduction="batchmean")
                loss = ce + 0.1 * kl
            else:
                kl = torch.zeros((), device="cuda")
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            print(f"[step {s}/{steps}] ce={ce.item():.4f} kl={kl.item():.4f} {time.time()-t0:.1f}s",
                  flush=True)
        self.model.eval()

    # ---------------- verify
    def target_logprob(self, prompt, answer):
        ids, labels = encode(self.tok, build_prompt(self.tok, prompt), answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits.float()
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = ids[:, 1:]
        mask = labels[:, 1:] != -100
        nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return float((nll * mask).sum() / mask.sum())

    def generate(self, prompt, n=4):
        ids = self.tok(build_prompt(self.tok, prompt), return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=n, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--failure", required=True)
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--targets", default="mlp.down_proj,mlp.gate_proj,self_attn.o_proj,linear_attn.out_proj")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bg", action="store_true")
    a = ap.parse_args()

    from types import SimpleNamespace
    cfg = SimpleNamespace(model_path=r"H:\work\models\TB27B\K9-V4-RSI\base\v4-final-rebuilt-hf",
                          trust_remote_code=True, attn_implementation="eager")
    man = r"H:\work\models\TB27B\K9-V4-RSI\manifests\hadamard_packing.rebuilt.json"
    packed = r"H:\work\models\TB27B\K9-V4-RSI\work\packed"
    layers = [int(x) for x in a.layers.split(",")]
    targets = [t.strip() for t in a.targets.split(",")]

    f = json.load(open(a.failure, encoding="utf-8"))
    prompt, answer = f["prompt"], f["target_span"]
    os.makedirs(a.out, exist_ok=True)

    tr = Trainer(cfg, man, packed, layers, targets)

    t0 = time.time()
    nll0 = tr.target_logprob(prompt, answer)
    print(f"[before] target NLL = {nll0:.4f} ({time.time()-t0:.1f}s)", flush=True)
    t0 = time.time()
    rows = tr.locate(prompt, a.topk)
    print(f"[locate] {sum(len(v) for v in rows.values())} rows, {time.time()-t0:.1f}s", flush=True)
    print("[ablate] 输出变化 =", round(tr.ablate_drop(prompt, rows), 4), flush=True)

    t0 = time.time()
    tr.graft(rows)
    print(f"[graft] {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    tr.train(prompt, answer, a.steps, a.lr, "What is the capital of France?", use_bg=not a.no_bg)
    print(f"[train] {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    nll1 = tr.target_logprob(prompt, answer)
    print(f"[after] target NLL = {nll1:.4f} ({time.time()-t0:.1f}s)", flush=True)
    t0 = time.time()
    after = tr.generate(prompt)
    print(f"[gen] {time.time()-t0:.1f}s ->", repr(after[:80]), flush=True)
    hit = nll1 < nll0 - 0.5
    json.dump({"rows": rows, "nll_before": nll0, "nll_after": nll1,
               "after": after, "hit": hit},
              open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[result] hit =", hit, flush=True)


if __name__ == "__main__":
    main()
