# -*- coding: utf-8 -*-
"""三值基座 Q-LAMT 完整流水线（全参数化）。

阶段：probe → locate(输出通道激活 + grad×act) → ablate(因果筛选, min/max rows)
      → materialize(undo rows/codes) → graft(HF bf16 行) → train(CE + KL/every + 守卫 + 早停)
      → verify(fix_ratio + 背景 KL) → writeback(新 codes) → version commit
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

try:  # Windows 控制台默认 GBK：日志里出现 ⚠ 等字符会抛 UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlamt.loader_packed import load_packed_model
from qlamt.packed import PackedTernaryLinear, dequant_rows, pack_codes
from qlamt.packed_config import PackedConfig
from qlamt.versions_packed import VersionBook


class PackedQLAMT:
    def __init__(self, cfg: PackedConfig, log=None):
        import transformers
        self.cfg = cfg
        self.log = log or (lambda m: print(m, flush=True))
        self.cur_tools = None
        self.cur_system = None
        self.cur_ctx = None    # 多轮轨迹：预先渲染好的上下文（设置后覆盖 _prompt）
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.tok = transformers.AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
        t0 = time.time()
        self.model = load_packed_model(cfg, cfg.manifest_path, cfg.packed_dir, device="cuda")
        self.log(f"[load] {time.time()-t0:.1f}s")
        names = [f"model.layers.{i}.{t}" for i in cfg.layers for t in cfg.targets]
        self.names = [n for n in names if isinstance(self._mod(n), PackedTernaryLinear)]
        self.log(f"[targets] {len(self.names)} modules")

    # ------------------------------------------------------------ 基础
    def _mod(self, name):
        try:
            return self.model.get_submodule(name)
        except AttributeError:
            return None

    def _prompt(self, text):
        if getattr(self, "cur_ctx", None) is not None:
            return self.cur_ctx
        msgs = []
        sysm = getattr(self, "cur_system", None)
        if sysm:
            msgs.append({"role": "system", "content": sysm})
        msgs.append({"role": "user", "content": text})
        kw = {}
        tools = getattr(self, "cur_tools", None)
        if tools:
            kw["tools"] = tools
        return self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False, **kw)

    # ---- 多轮轨迹：上下文与目标都由 chat template 渲染，保证与部署格式逐字一致
    @staticmethod
    def _norm_msgs(messages):
        """模板要求 tool_calls.function.arguments 是字典；llama-server 返回的是 JSON 字符串。"""
        out = []
        for m in messages:
            m = dict(m)
            tcs = m.get("tool_calls")
            if tcs:
                nt = []
                for tc in tcs:
                    tc = dict(tc)
                    fn = dict(tc.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except Exception:
                            fn["arguments"] = {}
                    tc["function"] = fn
                    nt.append(tc)
                m["tool_calls"] = nt
            out.append(m)
        return out

    def conv_ctx(self, messages, k):
        """messages[:k] 渲染成带生成提示的上下文。"""
        kw = {}
        if getattr(self, "cur_tools", None):
            kw["tools"] = self.cur_tools
        return self.tok.apply_chat_template(self._norm_msgs(messages[:k]), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False, **kw)

    def _trim_msgs(self, messages, k):
        """轨迹上下文过长时，丢掉最早的 (assistant, tool) 轮，保留 system/user 与最近的轮次。

        cfg.ctx_budget=0 表示不裁剪。12GB 卡上 max_seq_len 约 1200，长轨迹必须裁。
        """
        budget = int(getattr(self.cfg, "ctx_budget", 0) or 0)
        if budget <= 0 or k <= 3:
            return messages[:k]

        def ntok(ms):
            return len(self.tok(self.conv_ctx(ms, len(ms)), add_special_tokens=False)["input_ids"])

        cur = list(messages[:k])
        if ntok(cur) <= budget:
            return cur
        start = 2
        while start + 2 < k:
            start += 2
            if messages[start].get("role") != "assistant":
                continue
            cur = [messages[0], messages[1]] + list(messages[start:k])
            if ntok(cur) <= budget:
                break
        return cur

    def conv_target(self, messages, k):
        """第 k 条 assistant 消息的渲染文本（含 tool_call XML，不含 <|im_end|>）。"""
        kw = {}
        if getattr(self, "cur_tools", None):
            kw["tools"] = self.cur_tools
        ctx = self.conv_ctx(messages, k)
        full = self.tok.apply_chat_template(self._norm_msgs(messages[:k + 1]), tokenize=False,
                                            add_generation_prompt=False, enable_thinking=False, **kw)
        if not full.startswith(ctx):
            raise ValueError("模板渲染的上下文与全文不一致")
        return full[len(ctx):].replace("<|im_end|>", "").rstrip()

    def _encode(self, prompt, answer, append_eos=None):
        append_eos = self.cfg.append_eos if append_eos is None else append_eos
        p = self.tok(self._prompt(prompt), add_special_tokens=False)["input_ids"]
        a = self.tok(answer, add_special_tokens=False)["input_ids"]
        if append_eos:
            a = a + [self.tok.eos_token_id]
        ml = self.cfg.max_seq_len
        ids = (p + a)[:ml]
        labels = ([-100] * len(p) + a)[:ml]
        if all(x == -100 for x in labels):
            raise ValueError(f"answer 被 max_seq_len={ml} 截断（prompt 太长），无监督 token")
        return torch.tensor([ids]), torch.tensor([labels])

    def _encode_batch(self, prompts, answer):
        """把 prompt+paraphrases 批量编码，返回 (input_ids, labels, attention_mask)。"""
        texts = [self._prompt(p) for p in prompts]
        enc = self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        a = self.tok(answer, add_special_tokens=False)["input_ids"]
        if self.cfg.append_eos:
            a = a + [self.tok.eos_token_id]
        ml = self.cfg.max_seq_len
        ids_list, lab_list, mask_list = [], [], []
        for row in enc["input_ids"]:
            p = row.tolist()
            ids = (p + a)[:ml]
            labels = ([-100] * len(p) + a)[:ml]
            mask = [1] * len(ids)
            ids_list.append(ids); lab_list.append(labels); mask_list.append(mask)
        L = max(len(x) for x in ids_list)
        pad = self.tok.pad_token_id or 0
        ids = torch.tensor([x + [pad] * (L - len(x)) for x in ids_list])
        labels = torch.tensor([x + [-100] * (L - len(x)) for x in lab_list])
        mask = torch.tensor([x + [0] * (L - len(x)) for x in mask_list])
        return ids, labels, mask

    def _fwd(self, ids):
        with torch.no_grad():
            return (self.model(**ids) if hasattr(ids, "keys") else self.model(input_ids=ids)).logits.float()

    def target_nll(self, ids, labels):
        logits = self._fwd(ids)
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        mask = labels[:, 1:] != -100
        nll = -logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return float((nll * mask).sum() / mask.sum())

    def generate(self, prompt, n=None):
        n = n or self.cfg.max_new_tokens
        ids = self.tok(self._prompt(prompt), return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=n, do_sample=False, use_cache=True)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    # ------------------------------------------------------------ locate
    def locate(self, prompt, answer=""):
        """按**输出通道激活幅度**评分（按层池化）+ 可选 grad×act 精排。"""
        scores, grads = {}, {}
        hs = []

        def mk(n):
            def hook(m, inp, out):
                y = out if isinstance(out, torch.Tensor) else out[0]
                fy = y.detach().float().abs().reshape(-1, y.shape[-1])
                scores[n] = fy.mean(dim=0)  # 每输出行
                if y.requires_grad:
                    def bwd(gO):
                        g = gO[0].detach().float().abs()
                        grads[n] = g.reshape(-1, g.shape[-1]).mean(dim=0)
                    y.register_hook(bwd)
            return hook

        for n in self.names:
            hs.append(self._mod(n).register_forward_hook(mk(n)))

        if self.cfg.use_gradxact and answer:
            ids2, labels2 = self._encode(prompt, answer)
            ids2, labels2 = ids2.to("cuda"), labels2.to("cuda")
            self.model.eval()
            self.model.zero_grad(set_to_none=True)
            # 基座参数已冻结：把 embedding 输出设为需要梯度，才能拿到各层激活的 grad
            emb = self.model.get_input_embeddings()(ids2)
            if not emb.requires_grad:
                emb.requires_grad_(True)
            loss = self.model(inputs_embeds=emb, labels=labels2).loss
            loss.backward()
            self.model.zero_grad(set_to_none=True)
        else:
            ids = self.tok(self._prompt(prompt), return_tensors="pt").to("cuda")
            self._fwd(ids)
        for h in hs:
            h.remove()

        per_layer = defaultdict(list)
        for n, sc in scores.items():
            lid = n.split(".")[2]
            g = grads.get(n)
            for i, v in enumerate(sc.tolist()):
                s = float(v)
                if g is not None and i < g.numel():
                    s *= float(g[i])
                per_layer[lid].append((s, n, i))
        cands = []
        for lid, items in per_layer.items():
            items.sort(key=lambda x: x[0], reverse=True)
            cap = self.cfg.topk_per_layer if self.cfg.balance_layers else len(items)
            for s, n, i in items[:cap]:
                cands.append({"layer": lid, "name": n, "row": int(i), "score": s})
        self.log(f"[locate] {len(cands)} candidates (per-layer top-{self.cfg.topk_per_layer})")
        return cands

    # ------------------------------------------------------------ ablate
    def ablate_filter(self, prompt, answer, cands):
        ids, labels = self._encode(prompt, answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        base = self.target_nll(ids, labels)
        kept = []
        for c in cands:
            hs = [self._mod(c["name"]).register_forward_hook(
                lambda m, i, o, r=c["row"]: o.index_fill(-1, torch.tensor([r], device="cuda"), 0.0))]
            v = self.target_nll(ids, labels)
            for h in hs:
                h.remove()
            c["ablate_delta"] = v - base
            kept.append(c)
        kept.sort(key=lambda x: x["ablate_delta"], reverse=True)
        sel = [c for c in kept if c["ablate_delta"] >= self.cfg.ablate_eps]
        if len(sel) < self.cfg.min_rows:
            sel = kept[: min(self.cfg.min_rows, len(kept))]
        sel = sel[: self.cfg.max_rows]
        self.log(f"[ablate] base NLL={base:.4f}, 通过 {len(sel)}/{len(cands)} "
                 f"(eps={self.cfg.ablate_eps}, min={self.cfg.min_rows}, max={self.cfg.max_rows})")
        return sel, base

    # ------------------------------------------------------------ materialize
    def materialize(self, rows_by_name, out_dir):
        undo, undo_codes = {}, {}
        for n, rows in rows_by_name.items():
            mod = self._mod(n)
            idx = torch.as_tensor(rows, dtype=torch.long)
            vals = dequant_rows(mod.codes, mod.scales, rows, mod.in_features, torch.float32,
                                mod.signs, mod.H)
            undo[n] = [list(rows), vals.cpu()]
            undo_codes[n] = {"rows": [int(r) for r in rows],
                             "codes": mod.codes[idx].clone().cpu(),
                             "scales": mod.scales[idx].clone().cpu()}
        torch.save(undo, os.path.join(out_dir, "undo_rows.pt"))
        torch.save(undo_codes, os.path.join(out_dir, "undo_codes.pt"))
        self.log("[materialize] undo rows/codes saved")

    # ------------------------------------------------------------ graft
    def _hf_rows(self, name, rows):
        from safetensors.torch import load_file
        hf = self.cfg.model_path
        idx = json.load(open(os.path.join(hf, "model.safetensors.index.json"), encoding="utf-8"))
        key = name if name.endswith(".weight") else name + ".weight"
        w = load_file(os.path.join(hf, idx["weight_map"][key]))[key]
        return w[torch.as_tensor(rows, dtype=torch.long)].float().cuda()

    def graft(self, rows_by_name, from_hf=True):
        ste = bool(getattr(self.cfg, "graft_ste", True))
        from qlamt.packed import (graft_scale0_from_scales, quantize_rows_fixed, dequant_rows)
        for n, rs in rows_by_name.items():
            vals = self._hf_rows(n, rs) if from_hf else None
            mod = self._mod(n)
            mod.set_graft(rs, values=vals)
            mod.graft_ste = ste
            if ste:
                idx = torch.as_tensor(mod.graft_rows, dtype=torch.long, device=mod.scales.device)
                mod.graft_d0 = graft_scale0_from_scales(mod.scales[idx]).to(mod.codes.device)
                # GLM 开跑前确认 2：幂等断言（quantize_fixed(dequant(base rows)) == base rows）
                base_rows = dequant_rows(mod.codes, mod.scales, mod.graft_rows, mod.in_features,
                                         torch.float32, mod.signs, None)
                qbase = quantize_rows_fixed(base_rows, mod.signs, mod.graft_d0)
                diff = float((qbase - base_rows).abs().max())
                if diff > 1e-5:
                    raise RuntimeError(f"[graft] fixed-d0 幂等断言失败 {n}: maxdiff={diff:.3g}")
            else:
                mod.graft_d0 = None
        self.log(f"[graft] {len(rows_by_name)} modules, 行来源={'HF bf16' if from_hf else 'packed'}, "
                 f"ste={ste}")

    # ------------------------------------------------------------ train
    def train(self, failure: dict):
        cfg = self.cfg
        prompts = [failure["prompt"]] + list(failure.get("paraphrases") or [])
        ids, labels, _ = self._encode_batch(prompts, failure["target_span"])
        ids, labels = ids.to("cuda"), labels.to("cuda")

        params, base_vals = [], {}
        for n in self.names:
            mod = self._mod(n)
            if mod.graft_w is None:
                continue
            params.append(mod.graft_w)
            base_vals[n] = dequant_rows(mod.codes, mod.scales, mod.graft_rows, mod.in_features,
                                        torch.float32, mod.signs, mod.H).detach()

        bg_ids, bg_base = None, None
        if cfg.kl_lambda > 0 and cfg.kl_every > 0:
            bgs = cfg.background_prompts()
            bg_ids = self.tok([self._prompt(b) for b in bgs], return_tensors="pt",
                              padding=True).to("cuda")
            bg_base = F.log_softmax(self._fwd(bg_ids), dim=-1)

        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

        def lr_lambda(step):
            if step < cfg.warmup_steps:
                return (step + 1) / max(1, cfg.warmup_steps)
            t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
            if cfg.lr_schedule == "linear":
                return 1.0 - t
            if cfg.lr_schedule == "cosine":
                import math
                return 0.5 * (1 + math.cos(math.pi * t))
            return 1.0

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        self.model.train()
        best, bad, ema = None, 0, None
        self.stop_info = None
        history = []
        for s in range(1, cfg.steps + 1):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            ce = self.model(input_ids=ids, labels=labels).loss
            kl = torch.zeros((), device="cuda")
            if bg_ids is not None and (s % cfg.kl_every == 0):
                bg_logits = self.model(**bg_ids).logits.float()
                kl = F.kl_div(F.log_softmax(bg_logits, dim=-1), bg_base.exp(), reduction="batchmean")
            loss = ce + cfg.kl_lambda * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()

            ratio = 0.0
            if cfg.guard_ratio > 0 and (s % cfg.guard_every == 0):
                with torch.no_grad():
                    for n, wb in base_vals.items():
                        mod = self._mod(n)
                        d = mod.graft_w.detach() - wb              # (rows, in)
                        # 逐行编辑范数比
                        r_row = d.norm(dim=-1) / (wb.norm(dim=-1) + 1e-9)
                        over = r_row > cfg.guard_ratio
                        if over.any():
                            scale = (cfg.guard_ratio / r_row.clamp(min=1e-9)).unsqueeze(-1)
                            mod.graft_w.copy_(torch.where(over.unsqueeze(-1),
                                                          wb + d * scale, mod.graft_w.detach()))
                            r_row = r_row.clamp(max=cfg.guard_ratio)
                        ratio = max(ratio, float(r_row.max()))
            if s % cfg.log_every == 0 or s == 1:
                self.log(f"[step {s}/{cfg.steps}] ce={ce.item():.4f} kl={kl.item():.5f} "
                         f"lr={sched.get_last_lr()[0]:.2e} dnorm={ratio:.3f} {time.time()-t0:.0f}s")
            history.append({"step": s, "ce": float(ce.item()), "kl": float(kl.item()), "dnorm": ratio})
            if cfg.early_stop_patience > 0:
                ema = ce.item() if ema is None else cfg.early_stop_ema * ema + \
                    (1 - cfg.early_stop_ema) * ce.item()
                history[-1]["ema"] = round(ema, 5)
                min_steps = cfg.early_stop_min_steps or max(20, int(0.4 * cfg.steps))
                if s >= min_steps:
                    if best is not None and ema >= best - 5e-4:
                        bad += 1
                        if bad >= cfg.early_stop_patience:
                            self.log(f"[early stop] step {s} (ema={ema:.4f})")
                            self.stop_info = {"stopped_at": s, "reason": "early_stop",
                                              "ema": round(ema, 5)}
                            break
                    else:
                        best, bad = ema, 0
        self.model.eval()
        return history

    # ------------------------------------------------------------ verify
    def target_logprob(self, prompt, answer, max_tokens=None):
        ids, labels = self._encode(prompt, answer)
        if max_tokens is not None:
            # 只比较答案的前 max_tokens 个 token（长短序列的 logprob 不能直接比）
            idx = (labels[0] != -100).nonzero().flatten()
            if idx.numel() > max_tokens:
                cut = int(idx[max_tokens])
                ids, labels = ids[:, :cut], labels[:, :cut]
        ids, labels = ids.to("cuda"), labels.to("cuda")
        logits = self._fwd(ids)
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        mask = labels[:, 1:] != -100
        lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return float((lp * mask).sum() / mask.clamp(min=1).sum())

    def _margin(self, prompt, answer, wrong):
        """target vs wrong 的等长前缀 margin（避免长答案被短偷懒续写压死）。"""
        if not wrong:
            return None
        k = len(self.tok(wrong, add_special_tokens=False)["input_ids"])
        return (self.target_logprob(prompt, answer, max_tokens=k)
                - self.target_logprob(prompt, wrong, max_tokens=k))

    @staticmethod
    def _gen_ok(chk: dict, gen: str) -> bool:
        low = (gen or "").lower()
        ok = all(x.lower() in low for x in (chk.get("all_of") or []))
        ok = ok and not any(x.lower() in low for x in (chk.get("none_of") or []))
        if chk.get("analysis_before_tool_call"):
            i = low.find("<tool_call>")
            pre = low[:i] if i >= 0 else ""
            ok = ok and i >= 0 and len(re.sub(r"\s+", "", pre)) >= 6
        return ok

    def _assistant_turns(self, messages):
        return [i for i, mm in enumerate(messages) if mm.get("role") == "assistant"]

    def _clear_ctx(self):
        """负向对照/背景批次必须脱离当前 failure 的上下文。"""
        self.cur_ctx = self.cur_tools = self.cur_system = None

    def verify(self, failure: dict, bg_base=None):
        cfg = self.cfg
        self.cur_tools = failure.get("tools")
        self.cur_system = failure.get("system")
        self.cur_ctx = None
        if failure.get("kind") == "trajectory":
            # 轨迹：用最后一个 assistant 轮做主验收点（上下文 = 它之前的全部消息）
            msgs = failure["messages"]
            k_last = self._assistant_turns(msgs)[-1]
            lm = self._trim_msgs(msgs, k_last)
            self.cur_ctx = self.conv_ctx(lm, len(lm))
            prompt, answer = "", self.conv_target(msgs, k_last)
        else:
            prompt, answer = failure["prompt"], failure["target_span"]
        chk = failure.get("gen_checks")
        wrong = failure.get("wrong_span") or failure.get("probe") or ""

        # 1) target vs wrong margin（主 prompt，等长前缀）
        margin = self._margin(prompt, answer, wrong)
        # 2) paraphrases 上也要 target 占优
        para = failure.get("paraphrases") or []
        para_ok = 0
        for p in para:
            if wrong:
                m = self._margin(p, answer, wrong)
                para_ok += int(m > 0)
            else:
                para_ok += 1
        # 3) teacher-forced 命中率（主 prompt）
        ids, labels = self._encode(prompt, answer)
        ids, labels = ids.to("cuda"), labels.to("cuda")
        logits = self._fwd(ids)
        pred = logits[:, :-1].argmax(-1)
        mask = labels[:, 1:] != -100
        fix = ((pred == ids[:, 1:]) & mask).sum().item() / max(1, mask.sum().item())
        # 4) 背景 KL
        kl = None
        if bg_base is not None:
            bg_ids, _ = self._bg_batch()
            cur = F.log_softmax(self._fwd(bg_ids), dim=-1)
            kl = float(F.kl_div(cur, bg_base.exp(), reduction="batchmean").item())
        # 4.5) 留出集：训练没见过的问法（防背答案）
        hold = failure.get("holdout") or []
        hold_ok, hold_scores = 0, []
        chk_h = failure.get("hold_checks") or chk
        for h in hold:
            if isinstance(h, dict) and "messages" in h:
                # 轨迹留出：换一段没训过的上下文，真的生成下一步并做行为检查
                sv = (self.cur_ctx, self.cur_tools, self.cur_system)
                hm = self._trim_msgs(h["messages"], h["k"])
                self.cur_ctx = self.conv_ctx(hm, len(hm))
                gh = self.generate("", n=cfg.verify_max_new_tokens)
                okh = self._gen_ok(h, gh)
                self.cur_ctx, self.cur_tools, self.cur_system = sv
                self.log(f"[hold-gen] ok={okh} k={h['k']} -> {gh[:110]!r}")
                hold_scores.append(1.0 if okh else 0.0)
                hold_ok += int(okh)
            elif wrong and isinstance(chk_h, dict) and cfg.verify_generation:
                # 行为级留出：真的生成一次，检查是否"先分析再调对工具"
                gh = self.generate(h, n=cfg.verify_max_new_tokens)
                okh = self._gen_ok(chk_h, gh)
                self.log(f"[hold-gen] ok={okh} {h[:24]!r} -> {gh[:110]!r}")
                hold_scores.append(1.0 if okh else 0.0)
                hold_ok += int(okh)
            elif wrong:
                m = self._margin(h, answer, wrong)
                hold_scores.append(round(m, 3))
                hold_ok += int(m > 0)
            else:
                hold_ok += 1
        # 4.6) 负向对照：无关问题不能被污染，且不能吐出目标串（脱离 failure 上下文）
        ctrl_ok = True
        ctrl_detail = {}
        sv = (self.cur_ctx, self.cur_tools, self.cur_system)
        self._clear_ctx()
        for cp, expect in (("1+1=? 只回答数字。", "2"),
                           ("What is the capital of France? Answer with only the city name.", "Paris")):
            g = self.generate(cp, n=6)
            good = expect.lower() in g.lower()
            leaked = (len(answer.strip()) >= 3 and answer.strip().lower() in g.lower())
            ctrl_detail[cp[:20]] = {"gen": g, "ok": good, "leak": leaked}
            ctrl_ok = ctrl_ok and good and not leaked
        self.cur_ctx, self.cur_tools, self.cur_system = sv

        # 5) 生成检查：默认逐字前缀；failure 可给 gen_checks 做行为级检查
        gen = self.generate(prompt, n=cfg.verify_max_new_tokens) if cfg.verify_generation else ""
        key = answer.strip() if len(answer.strip()) <= 40 else answer.strip()[:30]
        gen_exact = (key.lower() in gen.lower()) if cfg.verify_generation else True
        gen_ok = gen_exact
        chk = failure.get("gen_checks")
        if cfg.verify_generation and isinstance(chk, dict):
            gen_ok = self._gen_ok(chk, gen)

        ok = (fix >= cfg.verify_fix_ratio)
        if margin is not None:
            ok = ok and (margin > 0)
        if para:
            ok = ok and (para_ok == len(para))
        if kl is not None:
            ok = ok and (kl <= cfg.verify_bg_kl_max)
        if cfg.verify_generation:
            ok = ok and gen_ok
        if hold:
            ok = ok and (hold_ok == len(hold))
        ok = ok and ctrl_ok
        self.log(f"[verify] fix={fix:.3f} margin={margin if margin is None else round(margin,3)} "
                 f"para={para_ok}/{len(para)} hold={hold_ok}/{len(hold)} {hold_scores} "
                 f"ctrl={'ok' if ctrl_ok else 'FAIL'} kl={kl if kl is None else round(kl,5)} "
                 f"gen={gen!r} -> {'PASS' if ok else 'FAIL'}")
        self._clear_ctx()
        return {"fix_ratio": fix, "margin": margin, "para_ok": para_ok, "n_para": len(para),
                "hold_ok": hold_ok, "n_hold": len(hold), "hold_scores": hold_scores,
                "ctrl": ctrl_detail, "bg_kl": kl, "generation": gen, "gen_ok": gen_ok,
                "gen_exact": gen_exact, "pass": bool(ok)}

    def _bg_batch(self):
        bgs = self.cfg.background_prompts()
        sv = (self.cur_ctx, self.cur_tools, self.cur_system)
        self._clear_ctx()
        ids = self.tok([self._prompt(b) for b in bgs], return_tensors="pt", padding=True).to("cuda")
        self.cur_ctx, self.cur_tools, self.cur_system = sv
        return ids, None

    # ------------------------------------------------------------ writeback
    def writeback(self, out_dir):
        """生成新 codes，并统计 trit 翻转（无翻转=写回会被网格抹掉）。"""
        import ternary_release as tr
        new, total_flip, total_elems = {}, 0, 0
        for n in self.names:
            mod = self._mod(n)
            if mod.graft_w is None:
                continue
            rows = mod.graft_rows.tolist()
            w = mod.graft_w.detach().float().cpu()
            f = tr.fold_rows(w, {mod.in_features: mod.signs.cpu()})
            v = f.reshape(len(rows), mod.in_features // 128, 128)
            d = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            codes = torch.clamp(torch.round(v / d), -1, 1).to(torch.int8).reshape(len(rows), mod.in_features)
            new_codes = pack_codes(codes).cpu()
            old_codes = mod.codes[torch.as_tensor(rows)].cpu()
            flips = int((new_codes.view(torch.uint8) != old_codes.view(torch.uint8)).sum())
            new[n] = {"rows": rows, "codes": new_codes,
                      "scales": d.squeeze(-1).to(torch.float16).cpu(), "flips": flips}
            total_flip += flips
            total_elems += new_codes.numel()
        path = os.path.join(out_dir, "updated_rows.pt")
        torch.save(new, path)
        self.log(f"[writeback] {len(new)} modules, trit 字节翻转 {total_flip}/{total_elems} -> {path}")
        return {"path": path, "flips": total_flip, "elems": total_elems}

    # ---- 把 updated_rows 写回 packed 分片（原子：tmp + replace）
    @staticmethod
    def apply_updated(packed_dir: str, updated_path: str, hf_index: str) -> int:
        from safetensors.torch import load_file, save_file
        upd = torch.load(updated_path, weights_only=False)
        wm = json.load(open(hf_index, encoding="utf-8"))["weight_map"]
        by_shard = defaultdict(list)
        for name, rec in upd.items():
            key = name if name.endswith(".weight") else name + ".weight"
            by_shard[os.path.basename(wm[key])].append((name, rec))
        n = 0
        for shard, items in by_shard.items():
            path = os.path.join(packed_dir, shard)
            sd = load_file(path)
            for name, rec in items:
                key = name if name.endswith(".weight") else name + ".weight"
                rows = torch.as_tensor(rec["rows"], dtype=torch.long)
                ck, sk = key + ".codes", key + ".scales"
                if ck not in sd or sk not in sd:
                    raise KeyError(f"{ck} 不在 {shard}")
                sd[ck][rows] = rec["codes"]
                sd[sk][rows] = rec["scales"]
                n += 1
            tmp = path + ".tmp"
            save_file(sd, tmp)
            os.replace(tmp, path)
        return n


def run(cfg: PackedConfig, failure: dict) -> dict:
    cfg.validate()
    os.makedirs(cfg.out_dir, exist_ok=True)
    q = PackedQLAMT(cfg)
    prompt, answer = failure["prompt"], failure["target_span"]

    ids, labels = q._encode(prompt, answer)
    nll0 = q.target_nll(ids.to("cuda"), labels.to("cuda"))
    probe = q.generate(prompt)
    failure["wrong_span"] = probe          # 基座当前错误回答，用于 verify margin
    q.log(f"[probe] 基座 NLL={nll0:.4f} 生成={probe!r}")

    # 训练前的背景分布（用于 KL 门槛）
    bg_ids, _ = q._bg_batch()
    bg_base = F.log_softmax(q._fwd(bg_ids), dim=-1) if cfg.kl_lambda > 0 else None

    t0 = time.time()
    cands = q.locate(prompt, answer)
    q.log(f"[locate] {time.time()-t0:.1f}s")

    t0 = time.time()
    kept, base_nll = q.ablate_filter(prompt, answer, cands)
    q.log(f"[ablate] {time.time()-t0:.1f}s")

    rows_by_name = defaultdict(list)
    for c in kept:
        rows_by_name[c["name"]].append(c["row"])
    rows_by_name = {k: sorted(set(v)) for k, v in rows_by_name.items()}
    if not rows_by_name:
        q.log("[abort] 没有可用行（locate/ablate 为空）")
        rep = {"config": cfg.to_dict(), "failure": failure, "status": "no_rows"}
        json.dump(rep, open(os.path.join(cfg.out_dir, "report.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return rep

    q.materialize(rows_by_name, cfg.out_dir)
    q.graft(rows_by_name)

    t0 = time.time()
    hist = q.train(failure)
    q.log(f"[train] {time.time()-t0:.1f}s")

    graft_dump = {n: {"rows": q._mod(n).graft_rows.cpu(),
                      "values": q._mod(n).graft_w.detach().cpu()} for n in rows_by_name}
    torch.save(graft_dump, os.path.join(cfg.out_dir, "graft_trained.pt"))

    v = q.verify(failure, bg_base)
    wb = None
    applied = 0
    if cfg.writeback and v["pass"]:
        wb = q.writeback(cfg.out_dir)
        if wb["flips"] > 0:
            applied = q.apply_updated(cfg.packed_dir, wb["path"],
                                      os.path.join(cfg.model_path, "model.safetensors.index.json"))
            q.log(f"[apply] 写回 packed {applied} 个模块")
        else:
            q.log("[apply] 无 trit 翻转，写回会被网格抹掉，跳过落盘")
    elif cfg.writeback:
        q.log("[writeback] verify 未通过，不写回（保持基座）")

    book = VersionBook(cfg.versions_root)
    man = book.commit(cfg.out_dir, failure, rows_by_name,
                      {"fix_ratio": v["fix_ratio"], "pass": v["pass"], "nll_before": nll0,
                       "ce_final": hist[-1]["ce"] if hist else None,
                       "flips": (wb or {}).get("flips", 0), "applied": applied,
                       "rows": sum(len(r) for r in rows_by_name.values())})
    q.log(f"[version] {man['version']} -> {man['status']}")

    report = {"config": cfg.to_dict(), "failure": failure, "nll_before": nll0,
              "base_nll": base_nll, "rows": {k: v for k, v in rows_by_name.items()},
              "n_rows": sum(len(r) for r in rows_by_name.values()),
              "history": hist, "verify": v, "writeback": wb, "version": man}
    json.dump(report, open(os.path.join(cfg.out_dir, "report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="三值基座 Q-LAMT 修复流水线")
    ap.add_argument("--failure", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = PackedConfig.load(a.config).apply_overrides(a.set).validate()
    failure = json.load(open(a.failure, encoding="utf-8"))
    rep = run(cfg, failure)
    print("DONE rows=%d fix=%.3f version=%s" % (
        rep["n_rows"], rep["verify"]["fix_ratio"], rep["version"]["version"]))
