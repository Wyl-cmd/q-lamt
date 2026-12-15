# -*- coding: utf-8 -*-
"""多目标联合塑形：一次训练覆盖多个 failure（行为 + 能力），统一验收。

与单目标流水线的差异：
- locate/ablate 对每个 failure 各跑一遍，行集合并
- 训练集 = 所有 failure 的 (prompt + paraphrases) × 各自 target
- 验收 = 每个 failure 都必须过（全部 fix_ratio/margin/para/generation）
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

try:  # Windows 控制台默认 GBK，生成文本里的 ⚠ 等字符会让 log 直接抛异常
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qlamt.packed_config import PackedConfig
from qlamt.packed_pipeline import PackedQLAMT
from qlamt.versions_packed import VersionBook


REUSE_ROWS = ""
INIT_GRAFT = ""


class MultiShaper(PackedQLAMT):
    def _encode_pairs(self, pairs):
        """pairs: [(prompt, answer)] -> padded (ids, labels)。"""
        texts = [self._prompt(p) for p, _ in pairs]
        enc = self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        ml = self.cfg.max_seq_len
        ids_list, lab_list = [], []
        for row, (_, ans) in zip(enc["input_ids"], pairs):
            p = row.tolist()
            a = self.tok(ans, add_special_tokens=False)["input_ids"]
            if self.cfg.append_eos:
                a = a + [self.tok.eos_token_id]
            ids = (p + a)[:ml]
            labels = ([-100] * len(p) + a)[:ml]
            if all(x == -100 for x in labels):
                raise ValueError(f"target 被截断：{ans[:30]!r}")
            ids_list.append(ids); lab_list.append(labels)
        L = max(len(x) for x in ids_list)
        pad = self.tok.pad_token_id or 0
        ids = torch.tensor([x + [pad] * (L - len(x)) for x in ids_list])
        labels = torch.tensor([x + [-100] * (L - len(x)) for x in lab_list])
        return ids, labels

    def _ce(self, ids, labels, prefix_tokens=None, prefix_weight=None):
        """带前缀加权的 CE：长答案的梯度不会把开头几句话摊薄。

        prefix_tokens/prefix_weight 可按 failure 覆盖（工具调用类需要覆盖到 <function=...>）。
        """
        cfg = self.cfg
        k_tok = cfg.prefix_tokens if prefix_tokens is None else prefix_tokens
        k_w = cfg.prefix_weight if prefix_weight is None else prefix_weight
        # 长序列 + 248k 词表：全词表 logits 会 OOM。只算答案段的 logits。
        pos = (labels[0] != -100).nonzero().flatten()
        if pos.numel() == 0:
            raise ValueError("no supervised tokens")
        start, end = int(pos[0]), int(pos[-1]) + 1
        keep = int(end - start) + 1  # 需要位置 start-1 .. end-1 的 logits
        try:
            out = self.model(input_ids=ids, logits_to_keep=keep)
            logits = out.logits[:, :-1]
        except TypeError:
            out = self.model(input_ids=ids)
            logits = out.logits[:, start - 1:end - 1]
        tgt = ids[:, start:end]
        V = logits.size(-1)
        chunk = 64
        T = tgt.shape[1]
        ce_parts, w_parts = [], []
        for i0 in range(0, T, chunk):
            i1 = min(T, i0 + chunk)
            lg = logits[:, i0:i1, :].reshape(-1, V).float()
            tg = tgt[:, i0:i1].reshape(-1)
            ce_c = F.cross_entropy(lg, tg, reduction="none")
            w_c = torch.ones_like(ce_c)
            if k_tok > 0 and i0 < k_tok:
                nw = min(k_tok - i0, i1 - i0)
                w_c[:nw] = k_w
            ce_parts.append(ce_c)
            w_parts.append(w_c)
        ce = torch.cat(ce_parts)
        w = torch.cat(w_parts)
        return (ce * w).sum() / w.sum().clamp(min=1.0)

    def locate_full(self, prompt, act_answer, grad_answer=""):
        """原版 Q-LAMT locate 语义（2026-12-15 移植）：

        - 激活分：在 prompt+wrong_span 的答案 span 上逐通道 max|h|（原版 capture_activation_scores）
        - grad×act：在 prompt+target_span 上对 -log p(target) 反传，逐通道 sum |h * dL/dh|
        - 每层池 topk_per_layer；gradxact 后每层保留 gradxact_keep（默认前半）
        - balance_layers cap = balance_cap * len(candidates)/层；full_layers 限制候选层数
        """
        cfg = self.cfg
        ids_a, lab_a = self._encode(prompt, act_answer)
        ids_a = ids_a.to("cuda")
        pos = (lab_a[0] != -100).nonzero().flatten()
        if pos.numel() == 0:
            raise ValueError("act span empty")
        s, e = int(pos[0]), int(pos[-1]) + 1
        if cfg.append_eos and e > s and int(ids_a[0, e - 1]) == int(self.tok.eos_token_id):
            e -= 1
        acts = {}
        handles = []

        def mk(name):
            def hook(mod, inp, out):
                y = out if isinstance(out, torch.Tensor) else out[0]
                sl = y[0, s:e, :]
                acts[name] = sl.detach().abs().amax(dim=0).float()
            return hook

        try:
            self.model.eval()
            for n in self.names:
                handles.append(self._mod(n).register_forward_hook(mk(n)))
            with torch.no_grad():
                self.model(input_ids=ids_a, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        gx = {}
        if cfg.use_gradxact and grad_answer:
            ids_g, lab_g = self._encode(prompt, grad_answer)
            ids_g, lab_g = ids_g.to("cuda"), lab_g.to("cuda")
            pg = (lab_g[0] != -100).nonzero().flatten()
            s2, e2 = int(pg[0]), int(pg[-1]) + 1
            if cfg.append_eos and e2 > s2 and int(ids_g[0, e2 - 1]) == int(self.tok.eos_token_id):
                e2 -= 1
            acts_g, grads_g = {}, {}
            handles = []

            def mkg(name):
                def hook(mod, inp, out):
                    y = out if isinstance(out, torch.Tensor) else out[0]
                    sl = y[0, s2:e2, :]
                    acts_g[name] = sl.detach()
                    if sl.requires_grad:
                        def bwd(g, name=name):
                            grads_g[name] = g.detach()
                        sl.register_hook(bwd)
                return hook

            self.model.eval()
            self.model.zero_grad(set_to_none=True)
            emb = self.model.get_input_embeddings()(ids_g)
            if not emb.requires_grad:
                emb.requires_grad_(True)
            try:
                for n in self.names:
                    handles.append(self._mod(n).register_forward_hook(mkg(n)))
                with torch.enable_grad():
                    out = self.model(inputs_embeds=emb, use_cache=False)
                    logp = F.log_softmax(out.logits[0, s2 - 1:e2 - 1, :].float(), dim=-1)
                    tgt = ids_g[0, s2:e2]
                    loss = -logp.gather(-1, tgt.unsqueeze(-1)).mean()
                    loss.backward()
            finally:
                for h in handles:
                    h.remove()
                self.model.zero_grad(set_to_none=True)
            for n in self.names:
                h, g = acts_g.get(n), grads_g.get(n)
                if h is not None and g is not None:
                    gx[n] = (h.abs() * g.abs()).sum(dim=0).float()
            try:
                del emb
                torch.cuda.empty_cache()
            except Exception:
                pass

        per_layer = defaultdict(list)
        for n, sc in acts.items():
            lid = n.split(".")[2]
            gv = gx.get(n)
            for i, v in enumerate(sc.tolist()):
                gscore = float(gv[i]) if gv is not None and i < gv.numel() else 0.0
                per_layer[lid].append({"layer": lid, "name": n, "row": i,
                                       "act": float(v), "gx": gscore})
        cands = []
        for lid, items in per_layer.items():
            items.sort(key=lambda x: x["act"], reverse=True)
            top = items[: max(1, int(cfg.topk_per_layer))]
            if gx and cfg.gradxact_keep > 0:
                keep_n = max(1, int(round(len(top) * cfg.gradxact_keep)))
                top = sorted(top, key=lambda x: x["gx"], reverse=True)[:keep_n]
            for c in top:
                c["score"] = c["gx"] if gx else c["act"]
                cands.append(c)
        fl = int(getattr(cfg, "full_layers", 0) or 0)
        if fl > 0:
            by_l = defaultdict(list)
            for c in cands:
                by_l[c["layer"]].append(c)
            ranked_l = sorted(by_l, key=lambda l: max(c["score"] for c in by_l[l]),
                              reverse=True)[:fl]
            cands = [c for l in ranked_l for c in by_l[l]]
        if cfg.balance_layers and len(cands) > 4:
            cap = max(1, int(cfg.balance_cap * len(cands)))
            by_l = defaultdict(list)
            for c in cands:
                by_l[c["layer"]].append(c)
            bal = []
            for l, arr in by_l.items():
                arr.sort(key=lambda x: x["score"], reverse=True)
                bal.extend(arr[:cap])
            cands = bal
        cands.sort(key=lambda c: c["score"], reverse=True)
        if len(cands) > cfg.max_candidates:
            cands = cands[: cfg.max_candidates]
        self.log(f"[locate-full] {len(cands)} candidates / {len(set(c['layer'] for c in cands))} layers"
                 f" gx={'on' if gx else 'off'} span={s}:{e}")
        return cands

    def _mean_logp_ids(self, ids, labels, ablate=None):
        """监督 token 上的 mean logp；ablate={module: rows} 用前向 hook 把那几行输出置零。"""
        hooks = []
        try:
            if ablate:
                for name, rows in ablate.items():
                    mod = self._mod(name)
                    idx = torch.tensor(sorted(rows), dtype=torch.long, device="cuda")
                    def hook(mo, i, o, idx=idx):
                        if isinstance(o, tuple):
                            return (o[0].index_fill(-1, idx, 0.0),) + tuple(o[1:])
                        return o.index_fill(-1, idx, 0.0)
                    hooks.append(mod.register_forward_hook(hook))
            with torch.no_grad():
                logits = self._fwd(ids)
                logp = F.log_softmax(logits[:, :-1], dim=-1)
                mask = labels[:, 1:] != -100
                lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                return float((lp * mask).sum() / mask.clamp(min=1).sum())
        finally:
            for h in hooks:
                h.remove()

    def ablate_full(self, prompt, answer, cands, wrong=""):
        """原版 Q-LAMT Ablator 的组消融 + 二分 + 阈值校准（packed 三值版）。

        metric m = mean_logp(target) − mean_logp(wrong)（GLM 2026-12-15：用 margin；和为 sum 会让
        同向变化的行互相抵消、且把上下文共同的噪声加进来）。无 wrong 时退化为 mean_logp(target)。
        组级阈值 eps_ablate（可 null 校准）；叶子阈值 eps_row（校准模式下 = eps_row_ratio*eps_ablate，
        否则用 cfg.epsilon_row）；子组剪枝阈值按 √k 缩放：eps_row*√k。
        """
        import math as _math
        cfg = self.cfg
        if not (wrong or "").strip():
            raise ValueError("ablate_full 需要 wrong_span（metric m=mean_logp(target)-mean_logp(wrong)）")
        self.model.eval()
        ids_t, lab_t = self._encode(prompt, answer)
        ids_t, lab_t = ids_t.to("cuda"), lab_t.to("cuda")
        ids_w = lab_w = None
        if wrong:
            ids_w, lab_w = self._encode(prompt, wrong)
            ids_w, lab_w = ids_w.to("cuda"), lab_w.to("cuda")
        base_t = self._mean_logp_ids(ids_t, lab_t)
        base_w = self._mean_logp_ids(ids_w, lab_w) if ids_w is not None else 0.0
        base_m = base_t - base_w
        cache = {}

        def measure(rows):
            key = tuple(sorted((c["name"], int(c["row"])) for c in rows))
            if key in cache:
                return cache[key]
            ab = defaultdict(set)
            for c in rows:
                ab[c["name"]].add(int(c["row"]))
            t = self._mean_logp_ids(ids_t, lab_t, ab)
            w = self._mean_logp_ids(ids_w, lab_w, ab) if ids_w is not None else 0.0
            out = ((t - w) - base_m, t - base_t, w - base_w)
            cache[key] = out
            return out

        ratio = float(getattr(cfg, "eps_row_ratio", 0.0) or 0.0)
        if cfg.calibrate_epsilon and cands:
            import random as _r
            rng = _r.Random(cfg.seed)
            layers = sorted({c["layer"] for c in cands})
            nulls = []
            for _ in range(max(1, int(cfg.null_groups))):
                lid = rng.choice(layers)
                mods = [n for n in self.names if n.split(".")[2] == lid]
                if not mods:
                    continue
                name = rng.choice(mods)
                mod = self._mod(name)
                g = min(int(cfg.group_size), int(mod.out_features))
                rows = [{"name": name, "row": int(r), "layer": lid}
                        for r in rng.sample(range(int(mod.out_features)), g)]
                nulls.append(abs(measure(rows)[0]))
            if nulls:
                null_max = max(nulls)
                qs = sorted(nulls)
                q = qs[min(len(qs) - 1, int(0.95 * len(qs)))]
                eps_ablate = max(float(cfg.min_epsilon), 1.5 * max(q, 0.5 * null_max))
            else:
                eps_ablate = float(cfg.epsilon_ablate)
            if ratio > 0:
                eps_row = max(float(cfg.min_epsilon), ratio * eps_ablate)
            else:
                eps_row = float(cfg.epsilon_row)
        else:
            eps_ablate = float(cfg.epsilon_ablate)
            eps_row = float(cfg.epsilon_row)

        by_layer = defaultdict(list)
        for c in cands:
            by_layer[c["layer"]].append(c)
        gs = max(1, int(cfg.group_size))
        groups = []
        for lid in sorted(by_layer):
            arr = by_layer[lid]
            for i in range(0, len(arr), gs):
                groups.append(arr[i:i + gs])

        named = {}

        def add(c, d):
            dm, dt, dw = d
            if abs(dm) < eps_row:
                return
            named[(c["name"], int(c["row"]))] = dict(c, ablate_delta=dm,
                                                     delta_target=dt, delta_wrong=dw)

        def bisect(rows):
            d = measure(rows)
            k = len(rows)
            if k == 1:
                add(rows[0], d)
                return
            # GLM：子组剪枝阈值按 √k 缩放 eps_row*√k（各级 FP 率一致、省 eval）
            if abs(d[0]) < eps_row * _math.sqrt(k):
                return
            mid = k // 2
            if rows[:mid]:
                bisect(rows[:mid])
            if rows[mid:]:
                bisect(rows[mid:])

        n_hit = 0
        for g in groups:
            d = measure(g)
            if abs(d[0]) >= eps_ablate:
                n_hit += 1
                bisect(g)
        if len(named) < int(cfg.min_named):
            # 原版 fallback：逐个测候选（至多 min_named*3），按 |Δm| 补足到 min_named 并标 fallback
            ranked = sorted(cands, key=lambda c: c.get("score", 0.0), reverse=True)
            pool_fb = []
            for c in ranked[: max(int(cfg.min_named) * 3, int(cfg.min_named))]:
                k = (c["name"], int(c["row"]))
                if k in named:
                    continue
                dm, dt, dw = measure([c])
                pool_fb.append((abs(dm), c, dm, dt, dw))
            pool_fb.sort(key=lambda x: x[0], reverse=True)
            for _a, c, dm, dt, dw in pool_fb:
                if len(named) >= int(cfg.min_named):
                    break
                k = (c["name"], int(c["row"]))
                if k in named:
                    continue
                named[k] = dict(c, ablate_delta=dm, delta_target=dt, delta_wrong=dw, fallback=True)
        kept = sorted(named.values(), key=lambda c: abs(c.get("ablate_delta", 0.0)), reverse=True)
        if len(kept) > int(cfg.max_named):
            kept = kept[: int(cfg.max_named)]
        self.log(f"[ablate-full] margin={base_m:.4f} eps_a={eps_ablate:.5f} eps_r={eps_row:.5f} "
                 f"ratio={ratio:.2f} groups={len(groups)} hit={n_hit} named={len(kept)} evals={len(cache)}")
        return kept

    def _bg_last_logp(self, texts, grad=False, chunk=4):
        """原版 Q-LAMT 背景 KL 用的 last-token log-prob（raw text，右 padding，按 chunk 前向）。"""
        bt = int(getattr(self.cfg, "background_tokens", 64) or 0)
        tok = self.tok
        old_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "right"
        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token = tok.eos_token
        parts = []
        try:
            for i in range(0, len(texts), chunk):
                part = texts[i:i + chunk]
                kw = dict(add_special_tokens=False, padding=True, return_tensors="pt")
                if bt > 0:
                    kw.update(truncation=True, max_length=bt)
                enc = tok(part, **kw)
                ids = enc["input_ids"].to("cuda")
                mask = enc["attention_mask"].to("cuda")
                ctx = torch.enable_grad() if grad else torch.no_grad()
                with ctx:
                    out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
                    last = mask.sum(dim=1).clamp(min=1) - 1
                    rows = torch.arange(ids.shape[0], device=ids.device)
                    logits = out.logits[rows, last, :].float()
                    parts.append(F.log_softmax(logits, dim=-1))
        finally:
            tok.padding_side = old_side
        if grad:
            return parts
        return torch.cat(parts, dim=0)

    def train_multi(self, failures):
        cfg = self.cfg
        self.cur_ctx = None
        pairs = []
        for f in failures:
            if f.get("kind") == "trajectory":
                continue  # 轨迹在下面按 assistant 轮展开
            k = f.get("prefix_tokens")
            w = f.get("prefix_weight")
            t = f.get("tools")
            sy = f.get("system")
            for p in [f["prompt"]] + list(f.get("paraphrases") or []):
                pairs.append((p, f["target_span"], k, w, t, sy))
            # 辅助样本：同一行为模式的不同措辞（教模式，不教固定句子）
            for ep in f.get("extra_pairs") or []:
                pairs.append((ep["prompt"], ep["target"],
                              ep.get("prefix_tokens", k), ep.get("prefix_weight", w), t, sy))
        enc_pairs = []
        for p_, a_, k_, w_, t_, sy_ in pairs:
            self.cur_tools = t_
            self.cur_system = sy_
            try:
                i_, l_ = self._encode_pairs([(p_, a_)])
            except ValueError as e:
                self.log("[skip replay] %r" % (e,))
                continue
            enc_pairs.append((i_[0].to("cuda"), l_[0].to("cuda"), k_, w_))
        self.cur_tools = None
        self.cur_system = None
        n_replay = len(enc_pairs)  # 这之前的都是 replay/行为样本，不参与难样本筛选
        # 轨迹：每个 assistant 轮一条样本，上下文是它之前的全部消息（含工具返回）
        n_traj = 0
        for f in failures:
            if f.get("kind") != "trajectory":
                continue
            msgs = f["messages"]
            self.cur_tools = f.get("tools")
            # train_turns：清洗轨迹里"只做上下文、不做目标"的 assistant 轮（False 跳过）
            flags = f.get("train_turns")
            for j, k in enumerate(self._assistant_turns(msgs)):
                if flags is not None and j < len(flags) and not flags[j]:
                    continue
                cm = self._trim_msgs(msgs, k)
                self.cur_ctx = self.conv_ctx(cm, len(cm))
                try:
                    i_, l_ = self._encode_pairs([("", self.conv_target(msgs, k))])
                except ValueError as e:
                    # 裁剪后仍放不下的轮次跳过（不让一条样本搞垮整次训练）
                    self.log(f"[traj] 跳过过长轮次 {f.get('id')} k={k}: {e}")
                    continue
                enc_pairs.append((i_[0].to("cuda"), l_[0].to("cuda"),
                                  f.get("prefix_tokens"), f.get("prefix_weight")))
                n_traj += 1
            self.cur_ctx = self.cur_tools = self.cur_system = None
        if n_traj:
            self.log(f"[train_multi] 轨迹样本 {n_traj} 个 assistant 轮")
        self.log(f"[train_multi] {len(failures)} failures, {len(pairs)} replay prompts (轮换)")
        # 难样本挖掘：成功轨迹里大部分轮次模型已经很确信（CE≈0），再训只会放大话术、
        # 并把 replay 挤压到可以忽略。只保留 CE 最高的 hard_frac 轨迹样本；replay 全保留。
        if cfg.hard_frac > 0 and n_traj > 8:
            import json as _json
            replay = enc_pairs[:n_replay]
            traj = enc_pairs[n_replay:]
            sel = None
            hp = cfg.hard_ids_file
            if hp and os.path.exists(hp):
                try:
                    sel = [int(i) for i in _json.load(open(hp, encoding="utf-8"))]
                except Exception:
                    sel = None
            if sel is not None and sel and all(0 <= i < len(traj) for i in sel):
                enc_pairs = replay + [traj[i] for i in sel]
                self.log("[hard] 复用缓存 %d 个样本（%s）" % (len(sel), hp))
            else:
                with torch.no_grad():
                    ces = [float(self._ce(i.unsqueeze(0), l.unsqueeze(0), k, w))
                           for i, l, k, w in traj]
                order = sorted(range(len(ces)), key=lambda i: ces[i], reverse=True)
                keep_n = max(8, int(len(ces) * cfg.hard_frac))
                sel = order[:keep_n]
                enc_pairs = replay + [traj[i] for i in sel]
                if hp:
                    try:
                        _json.dump(sel, open(hp, "w", encoding="utf-8"))
                    except Exception:
                        pass
                self.log("[hard] 轨迹样本 %d -> %d（CE %.2f..%.2f，阈值 %.2f）；replay %d 条全保留" % (
                    len(ces), keep_n, min(ces), max(ces),
                    ces[order[keep_n - 1]] if keep_n <= len(ces) else min(ces), len(replay)))

        params, base_vals = [], {}
        for n in self.names:
            mod = self._mod(n)
            if mod.graft_w is None:
                continue
            params.append(mod.graft_w)
            base_vals[n] = __import__("qlamt.packed", fromlist=["dequant_rows"]).dequant_rows(
                mod.codes, mod.scales, mod.graft_rows, mod.in_features, torch.float32,
                mod.signs, mod.H).detach()
        if not params:
            raise RuntimeError("no graft params")

        # 2026-12-15 完整移植：原版 train.py 的背景 KL（每 kl_every 步在背景句末 next-token
        # 分布上 KL(base||cur)，λ=kl_lambda）。此前 train_multi 漏掉了这一项。
        bg_all, base_bg = None, None
        if cfg.kl_lambda > 0 and cfg.kl_every > 0:
            raw = cfg.background_prompts()
            if raw:
                bg_all = list(raw)     # 原版：raw text tokenize，不做 chat template
                base_bg = self._bg_last_logp(bg_all, grad=False)
                self.log(f"[kl] 背景池 {len(bg_all)} 条（raw text）每次随机 "
                         f"{min(int(cfg.background_size), len(bg_all))} 条 λ={cfg.kl_lambda} "
                         f"every={cfg.kl_every} tokens<={cfg.background_tokens}")

        if getattr(cfg, "full_qlamt", False) and cfg.graft_ste:
            # GLM 开跑前确认：step0 断言（初始化 graft 行的固定-d0 有效权重严格等于 V4 基座）
            from qlamt.packed import quantize_rows_fixed, dequant_rows as _dqr
            worst = 0.0
            for n in self.names:
                mod = self._mod(n)
                if mod.graft_w is None or getattr(mod, "graft_d0", None) is None:
                    continue
                base_rows = _dqr(mod.codes, mod.scales, mod.graft_rows, mod.in_features,
                                 torch.float32, mod.signs, None)
                eff = quantize_rows_fixed(mod.graft_w.detach().float(), mod.signs, mod.graft_d0)
                worst = max(worst, float((eff - base_rows).abs().max()))
            if worst > 1e-4:
                raise RuntimeError(f"[step0] graft 初始化 != V4 基座: maxdiff={worst:.3g}")
            self.log(f"[step0] 断言通过：graft 初始化有效权重 == V4 基座（maxdiff={worst:.2g}）")

        opt = torch.optim.AdamW(params, lr=cfg.lr,
                                betas=(float(cfg.beta1), float(cfg.beta2)),
                                weight_decay=(0.0 if cfg.graft_ste else cfg.weight_decay))
        import math
        def lr_lambda(step):
            if step < cfg.warmup_steps:
                return (step + 1) / max(1, cfg.warmup_steps)
            t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
            if cfg.lr_schedule == "linear": return 1.0 - t
            if cfg.lr_schedule == "cosine": return 0.5 * (1 + math.cos(math.pi * t))
            return 1.0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        # 打乱一次（固定种子），再按 pair_offset 从不同位置开始，
        # 否则分段训练每段都只训到列表最前面的 replay 样本。
        import random as _rnd
        _rnd.Random(cfg.seed).shuffle(enc_pairs)
        self.model.train()
        self.model.zero_grad(set_to_none=True)   # GLM 确认 4：清掉 locate 可能留下的 graft_w.grad
        best, bad, ema = None, 0, None
        self.stop_info = None
        hist = []
        pair_idx = int(getattr(cfg, 'pair_offset', 0) or 0)
        for s in range(1, cfg.steps + 1):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            ce_sum = 0.0
            for _ in range(max(1, cfg.grad_accum)):
                ids, labels, k_tok, k_w = enc_pairs[pair_idx % len(enc_pairs)]
                pair_idx += 1
                ce_i = self._ce(ids.unsqueeze(0), labels.unsqueeze(0), k_tok, k_w)
                (ce_i / max(1, cfg.grad_accum)).backward()
                ce_sum += float(ce_i.item())
            ce = ce_sum / max(1, cfg.grad_accum)
            kl_val = 0.0
            if bg_all is not None and (s % cfg.kl_every == 0):
                import random as _rr
                rng = _rr.Random(int(cfg.seed) * 100003 + s)
                n_sel = min(int(cfg.background_size), len(bg_all))
                idx = rng.sample(range(len(bg_all)), n_sel)
                sel_texts = [bg_all[i] for i in idx]
                base_sel = base_bg[idx]
                parts = self._bg_last_logp(sel_texts, grad=True)
                n_bg = max(1, sum(x.shape[0] for x in parts))
                off = 0
                for cur in parts:
                    c = cur.shape[0]
                    base = base_sel[off:off + c].to(cur.device)
                    off += c
                    k_i = (base.exp() * (base - cur)).sum(dim=-1).mean()
                    (cfg.kl_lambda * k_i * (c / n_bg)).backward()
                    kl_val += float(k_i.detach().item()) * c / n_bg
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step(); sched.step()
            if cfg.graft_ste:
                # GLM 复审：固定 d0 时每步后把 latent 折叠值夹回 [-d0, d0]
                try:
                    from qlamt.packed import clamp_rows_fixed
                    with torch.no_grad():
                        for n in self.names:
                            mod = self._mod(n)
                            if mod.graft_w is None or getattr(mod, "graft_d0", None) is None:
                                continue
                            mod.graft_w.data.copy_(clamp_rows_fixed(
                                mod.graft_w.detach().float(), mod.signs, mod.graft_d0).to(mod.graft_w.dtype))
                except Exception:
                    pass
            ratio = 0.0
            if cfg.guard_ratio > 0 and (s % cfg.guard_every == 0):
                with torch.no_grad():
                    for n, wb in base_vals.items():
                        mod = self._mod(n)
                        d = mod.graft_w.detach() - wb
                        r_row = d.norm(dim=-1) / (wb.norm(dim=-1) + 1e-9)
                        over = r_row > cfg.guard_ratio
                        if over.any():
                            scale = (cfg.guard_ratio / r_row.clamp(min=1e-9)).unsqueeze(-1)
                            mod.graft_w.copy_(torch.where(over.unsqueeze(-1), wb + d * scale,
                                                          mod.graft_w.detach()))
                            r_row = r_row.clamp(max=cfg.guard_ratio)
                        ratio = max(ratio, float(r_row.max()))
            if s % cfg.log_every == 0 or s == 1:
                self.log(f"[step {s}/{cfg.steps}] ce={ce:.4f} kl={kl_val:.5f} dnorm={ratio:.3f} "
                         f"{time.time()-t0:.0f}s")
            hist.append({"step": s, "ce": ce, "kl": round(kl_val, 5), "dnorm": ratio})
            if cfg.ckpt_every > 0 and s % cfg.ckpt_every == 0:
                try:
                    ck = {}
                    for n in self.names:
                        mod = self._mod(n)
                        if mod.graft_w is None:
                            continue
                        v_lat = mod.graft_w.detach().cpu()
                        if cfg.graft_ste and getattr(mod, "graft_d0", None) is not None:
                            from qlamt.packed import quantize_rows_fixed
                            v_eff = quantize_rows_fixed(mod.graft_w.detach().float(),
                                                        mod.signs, mod.graft_d0).cpu()
                        else:
                            v_eff = v_lat
                        ck[n] = {"rows": mod.graft_rows.cpu(), "values": v_lat, "values_eff": v_eff}
                    torch.save(ck, os.path.join(self.cfg.out_dir, "graft_ckpt_step%d.pt" % s))
                except Exception:
                    pass
            if cfg.early_stop_patience > 0:
                # 轮换样本：不同 pair 的 CE 不可直接比，必须 EMA 平滑 + 最小步数下限
                ema = ce if ema is None else cfg.early_stop_ema * ema + \
                    (1 - cfg.early_stop_ema) * ce
                hist[-1]["ema"] = round(ema, 5)
                min_steps = cfg.early_stop_min_steps or max(20, int(0.4 * cfg.steps))
                if s >= min_steps:
                    if best is not None and ema >= best - 5e-4:
                        bad += 1
                        if bad >= cfg.early_stop_patience:
                            self.log(f"[early stop] {s} (ema={ema:.4f})")
                            self.stop_info = {"stopped_at": s, "reason": "early_stop",
                                              "ema": round(ema, 5)}
                            break
                    else:
                        best, bad = ema, 0
        self.model.eval()
        return hist


def run_multi(cfg, failures):
    cfg.validate()
    os.makedirs(cfg.out_dir, exist_ok=True)
    m = MultiShaper(cfg)
    rows_union = defaultdict(set)

    reuse = REUSE_ROWS
    if reuse and os.path.exists(reuse):
        rows_by_name = {k: sorted(set(int(x) for x in v))
                        for k, v in json.load(open(reuse, encoding="utf-8")).items()}
        m.log(f"[rows] 复用 {reuse}: {sum(len(v) for v in rows_by_name.values())} 行 / "
              f"{len(rows_by_name)} 模块")
    else:
        rows_by_name = None

    abl_score = {}
    frozen = {}
    if cfg.exclude_rows and os.path.exists(cfg.exclude_rows):
        for k, v in json.load(open(cfg.exclude_rows, encoding="utf-8")).items():
            frozen[k] = set(int(x) for x in v)
        m.log(f"[rows] 排除已接受行 {sum(len(v) for v in frozen.values())} 行 / {len(frozen)} 模块")
    pool = {}

    for f in failures:
        m.cur_ctx = None
        if f.get("kind") == "trajectory":
            # 轨迹：主验收点 = 最后一个 assistant 轮，上下文由模板渲染
            msgs = f["messages"]
            m.cur_tools = f.get("tools")
            m.cur_system = None
            m.cur_ctx = m.conv_ctx(m._trim_msgs(msgs, m._assistant_turns(msgs)[-1]),
                                   len(m._trim_msgs(msgs, m._assistant_turns(msgs)[-1])))
            prompt = ""
            answer = m.conv_target(msgs, m._assistant_turns(msgs)[-1])
        else:
            prompt, answer = f["prompt"], f["target_span"]
            m.cur_tools = f.get("tools")
            m.cur_system = f.get("system")
        wrong_txt = (f.get("wrong_span") or "").strip()
        if getattr(cfg, "full_qlamt", False) and not wrong_txt:
            m.log(f"[skip-no-wrong] {f.get('id')}: full_qlamt 需要 wrong_span（原版双 metric），跳过")
            continue
        try:
            ids, labels = m._encode(prompt, answer)
        except ValueError as e:
            # 超长样本（prompt+target > max_seq_len）直接跳过，不终止整轮
            m.log("[skip] %s: %s" % (f.get("id"), e))
            continue
        if cfg.skip_verify:
            # 分段训练不需要 wrong_span，省掉 4 次生成
            f.setdefault("wrong_span", "")
        else:
            probe = m.generate(prompt, n=max(16, min(cfg.verify_max_new_tokens, 32)))
            f["wrong_span"] = probe
            nll0 = m.target_nll(ids.to("cuda"), labels.to("cuda"))
            m.log(f"[probe] {f['id']}: NLL={nll0:.3f} gen={probe!r}")
        if rows_by_name is not None:
            continue
        # 长序列 locate 的整图反传是显存峰值（12GB 卡上会顶到 11.9GB），改为纯激活打分
        n_tok = len(m.tok(m._prompt(prompt), add_special_tokens=False)["input_ids"])
        t_tok = len(m.tok(answer, add_special_tokens=False)["input_ids"])
        saved_gx = cfg.use_gradxact
        if cfg.use_gradxact and (n_tok > 150 or t_tok > 128):
            cfg.use_gradxact = False
            m.log(f"[locate] {f['id']}: {n_tok}/{t_tok} tokens -> 关闭 gradxact 省显存")
        try:
            if getattr(cfg, "full_qlamt", False):
                cands = m.locate_full(prompt, wrong_txt or answer, answer)
            else:
                cands = m.locate(prompt, answer)
        except Exception as e:
            # 单条样本异常不再终止整轮（2026-12-14：locate 在个别样本上抛 TypeError）
            import traceback as _tb
            m.log("[skip-locate] %s: %s: %s" % (f.get("id"), type(e).__name__, e))
            m.log(_tb.format_exc()[-900:])
            cfg.use_gradxact = saved_gx
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            continue
        finally:
            cfg.use_gradxact = saved_gx
        # locate 的反传梯度立刻释放（否则 ablate 期间显存顶格）
        try:
            for prm in m.model.parameters():
                prm.grad = None
            import gc
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
        if frozen:
            n0 = len(cands)
            cands = [c for c in cands if c["row"] not in frozen.get(c["name"], ())]
            if len(cands) != n0:
                m.log(f"[locate] {f['id']}: 排除已接受行 {n0 - len(cands)}/{n0}")
        for c in cands:
            _k = (c["name"], c["row"])
            _s = c.get("score", 0.0)
            if _k not in pool or _s > pool[_k]:
                pool[_k] = _s
        # 长 prompt（>150 tokens）默认跳过精确消融，直接按一阶归因分数排序；
        # ablate_long=True 时对长 prompt 也做完整消融（2026-12-15：之前 CTF 样本 95% 跳过了 A 步）
        if ((n_tok > 150 or t_tok > 128) and not getattr(cfg, "ablate_long", False)
                and not getattr(cfg, "full_qlamt", False)):
            # 跨层按分数取。原来按层顺序截断，行会全挤在最前面的层。
            # 每模块限流，避免 16 个失败都指向同一批行、并集只有十几行。
            per_mod = max(12, cfg.min_rows // 16)
            n_keep = max(cfg.min_rows // len(failures), 12)
            ranked = sorted(cands, key=lambda c: c.get("score", 0.0), reverse=True)
            kept, _seen, _modc = [], set(), {}
            for c in ranked:
                key = (c["name"], c["row"])
                if key in _seen:
                    continue
                if _modc.get(c["name"], 0) >= per_mod:
                    continue
                _seen.add(key)
                _modc[c["name"]] = _modc.get(c["name"], 0) + 1
                kept.append(c)
                if len(kept) >= n_keep:
                    break
            m.log(f"[ablate] {f['id']}: prompt {n_tok} / target {t_tok} tokens, 跳过精确消融 -> {len(kept)} rows")
        else:
            top = cands[: cfg.ablate_candidates]
            try:
                if getattr(cfg, "full_qlamt", False):
                    # 原版 A 步：组消融 + 二分 + 阈值（有 wrong_span 时用 target+wrong 双 metric）
                    kept = m.ablate_full(prompt, answer, top,
                                         wrong=f.get("wrong_span") or "")
                else:
                    kept, _ = m.ablate_filter(prompt, answer, top)
            except Exception as e:
                import traceback as _tb
                m.log("[skip-ablate] %s: %s: %s" % (f.get("id"), type(e).__name__, e))
                m.log(_tb.format_exc()[-900:])
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            if (not getattr(cfg, "full_qlamt", False)
                    and len(kept) < cfg.min_rows // len(failures)):
                seen_names = {(c["name"], c["row"]) for c in kept}
                for c in cands[cfg.ablate_candidates:]:
                    if (c["name"], c["row"]) in seen_names:
                        continue
                    kept.append(c)
                    if len(kept) >= cfg.min_rows // len(failures):
                        break
        for c in kept:
            rows_union[c["name"]].add(c["row"])
            if getattr(cfg, "full_qlamt", False):
                _k = (c["name"], int(c["row"]))
                _a = abs(float(c.get("ablate_delta", 0.0)))
                if _a > abl_score.get(_k, -1.0):
                    abl_score[_k] = _a
        m.log(f"[ablate] {f['id']}: {len(kept)} rows")
        try:
            json.dump({k: sorted(v) for k, v in rows_union.items()},
                      open(os.path.join(cfg.out_dir, "rows_partial.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
        except Exception:
            pass
        # 释放上一轮 locate/ablate 的梯度与显存碎片
        try:
            for prm in m.model.parameters():
                prm.grad = None
            import gc
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass

    m.cur_ctx = None
    if rows_by_name is None:
        if getattr(cfg, "full_qlamt", False):
            # 完整移植：只保留消融确认的行（不用未消融候选池补足），按 |Δm| 截到 max_rows
            flat = sorted(((abl_score.get((n, r), 0.0), n, r)
                           for n, rs in rows_union.items() for r in rs), reverse=True)
            tot = len(flat)
            if tot > cfg.max_rows:
                flat = flat[: cfg.max_rows]
                m.log(f"[rows-full] 消融确认并集 {tot} -> 按 |Δm| 截 {cfg.max_rows}")
            trimmed = defaultdict(set)
            for _s, n, r in flat:
                trimmed[n].add(r)
            rows_by_name = {k: sorted(v) for k, v in trimmed.items()}
            m.log(f"[rows-full] 并集 {len(flat)} 行 / {len(rows_by_name)} 模块")
        else:
            have = {(n, r) for n, rs in rows_union.items() for r in rs}
            # 2026-12-14：补在 min_rows 只能保底；行嫁接的容量实验需要能补到 max_rows。
            # 目标取 max_rows，池子不够时自然停在池子大小。
            if len(have) < cfg.max_rows and pool:
                rest = sorted(((s, k) for k, s in pool.items() if k not in have), reverse=True)
                for s, (n, r) in rest:
                    if frozen and r in frozen.get(n, ()):
                        continue
                    rows_union[n].add(r)
                    have.add((n, r))
                    if len(have) >= cfg.max_rows:
                        break
                m.log(f"[rows] 候选池按分数补足到 {len(have)} 行（目标 {cfg.max_rows}）")
            rows_by_name = {k: sorted(v) for k, v in rows_union.items()}
            tot = sum(len(v) for v in rows_by_name.values())
            if tot > cfg.max_rows:
                trimmed = defaultdict(set)
                for s, n, r in sorted(((pool.get((n, r), 0.0), n, r)
                                       for n, rs in rows_by_name.items() for r in rs), reverse=True)[:cfg.max_rows]:
                    trimmed[n].add(r)
                rows_by_name = {k: sorted(v) for k, v in trimmed.items()}
                m.log(f"[rows] 超过 max_rows，按分数裁剪 {tot} -> {cfg.max_rows}")
            m.log(f"[rows] 并集 {sum(len(v) for v in rows_by_name.values())} 行 / {len(rows_by_name)} 模块")
        try:
            # rows_partial.json 是循环中的中间态；最终行集必须回写，供下游过滤/复用
            json.dump({k: sorted(v) for k, v in rows_by_name.items()},
                      open(os.path.join(cfg.out_dir, "rows_partial.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        except Exception:
            pass
    if not rows_by_name:
        raise RuntimeError("no rows")

    if getattr(cfg, "select_only", False):
        try:
            json.dump({k: sorted(v) for k, v in rows_by_name.items()},
                      open(os.path.join(cfg.out_dir, "rows_selected.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        except Exception:
            pass
        m.log(f"[select-only] rows={sum(len(v) for v in rows_by_name.values())} / {len(rows_by_name)} modules")
        return {"pass": False, "verify": {}, "version": None}

    m.materialize(rows_by_name, cfg.out_dir)
    m.graft(rows_by_name, from_hf=cfg.graft_from_hf)
    if INIT_GRAFT and os.path.exists(INIT_GRAFT):
        ck = torch.load(INIT_GRAFT, weights_only=False)
        n = 0
        for name, rec in ck.items():
            mod = m._mod(name)
            if mod is None:
                continue
            rows = [int(r) for r in rec["rows"].tolist()]
            # GLM 确认 3：续训恢复 latent values（不是 values_eff，否则半阈值内位移丢失）
            vals = rec["values"].float().cuda()
            mod.set_graft(rows, values=vals)
            mod.graft_ste = bool(getattr(cfg, "graft_ste", True))
            if mod.graft_ste:
                from qlamt.packed import graft_scale0_from_scales
                idx = torch.as_tensor(mod.graft_rows, dtype=torch.long, device=mod.scales.device)
                mod.graft_d0 = graft_scale0_from_scales(mod.scales[idx]).to(mod.codes.device)
            else:
                mod.graft_d0 = None
            n += 1
        m.log(f"[init-graft] 从 {INIT_GRAFT} 恢复 {n} 个模块")
    hist = m.train_multi(failures)

    graft_dump = {}
    for n in rows_by_name:
        mod = m._mod(n)
        v_lat = mod.graft_w.detach().cpu()
        if getattr(mod, "graft_ste", True) and getattr(mod, "graft_d0", None) is not None:
            from qlamt.packed import quantize_rows_fixed
            v_eff = quantize_rows_fixed(mod.graft_w.detach().float(),
                                        mod.signs, mod.graft_d0).cpu()
        else:
            v_eff = v_lat
        graft_dump[n] = {"rows": mod.graft_rows.cpu(), "values": v_lat, "values_eff": v_eff}
    torch.save(graft_dump, os.path.join(cfg.out_dir, "graft_trained.pt"))

    if cfg.skip_verify:
        m.log("[skip-verify] 分段训练：本段只存检查点，不验收/不写版本")
        json.dump({"failures": failures, "rows": rows_by_name, "history": hist,
                   "stop": getattr(m, "stop_info", None), "verify": {}, "version": None},
                  open(os.path.join(cfg.out_dir, "report.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return {"pass": False, "verify": {}, "version": None}

    results = {}
    all_pass = True
    for f in failures:
        v = m.verify(f)
        results[f["id"]] = v
        all_pass = all_pass and v["pass"]
    m.log(f"[verify] 全部通过={all_pass} " + json.dumps(
        {k: round(v["fix_ratio"], 3) for k, v in results.items()}, ensure_ascii=False))

    wb = None
    if cfg.writeback and all_pass:
        wb = m.writeback(cfg.out_dir)
        if wb["flips"] > 0:
            n = m.apply_updated(cfg.packed_dir, wb["path"],
                                os.path.join(cfg.model_path, "model.safetensors.index.json"))
            m.log(f"[apply] {n} modules")
        else:
            m.log("[apply] 无 trit 翻转，跳过")

    book = VersionBook(cfg.versions_root)
    man = book.commit(cfg.out_dir, {"id": "multi", "failures": [f["id"] for f in failures]},
                      rows_by_name,
                      {"pass": all_pass, "fix": {k: v["fix_ratio"] for k, v in results.items()},
                       "flips": (wb or {}).get("flips", 0)})
    m.log(f"[version] {man['version']} -> {man['status']}")
    json.dump({"failures": failures, "rows": rows_by_name, "history": hist,
               "stop": getattr(m, "stop_info", None),
               "verify": results, "version": man}, open(os.path.join(cfg.out_dir, "report.json"),
                                                        "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return {"pass": all_pass, "verify": results, "version": man}


def render_target(m, ctx, msg):
    """把 assistant 消息渲染成 target 串（与 conv_target 同口径）。"""
    kw = {}
    if getattr(m, "cur_tools", None):
        kw["tools"] = m.cur_tools
    ctxs = m.tok.apply_chat_template(m._norm_msgs(ctx), tokenize=False,
                                     add_generation_prompt=True,
                                     enable_thinking=False, **kw)
    full = m.tok.apply_chat_template(m._norm_msgs(list(ctx) + [msg]), tokenize=False,
                                     add_generation_prompt=False,
                                     enable_thinking=False, **kw)
    if not full.startswith(ctxs):
        raise ValueError("模板渲染的上下文与全文不一致")
    return full[len(ctxs):].replace("<|im_end|>", "").rstrip()


def _build_replay_enc(m, failures, ctx_budget):
    enc = []
    for f in failures:
        if f.get("kind") == "trajectory":
            # CTF 轨迹回放：每个 assistant 轮一条，上下文按预算裁剪
            msgs = f["messages"]
            m.cur_tools = f.get("tools")
            flags = f.get("train_turns")
            for j, k in enumerate(m._assistant_turns(msgs)):
                if flags is not None and j < len(flags) and not flags[j]:
                    continue
                cm = m._trim_msgs(msgs, k)
                m.cur_ctx = m.conv_ctx(cm, len(cm))
                try:
                    i_, l_ = m._encode_pairs([("", m.conv_target(msgs, k))])
                except ValueError:
                    continue
                enc.append((i_[0].to("cuda"), l_[0].to("cuda"),
                            f.get("prefix_tokens"), f.get("prefix_weight")))
            continue
        k = f.get("prefix_tokens")
        w = f.get("prefix_weight")
        m.cur_tools = f.get("tools")
        m.cur_system = f.get("system")
        i_, l_ = m._encode_pairs([(f["prompt"], f["target_span"])])
        enc.append((i_[0].to("cuda"), l_[0].to("cuda"), k, w))
    m.cur_tools = m.cur_system = m.cur_ctx = None
    return enc


def _pair_ce(m, ids, labels, k_tok, k_w):
    return m._ce(ids.unsqueeze(0), labels.unsqueeze(0), k_tok, k_w)


def run_pairs(cfg, replay_failures):
    import random as _random
    os.makedirs(cfg.out_dir, exist_ok=True)
    m = MultiShaper(cfg)
    pairs = [json.loads(l) for l in open(cfg.pairs_file, encoding="utf-8") if l.strip()]
    train_p = [p for p in pairs if not p.get("holdout")]
    hold_p = [p for p in pairs if p.get("holdout")]
    m.log("[pairs] 总数 %d（训练 %d / 留出 %d）" % (len(pairs), len(train_p), len(hold_p)))
    if not train_p:
        raise RuntimeError("没有训练配对")

    replay = _build_replay_enc(m, replay_failures, cfg.ctx_budget)
    m.log("[pairs] replay %d 条" % len(replay))

    def _call_span(target):
        """返回工具调用片段在 target 里的字符区间；找不到则返回 None。"""
        a = target.find("<tool_call>")
        if a < 0:
            a = target.find("<function=")
        if a < 0:
            return None
        b = target.find("</tool_call>", a)
        b = len(target) if b < 0 else b + len("</tool_call>")
        return a, b

    def _mask_to_call(labels, target, full_ctx_len):
        """把 labels 里工具调用之外的 token 置 -100（只训命令的选择）。"""
        span = _call_span(target)
        if span is None:
            return labels
        pre = m.tok(target[:span[0]], add_special_tokens=False)["input_ids"]
        call = m.tok(target[:span[1]], add_special_tokens=False)["input_ids"]
        n_pre, n_call = len(pre), len(call) - len(pre)
        if n_call <= 0:
            return labels
        lab = labels.clone()
        start = full_ctx_len + n_pre
        end = start + n_call
        start = max(0, min(start, lab.shape[1]))
        end = max(start, min(end, lab.shape[1]))
        lab[0, :start] = -100
        lab[0, end:] = -100
        if int((lab[0] != -100).sum()) == 0:
            return labels
        return lab

    def enc_pair(p):
        ctx = p["ctx"]
        m.cur_tools = p.get("tools")
        ctx = m._trim_msgs(ctx, len(ctx))
        m.cur_ctx = m.conv_ctx(ctx, len(ctx))
        tc = render_target(m, ctx, p["chosen"])
        tr = render_target(m, ctx, p["rejected"])
        ic, lc = m._encode("", tc)
        ir, lr = m._encode("", tr)
        if cfg.pair_mask_calls:
            n_ctx = int((lc[0] != -100).nonzero()[0]) if (lc[0] != -100).any() else 0
            try:
                lc = _mask_to_call(lc, tc, n_ctx)
                lr = _mask_to_call(lr, tr, int((lr[0] != -100).nonzero()[0]) if (lr[0] != -100).any() else 0)
            except Exception as e:
                m.log("[pairs] mask 失败 %s: %r" % (p.get("id"), e))
        return (ic[0].to("cuda"), lc[0].to("cuda"), ir[0].to("cuda"), lr[0].to("cuda"),
                p.get("prefix_tokens", cfg.prefix_tokens), p.get("prefix_weight", cfg.prefix_weight))

    train_enc, hold_enc = [], []
    for p in train_p:
        try:
            train_enc.append(enc_pair(p))
        except ValueError as e:
            m.log("[pairs] 跳过 %s: %r" % (p.get("id"), e))
    for p in hold_p:
        try:
            hold_enc.append(enc_pair(p))
        except ValueError:
            pass
    m.cur_tools = m.cur_ctx = None
    m.log("[pairs] 编码完成 训练 %d / 留出 %d" % (len(train_enc), len(hold_enc)))
    if not train_enc:
        raise RuntimeError("没有可用配对")

    rows_by_name = {k: sorted(set(int(x) for x in v))
                    for k, v in json.load(open(REUSE_ROWS, encoding="utf-8")).items()}
    m.log("[rows] 复用 %s: %d 行 / %d 模块" % (
        REUSE_ROWS, sum(len(v) for v in rows_by_name.values()), len(rows_by_name)))
    m.materialize(rows_by_name, cfg.out_dir)
    m.graft(rows_by_name, from_hf=False)
    if INIT_GRAFT and os.path.exists(INIT_GRAFT):
        ck = torch.load(INIT_GRAFT, weights_only=False)
        n = 0
        for name, rec in ck.items():
            mod = m._mod(name)
            if mod is None:
                continue
            mod.set_graft([int(r) for r in rec["rows"].tolist()],
                          values=rec["values"].float().cuda())
            mod.graft_ste = bool(getattr(cfg, "graft_ste", True))
            if mod.graft_ste:
                from qlamt.packed import graft_scale0_from_scales
                idx = torch.as_tensor(mod.graft_rows, dtype=torch.long, device=mod.scales.device)
                mod.graft_d0 = graft_scale0_from_scales(mod.scales[idx]).to(mod.codes.device)
            else:
                mod.graft_d0 = None
            n += 1
        m.log("[init-graft] 恢复 %d 个模块" % n)

    params, base_vals = [], {}
    from qlamt.packed import dequant_rows
    for n in m.names:
        mod = m._mod(n)
        if mod.graft_w is None:
            continue
        params.append(mod.graft_w)
        base_vals[n] = dequant_rows(mod.codes, mod.scales, mod.graft_rows, mod.in_features,
                                    torch.float32, mod.signs, mod.H).detach()
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    m.model.train()

    rng_ = _random.Random(cfg.seed)
    order_p = list(range(len(train_enc)))
    rng_.shuffle(order_p)
    p_ptr = int(getattr(cfg, "pair_offset", 0) or 0)
    r_ptr = 0
    hist = []
    lam, beta, margin = cfg.pair_lambda, cfg.pair_beta, cfg.pair_margin

    def hold_gap():
        if not hold_enc:
            return None
        eval_set = hold_enc
        if len(hold_enc) > 20:
            step = max(1, len(hold_enc) // 20)
            eval_set = hold_enc[::step][:20]
        with torch.no_grad():
            gaps = []
            for (ic, lc, ir, lr, k, w) in eval_set:
                ce_c = float(_pair_ce(m, ic, lc, k, w))
                ce_r = float(_pair_ce(m, ir, lr, k, w))
                gaps.append(ce_r - ce_c)
        return sum(gaps) / len(gaps)

    for st in range(1, cfg.steps + 1):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        kind = "replay" if (st % 10) in (1, 2, 3, 4) else "pair"
        if kind == "replay" or not train_enc:
            if replay:
                ces = []
                for _ in range(max(1, cfg.grad_accum)):
                    ids, labels, k, w = replay[r_ptr % len(replay)]
                    r_ptr += 1
                    ce = _pair_ce(m, ids, labels, k, w)
                    (ce / max(1, cfg.grad_accum)).backward()
                    ces.append(float(ce.item()))
                ce_show = sum(ces) / len(ces)
            else:
                ce_show = 0.0
            detail = ""
        else:
            ic, lc, ir, lr, k, w = train_enc[order_p[p_ptr % len(order_p)]]
            p_ptr += 1
            ce_c = _pair_ce(m, ic, lc, k, w)
            # rejected 只算数值，不建图（12GB 卡上两个前向图会 OOM）
            with torch.no_grad():
                ce_r_val = float(_pair_ce(m, ir, lr, k, w).item())
            gap_val = ce_r_val - float(ce_c.item())
            z = -beta * (gap_val - margin)
            sp = torch.nn.functional.softplus(torch.tensor(z, device=ce_c.device))
            loss = ce_c + lam * sp
            loss.backward()
            ce_show = float(ce_c.item())
            detail = " ce_r=%.3f gap=%+.3f" % (ce_r_val, gap_val)
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        ratio = 0.0
        if cfg.guard_ratio > 0 and st % cfg.guard_every == 0:
            with torch.no_grad():
                for n, wb in base_vals.items():
                    mod = m._mod(n)
                    d = mod.graft_w.detach() - wb
                    r_row = d.norm(dim=-1) / (wb.norm(dim=-1) + 1e-9)
                    over = r_row > cfg.guard_ratio
                    if over.any():
                        scale = (cfg.guard_ratio / r_row.clamp(min=1e-9)).unsqueeze(-1)
                        mod.graft_w.copy_(torch.where(over.unsqueeze(-1), wb + d * scale,
                                                      mod.graft_w.detach()))
                        r_row = r_row.clamp(max=cfg.guard_ratio)
                    ratio = max(ratio, float(r_row.max()))
        if st % cfg.log_every == 0 or st == 1:
            m.log("[pair step %d/%d] %s ce=%.4f%s dnorm=%.3f %.0fs" % (
                st, cfg.steps, kind, ce_show, detail, ratio, time.time() - t0))
        rec = {"step": st, "kind": kind, "ce": ce_show, "dnorm": ratio}
        hist.append(rec)
        if hold_enc and st % 10 == 0:
            g = hold_gap()
            m.log("[holdout] step %d gap=%+.4f" % (st, g))
            hist[-1]["holdout_gap"] = g

    m.model.eval()
    torch.save({n: {"rows": m._mod(n).graft_rows.cpu(),
                    "values": m._mod(n).graft_w.detach().cpu()}
                for n in m.names if m._mod(n).graft_w is not None},
               os.path.join(cfg.out_dir, "graft_trained.pt"))
    json.dump({"pairs": len(train_p), "holdout": len(hold_p), "history": hist},
              open(os.path.join(cfg.out_dir, "report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    m.log("[pairs] 完成 -> %s/graft_trained.pt" % cfg.out_dir)
    return {"pass": True, "history": hist}



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", default="", help="逗号分隔的 failure json 列表")
    ap.add_argument("--failures-file", default="", help="每行一个 failure json 路径（避免命令行超长）")
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--rows", default="", help="复用已筛选的行集 json")
    ap.add_argument("--init-graft", default="", help="从检查点继续训练")
    ap.add_argument("--pairs", default="", help="配对训练 jsonl（给了就走 run_pairs）")
    a = ap.parse_args()
    cfg = PackedConfig.load(a.config).apply_overrides(a.set).validate()
    os.makedirs(cfg.out_dir, exist_ok=True)
    lock = os.path.join(cfg.out_dir, "run.lock")
    if os.path.exists(lock):
        age = time.time() - os.path.getmtime(lock)
        if age < 6 * 3600:
            print("another instance holds the lock (%s, %.0fs), exit" % (lock, age))
            sys.exit(0)
        os.remove(lock)
    open(lock, "w").write(str(os.getpid()))
    import atexit
    atexit.register(lambda: os.path.exists(lock) and os.remove(lock))
    frac = float(os.environ.get("QLAMT_VRAM_FRAC", "0") or 0)
    if frac > 0:
        torch.cuda.set_per_process_memory_fraction(min(frac, 0.98), 0)
        print("[gpu] allocator cap %.2f of total (clean OOM instead of driver stress)" % frac,
              flush=True)
    if a.failures_file:
        paths = [l.strip() for l in open(a.failures_file, encoding="utf-8") if l.strip()]
    else:
        paths = [p.strip() for p in a.failures.split(",") if p.strip()]
    if not paths:
        raise SystemExit("no failures")
    fs = [json.load(open(p, encoding="utf-8")) for p in paths]
    globals()["REUSE_ROWS"] = a.rows
    globals()["INIT_GRAFT"] = a.init_graft
    globals()["PAIRS_FILE"] = a.pairs
    if a.pairs:
        cfg.pairs_file = a.pairs
        globals()["REUSE_ROWS"] = a.rows
        globals()["INIT_GRAFT"] = a.init_graft
        rep = run_pairs(cfg, fs)
    else:
        rep = run_multi(cfg, fs)
    ver = (rep.get("version") or {}).get("version")
    print("DONE pass=%s version=%s" % (rep["pass"], ver))
