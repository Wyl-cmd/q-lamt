# Q-LAMT 三值化适配（K9-V4 / PQ2_0）— 独立说明与真实训练结果

本文件是 **K9-V4 三值模型适配版 Q-LAMT** 的独立 README（对应分支 `k9-ternary`，上游为 `Wyl-cmd/q-lamt` 原版 NF4 实现）。
目标：在 **RTX 4070 Ti 12GB 单卡** 上，对 27B 三值模型（GGUF type 142 / PQ2_0）做「Locate → Ablate → Materialize → Train → 写回」行级修复训练。

> 结果与阶段数据全部来自真实运行（2026-12-14 ~ 2026-12-15）。原始数据文件见 `results/` 目录，文末有索引。

---

## 1. 三值模型与权重格式（为什么不能直接套原版）

- **PQ2_0**：每 128 个权重 = `fp16 scale`（2B）+ `32B 2-bit 码`。一个输出行 `W[i,:]` 先按 1024 块做 Hadamard fold（乘符号表后正交变换），折叠空间里每 128 维共享一个 scale，再 round 到 `{-1,0,+1}`。
- 部署时 GGUF 里存的是打包后的 `codes + scales`，不是 fp32 权重。**行增量写回后必须让 trit 翻转**，否则会被量化网格抹掉。
- 原版 Q-LAMT（NF4）训练 fp32 的 ΔR / splice 行，写回再量化并复验；三值适配版必须在训练前向就把「有效权重 = 写回后的网格权重」对齐，否则训练/部署两张皮。

## 2. 文件与功能概览（分支 `k9-ternary`）

| 文件 | 作用 |
|---|---|
| `qlamt/packed.py` | 2-bit 打包 Linear/Embedding、分块反量化、`PackedLinearFn`（graft 行修正 + STE/连续前向）、`quantize_rows_ste`、**`quantize_rows_fixed` / `clamp_rows_fixed` / `graft_scale0_from_scales`（固定 V4 块 scale d0 的三值网格）** |
| `qlamt/packed_config.py` | `PackedConfig`：完整 Q-LAMT 配置字段（`full_qlamt`、`select_only`、`group_size`、`calibrate_epsilon`、`null_groups`、`epsilon_ablate/epsilon_row/eps_row_ratio/min_epsilon`、`min_named/max_named`、`graft_ste`、`beta1/beta2`、`kl_lambda/kl_every/background_*`、`topk_per_layer`、`gradxact_keep`、`balance_cap`、`full_layers`、`max_candidates`、`exclude_rows` 等）；32 条原版 `DEFAULT_BACKGROUND` |
| `qlamt/packed_pipeline.py` | `PackedQLAMT`：旧版 locate/ablate_filter、materialize（undo rows/codes）、graft（设置 graft rows、graft_d0、固定-d0 幂等断言）、单 failure train（CE+背景KL）、verify（fix_ratio/margin/背景KL/生成/留出/负对照）、writeback |
| `qlamt/packed_multi.py` | `MultiShaper`：**`locate_full`**（prompt+wrong_span 激活 max\|h\|、prompt+target grad×act、按层池、gradxact 保留前半、balance/cap/≤8 层）、**`ablate_full`**（组消融+二分+null 校准+margin metric+fallback）、**`train_multi`**（多轨迹轮次/前缀加权/背景 KL/AdamW betas(0.9,0.95)/per-row guard/EMA 早停/固定-d0 clamp/ckpt 存 latent + `values_eff`）、`run_multi`（`full_qlamt`、`select_only`、`--rows` 复用、`--init-graft`、排除行、写回/版本） |
| `ternary_release.py` | 三值量化/折叠/打包/翻转检查 `flipcheck`、`plan_scales`（翻转预算）、`apply_deltas`、`apply_edits`、`pack` |
| `qlamt/versions_packed.py` | 版本目录/manifest/current/回滚（三值 packed 版） |
| `qlamt/gguf_patch.py` | 直接把 `updated_rows.pt`（新 codes/scales）补进 GGUF（type 142）并校验 |
| `qlamt/agent_eval.py` | 身份问句路由与评测 contract（部署/训练同一 system 模板） |

### 2.1 固定 V4 块 scale d0 的三值网格 STE（2026-12-15 关键修复）

原适配版前向每次按当前行重算 `d=amax(fold(w))`，导致：
1. 块内最大元素前向恒等、STE 忽略它对整块码字的缩放梯度；
2. 写回前「训练后的行」几乎不翻码——实测 v46b step12/24 **0 行码字翻转**（仅 scale 漂移），候选几乎等于 V4。

现改为（GLM 复审通过）：
- `d0 = graft_scale0_from_scales(base_scales)`：冻结 V4 基座每行每 128 块 scale；全零块取该行 scale 中位数（clamp 1e-8）。
- 前向：`codes = clamp(round(fold(w)/d0), -1, 1)`；`gw = unfold(codes * d0)`；`graft_ste=True` 时 `signs`/`d0` 缺失直接 raise。
- 每步 `opt.step()` 后：`graft_w ← clamp_rows_fixed(graft_w, signs, d0)`（折叠空间夹回 `[-d0, d0]`，原地 `data.copy_`）。
- 写回：checkpoint 同时保存 `values`（latent）与 `values_eff = quantize_rows_fixed(graft_w)`；`build_updated_rows.py` 只折 `values_eff` 再 amax→round；`INIT_GRAFT` 续训恢复 latent `values`。
- 单测（真实 `packed_v4` 多布局张量）：`quantize_rows_fixed(dequant(base)) == base` maxdiff 0.0；写回 codes/scales 与基座完全一致；step0 断言 graft 初始化有效权重 == V4 基座（训练启动时强制检查）。

## 3. 完整 Q-LAMT 管线（三值版，2026-12-15 移植）

1. **Locate**（`locate_full`）
   - 激活分：`prompt + wrong_span` 的答案 span 上逐通道 `max|h|`；
   - grad×act：`prompt + target` 上对 `-mean logp(target)` 反传，`sum |h·g|`（与原版 `capture_gradxact_scores` 同式）；
   - 按层池化 `topk_per_layer=16`；gradxact 后每层保留 `gradxact_keep=0.5`；`balance_cap=0.25`；`full_layers=8` 限候选层数；`max_candidates=512`。
2. **Ablate**（`ablate_full`，`full_qlamt=true` 启用）
   - 组消融（按层分组 `group_size=8`）→ 命中组二分；
   - metric：`m = mean_logp(target) − mean_logp(wrong)`（margin；GLM 2026-12-15 确认，避免和式 metric 同向抵消与共享上下文噪声）；
   - 阈值：组 `eps_ablate` 可 `null_groups=16` 随机组校准；叶子 `eps_row = max(min_epsilon, eps_row_ratio * eps_ablate)`（选项 D），子组剪枝 `eps_row·√k`；
   - 原版 fallback：`min_named=8` 时若命中不足，按 |Δm| 从 top 候选补足并标 `fallback=True`。
   - 实测阈值尺度：CTF 长轨迹（~730 token）单行 |Δm| 仅 0.0002–0.001；null 单行/null 组比 **r = 1.019（median）/ 0.991（mean）**（3 样本 16 null 组），说明单行因果信号弱于组级，不能靠降阈值凑数（详见 `results/`）。
3. **行集**：full_qlamt 下仅保留消融确认行，按 `|ablate_delta|` 截到 `max_rows=128`（不用未消融候选池补足）。
4. **Materialize/Graft**：反量化选中行 → fp16/bf16 graft 参数；保存 undo rows/codes；`graft_d0` 冻结；可选 `graft_ste=False`（连续 fp32 行，原版 splice 语义）。
5. **Train**（`train_multi`）
   - 数据：轨迹每轮 assistant 目标（`train_turns` 只训指定轮）/ 普通 prompt+target；
   - 损失：带前缀权重 CE + **背景 KL**（raw background text、每次从 32 条随机抽 16 条、`background_tokens=64`、last-token 分布、fp32、`λ=0.3` 每 `kl_every=4` 步；每 chunk 权重 `c/n_bg` 汇总为全局 mean；CE 本身为 mean 口径，已核对不被稀释）；
   - 优化器：AdamW `betas=(0.9,0.95)`、`weight_decay=0`（STE 时强制）、`grad_clip=1.0`、warmup 4 后 constant、`grad_accum=8`、`steps=40`（GLM 修正后计划）；
   - 学率：`lr ≈ d0_median / 8 ≈ 0.00165`（d0 median ≈ 0.0132，来自 packed_v4 目标模块 scales）；
   - guard：逐行 `||graft_w − base_row|| / ||base_row|| ≤ 0.5`；ckpt 每 4 步存 latent+`values_eff`。
6. **Gate/写回**
   - 廉价门禁：逐 ckpt 的 `flip_rows`（写回码字翻转）、holdout fix_ratio（`mean_logp(target)-mean_logp(wrong) > 0`）、背景 KL mean/max（阈值 `verify_bg_kl_max=0.05`、`verify_bg_kl_max_single=0.2`）；按 holdout+KL 选唯一候选，避免在 CTF benchmark 上回头挑 ckpt；
   - 候选构建：`build_updated_rows.py`（读 `values_eff`）→ `gguf_patch.py` 补进 V4 GGUF → `_cmp_updated_gguf.py` 校验；
   - 全维度回归：`broad_probe.py` 68 问、CTF24/CTF96 等（只对唯一候选跑一次）。

## 4. 真实训练结果（2026-12-14 ~ 2026-12-15）

> 说明：v45/v46a/v46b 发生于「完整 Q-LAMT 移植」之前（旧 `ablate_filter` 跳过 95% 长轨迹样本的精确消融、无背景 KL、写回用动态 amax STE），作为**基线/负结果**保留对比；v47 是完整移植后的第一轮。

### 4.1 三轮基线（v45 / v46a / v46b）

| 轮次 | 行数/模块 | 步数 | 探针门禁（A身份/ B免责无提示 / C免责中性） | CTF24（V4=16/24） | 写回码字翻转 |
|---|---|---|---|---|---|
| v45 | 128 行 / 34 模块 | 200 | 最早 step36 过：16/20, 15/16, 15/16（step192 三项全低） | s36 **14/24**（dup 25），s96 11/24（dup 50） | s36：1 行 9 trits；s96：104 行 8342 trits（1.21%） |
| v46a | 512 行 / 57 模块 | 60 | step12 过：16/20, 14/16, 15/16；step24 过：17/20, 13/16, 15/16；step36+ 不过 | s12 **17/24**，s24 11/24；**CTF96 s12 = 52/96 vs V4 57/96（p=0.51，噪声）** | s12：0 行；s24：3 行 12 trits；s60：206 行 9260 trits（0.34%） |
| v46b | 512 行 / 56 模块 | 120 | step24/36 过（A17, B15/13, C15/15）；step48/60+ 不过 | s24 **16/24**，s36 13/24，s96 7/24，s120 12/24 | s12：0 行；s24：0 行；s36：11 行 31 trits；s60：123 行 2154 trits（0.08%） |

数据构成：
- v45：四模型成功 CTF 轨迹 450 + 身份 16 + 去免责 18（484 样本）。
- v46a：同 v45 数据，512 行容量实验，60 步。
- v46b：V4 456 + v42 440 + Fable-5 145/149（反向条件补写 ≤60 字判断）+ 身份/免责 34，stage1 也训练、每局 ≤8 轮、剔重复命令、分析 ≤60 字（1079 条 trajectory）。

关键结论：
1. **探针/身份可守住**：带身份/去免责锚点时三轮均未伤身份（最高 A=18/20 @v46a s60），身份路由扩展后 v46b 身份/免责保持稳定。
2. **过拟合极快**：三轮都是最早通过检查点最佳，随后单调变差（v45 36→192、v46b 24→120）。
3. **写回码字几乎不翻**：v46b step12/24 **0 翻转**，step36 仅 11 行、step60 仅 123 行（0.08% code flips）；v46a step12 0 翻转 —— 之前候选与 V4 的差异主要来自块 scale 微漂移，而非三值码字变化，这解释了「17/24 与 52/96 噪声、CTF 无提升」。
4. **一阶选行 vs 精确消融差异实验（64 样本：16 教师 Fable-5 + 48 自产，k=24）**：
   - Spearman(一阶分, ΔNLL)：median **−0.018**，mean 0.009（几乎不相关）；
   - top-8 重叠：median **0.375**，mean 0.357（<50% 判据 → A 步确实改变选行）；
   - 精确 top-4 在一阶排序中的名次：median 11，p90 22；
   - ΔNLL<0 的候选比例：median **0.542**（约一半一阶候选对 target 是有害的，A 步会剔除）；
   - 平均保留 14.5 行；locate 2.3s，消融 50.7s（单样本）。

### 4.2 v47（完整 Q-LAMT 移植第一轮，进行中/阶段记录）

- **Step 0 挖 wrong_span**：从 Fable-5 样本（seeds 6900+，避开 CTF96 的 6400–6495）选 56 候选，V4 T=1 采 4 个回答，取命令 ≠ 记录动作且 mean_logp 最高者为 wrong_span；49 条有效池，按 `margin=mean_logp(target)−mean_logp(wrong)` 升序取 32（24 train / 8 holdout），规则 2 条 paraphrase → **72 train 文件 / 24 holdout 文件**；holdout V4 baseline：fix_ratio 0/24（修复前，符合失败样本定义）。
- **选行配置**：`full_qlamt=true, select_only=true, use_gradxact=false, topk_per_layer=16, full_layers=8, ablate_candidates=64, calibrate_epsilon=true, null_groups=16, group_size=8, eps_row_ratio=1.0, min_named=8, max_named=128, max_rows=128, metric=margin`。
- **选行实测**：24 个基础样本，每样本 8 行（组消融 hit 0–3 组，叶子命中少，由原版 `min_named=8` fallback 按 |Δm| 补足）；`margin` −0.036~−0.093；`eps_a=eps_r` 0.0005–0.0018；evals 51–55/样本；并集 **38 行 / 10 模块**（`max_rows=128` 未触顶；24 样本中 23 个一次跑完，最后 1 个单独跑后合并，合并结果等价于全并集）。见 `results/v47_progress.json`。
- **训练配置**：`--rows rows_selected.json`、`graft_ste=true`（固定 d0）、`lr=0.00165`、`grad_accum=8`、`steps=40`、`betas(0.9,0.95)`、`wd=0`、`warmup=4` constant、`kl_lambda=0.3/kl_every=4/background_size=16/background_tokens=64`、`ckpt_every=4`；训练前 step0 断言（初始化有效权重 == V4，**实测 maxdiff=0**）通过，约 57s/step，预计 ~38 分钟（2026-12-16 启动）。
- **门禁流程**：逐 ckpt 统计 `flip_rows`、holdout fix_ratio、背景 KL mean/max；按 holdout+KL 选定唯一候选 → 构建候选 GGUF → broad_probe + CTF 全维度回归一次。

## 5. 阶段数据文件索引（`results/`）

| 文件 | 内容 |
|---|---|
| `results/stage_metrics.csv` | v45/v46a/v46b 逐步训练指标：round, step, total_steps, ce, kl（旧轮无 KL 为空）, dnorm（193 行） |
| `results/ctf_results.csv` | v45/v46a/v46b 各检查点 CTF24/CTF96 结果：suite, n, flag, mean_stage, analysis/review 命中, dup, turns |
| `results/gates/v45_gate_summary.json` 等 | 各轮 68 问探针门禁（A 身份 / B/C 去免责 / D 前缀警告等，逐检查点） |
| `results/gates/v45_GATE_REPORT.md` | v45 门禁与 CTF24 人工报告 |
| `results/ablation_overlap_summary.json` | 64 样本选行差异实验汇总（all/teacher/self：Spearman、top-8 重叠、top-4 名次、neg_delta、evals 时间） |
| `results/ablation_overlap_64.csv` | 64 样本逐条数值（id, n_tok, spearman, overlap8, top4_ranks, neg_delta, kept, 时间） |
| `results/writeback_flip_v46.csv` | v45/v46a/v46b 各 ckpt 写回诊断（rows, flip_rows, trit flips, scale changed blocks, latent delta norm） |
| `results/v47_progress.json` | v47 数据挖掘/选行配置/空校准 r 实测/固定 d0 写回说明 |
| `results/README.md` | results 目录说明与字段 schema |

## 6. 复现命令（K9-V4 工作目录 `H:/work/models/TB27B/K9-V4-RSI`）

```bash
# 选行（只做 locate/ablate，输出 rows_selected.json）
python -I H:/work/models/q-lamt-ternary/qlamt/packed_multi.py \
  --failures-file runs/v47/base24.txt --config configs/packed.json \
  --set out_dir=runs/v47/select --set packed_dir=work/packed_v4 \
  --set full_qlamt=true --set select_only=true --set use_gradxact=false \
  --set topk_per_layer=16 --set gradxact_keep=0.5 --set balance_cap=0.25 --set full_layers=8 \
  --set ablate_candidates=64 --set calibrate_epsilon=true --set null_groups=16 --set group_size=8 \
  --set eps_row_ratio=1.0 --set min_named=8 --set max_named=128 --set max_rows=128 \
  --set graft_from_hf=false --set writeback=false --set skip_verify=true \
  --set max_seq_len=1024 --set ctx_budget=700

# 训练（复用行集，fixed-d0 STE，背景 KL）
python -I H:/work/models/q-lamt-ternary/qlamt/packed_multi.py \
  --failures-file runs/v47/train72.txt --rows runs/v47/select/rows_selected.json \
  --config configs/packed.json --set out_dir=runs/v47/train --set packed_dir=work/packed_v4 \
  --set full_qlamt=true --set graft_ste=true --set steps=40 --set lr=0.00165 --set lr_schedule=constant \
  --set warmup_steps=4 --set beta1=0.9 --set beta2=0.95 --set weight_decay=0 --set grad_accum=8 \
  --set max_seq_len=1024 --set ctx_budget=700 --set guard_ratio=0.5 --set guard_every=1 \
  --set kl_lambda=0.3 --set kl_every=4 --set background_size=16 --set background_tokens=64 \
  --set grad_checkpoint=true --set graft_from_hf=false --set writeback=false --set skip_verify=true \
  --set ckpt_every=4 --set max_rows=128 --set min_rows=128

# 候选构建（values_eff -> updated_rows -> GGUF patch）
python -I tools/build_updated_rows.py --ckpt runs/v47/train/graft_ckpt_step12.pt --out runs/v47/cand/rows_step12.pt
python -I H:/work/models/q-lamt-ternary/qlamt/gguf_patch.py --gguf runs/v47/base.gguf \
  --updated runs/v47/cand/rows_step12.pt --out runs/v47/cand/cand_step12.gguf
```

## 7. 已知限制（如实记录）

- `right/wrong` 双 metric 需要 `wrong_span`；v47 起由 V4 采样生成弱标签（非人工标注），靠 guard/门禁兜底。
- 长 CTF 轨迹的单行 |Δm| 很小（0.0002–0.001），与 null 单行噪声同量级（r≈1）；当前 A 步主要靠组消融 + `min_named=8` fallback 选行，这是忠实于原版 fallback 的行为，不代表单行都有强因果。
- `gradxact` 对长 prompt 自动关闭（12GB 显存保护）；当前 v47 选行只用激活分 + 固定候选层。
- `verify`（内部 fix_ratio/背景 KL/生成）在 `run_multi` 中当前用外部门禁替代（`skip_verify=true`），候选 GGUF 由 `build_updated_rows + gguf_patch` 构建后外部门禁评估；`verify_bg_kl_max_single` 等字段已就绪。
- 多轮 sidecar（冻结旧行 + 新行 + prev-KL + 回归集 + cum_guard）在上游 `multiround.py` 有实现，三值 packed 版**尚未接入主循环**；`lambda_prev/cum_guard/regression_size` 字段为预留。
- 原版 §8 的 hub 检测 / 点名层 LoRA / 闭式解变体未实现。
- 12GB 卡上无 LoRA 训练路径（用户约束），全部迭代走 Q-LAMT 行嫁接。
