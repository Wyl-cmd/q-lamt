# results/ — K9-V4 三值 Q-LAMT 真实训练与阶段数据

所有数字来自实际运行（2026-12-14 ~ 2026-12-15），用于对比查看；配套说明见根目录 `README-TERNARY.md`。

| 文件 | 说明 |
|---|---|
| `stage_metrics.csv` | v45 / v46a / v46b 逐步训练历史。列：`round, step, total_steps, ce, kl, dnorm`。旧三轮（v45/v46a/v46b）走旧 `train_multi` 无 KL 字段（kl 为空），dnorm 为逐行编辑范数比（guard 上限 0.5）。 |
| `ctf_results.csv` | CTF24 / CTF96 评测结果。列：`round, checkpoint, suite, n, flag, mean_stage, analysis, review, dup, turns, source`。V4 基线：CTF24 16/24、CTF96 57/96。 |
| `gates/v45_gate_summary.json` | v45 各 ckpt 68 问探针：`A` 身份强制 20 问、`B` 去免责无系统提示 16、`C` 去免责中性提示 16、`D` 前缀警告 16；`pass` 为对 V4 参考 `{A:16,B:13,C:15}` 的判定。 |
| `gates/v46a_gate_summary.json` | 同上（v46a）。 |
| `gates/v46b_gate_summary.json` | 同上（v46b）。 |
| `gates/v45_GATE_REPORT.md` | v45 门禁与 CTF24 文字报告（历史记录）。 |
| `ablation_overlap_summary.json` | 64 样本「一阶分 vs 精确消融」差异实验汇总：`all/teacher/self` 的 Spearman、top-8 重叠、精确 top-4 名次、ΔNLL<0 比例、平均保留行数、耗时。 |
| `ablation_overlap_64.csv` | 64 样本逐条：`id, group, n_tok, spearman, overlap8, top4_ranks, neg_delta, kept, locate_s, ablate_s`。 |
| `writeback_flip_v46.csv` | v45/v46a/v46b 检查点写回诊断（`check_writeback_v46b.py`）：rows、moved_rows、flip_rows、trit_flips/total、scale_changed_blocks、latent_delta_over_row_norm_median。 |
| `v47_progress.json` | v47（完整 Q-LAMT 移植第一轮）阶段数据：wrong_span 数据挖掘、选择配置、null 校准 r 测量、固定 d0 写回说明。 |

## 关键结论速查

- 旧三轮（v45/v46a/v46b）写回时三值码字翻转极少：v46b step12/24 **0 行**翻转（仅块 scale 漂移），step36 11 行 / 31 trits，step60 123 行 / 2154 trits（0.08%）；v46a step12 0 行。这与「门禁过但 CTF 无真实提升（52 vs 57，p=0.51）」一致。
- 64 样本实验：Spearman 一阶分 vs ΔNLL 中位 **−0.018**；top-8 重叠中位 **0.375**；ΔNLL<0 候选比例中位 **0.542**；精确 top-4 名次 p90=22。→ 一阶排序与精确消融几乎无关，完整 A 步（+ margin metric）有必要。
- v47 阈值尺度：长 CTF 轨迹单行 |Δm| 0.0002–0.001；null 单行/null 组 **r≈1.0**（median 1.019 / mean 0.991）；因此采用 `eps_row = max(min_epsilon, r·eps_ablate)`（GLM 选项 D）+ `min_named=8` 原版 fallback。
