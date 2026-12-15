# -*- coding: utf-8 -*-
"""三值基座训练配置（对齐 Q-LAMT TrainConfig 语义，全部可调）。

用法：
  cfg = PackedConfig.load("configs/packed.json")
  cfg.apply_overrides(["steps=60", "lr=5e-3"])
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class PackedConfig:
    # ---- 路径
    # 2026-12-13 事故：v4-final-hf 与 archive\...\hadamard_packing.json 被删。
    # 现用 qhf 的工作副本作 dense 脚手架（非折叠张量与原件逐字节相同，折叠张量随后被 packed 覆盖），
    # 符号表用反推并逐码验证过的 rebuilt 版本（4,396,032 行中仅 574 个已知训练行有差异）。
    model_path: str = r"H:/work/models/TB27B/K9-V4-RSI/base/v4-final-rebuilt-hf"
    packed_dir: str = r"H:/work/models/TB27B/K9-V4-RSI/work/packed"
    manifest_path: str = r"H:/work/models/TB27B/K9-V4-RSI/manifests/hadamard_packing.rebuilt.json"
    out_dir: str = r"H:/work/models/TB27B/K9-V4-RSI/runs/packed_run"
    versions_root: str = r"H:/work/models/TB27B/K9-V4-RSI/versions"

    # ---- 目标模块选择
    # 注意：V4 的 full_attention 在 i%4==3（3,7,11,...），其余是 linear_attention
    layers: list[int] = field(default_factory=lambda: [3, 4, 7, 11, 12, 15, 19, 20, 23, 27, 28, 31])
    targets: list[str] = field(default_factory=lambda: [
        "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj",
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "linear_attn.out_proj"])

    # ---- locate
    topk_per_layer: int = 16         # 每层保留多少候选（按层池化；GLM：gradxact_keep=0.5 后要凑出 group_size=8）
    use_gradxact: bool = True        # 是否用 grad×act 精排
    balance_layers: bool = True      # 每层候选数上限（防止某层垄断）
    balance_cap: float = 0.25        # 原版 balance_layers: 每层 cap = 0.25*len(candidates)
    gradxact_keep: float = 0.5       # 原版 gradxact: 每层保留前半（keep_n=(len+1)//2）
    max_candidates: int = 512        # 原版 max_candidates 截断
    full_layers: int = 8             # 完整移植 v47：候选限制在分最高的 ≤8 层（0=不限）

    # ---- ablate（因果筛选）
    ablate_eps: float = 0.0
    ablate_candidates: int = 24   # 只对分数最高的 N 个候选做精确消融
    ablate_long: bool = False     # True = 长 prompt 也做精确消融（完整 Q-LAMT 的 A 步；耗时）          # 消融后 ΔNLL ≥ eps 才保留
    min_rows: int = 24               # 至少保留多少行（不足则按 ΔNLL 补）
    max_rows: int = 128              # 最多保留多少行
    # ---- Q-LAMT 完整移植（2026-12-15）：原版 Ablator 的组消融/二分/阈值校准
    full_qlamt: bool = False          # True = 用原版组消融+二分+校准（需 ablate_long 或短序列）
    select_only: bool = False         # True = 只做 locate/ablate 行选择并写 rows_partial.json，不训练
    group_size: int = 8               # 原版 Ablator 分组大小
    calibrate_epsilon: bool = False   # True = 用 null_groups 随机组校准 epsilon（原版）
    null_groups: int = 16
    epsilon_ablate: float = 0.1       # 原版 spec：组阈值（metric M 单位）
    epsilon_row: float = 0.05         # 原版 spec：行阈值（calibrate 且 eps_row_ratio>0 时不用它）
    eps_row_ratio: float = 0.0        # >0 且 calibrate_epsilon=True → eps_row=max(min_epsilon, ratio*eps_ablate)
    min_epsilon: float = 1e-4         # GLM：下限必须 <=1e-4（别把阈值顶回去）
    min_named: int = 0                # 原版 min_named（不足时 fallback 标记补足）
    max_named: int = 512
    graft_ste: bool = True            # True=前向走三值网格 STE（原适配版）；False=连续 fp32 行（原版 splice_fp16 语义，写回时再量化）
    exclude_rows: str = ""           # 已接受版本的行集 json：选行阶段直接排除（叠加训练防覆盖）
    hard_frac: float = 0.0           # 轨迹样本只保留 CE 最高的这一比例（0=全用）
    pair_offset: int = 0             # 轮换起点（分段训练各段用不同偏移，保证覆盖全样本）
    hard_ids_file: str = ""         # 难样本索引缓存文件（分段训练只在第一段算 CE）
    # ---- 配对训练（方案 v2 第 8 节）
    pairs_file: str = ""             # 配对 jsonl
    pair_lambda: float = 1.0         # 配对项权重 λ
    pair_beta: float = 5.0           # softplus 温度 β
    pair_margin: float = 0.10        # 间隔 m（nat/token）
    pair_mask_calls: bool = True     # 只训工具调用片段（代码/文本任务设为 False）

    # ---- 训练
    steps: int = 60
    lr: float = 5e-3
    beta1: float = 0.9               # 原版 AdamW betas=(0.9, 0.95)
    beta2: float = 0.95
    weight_decay: float = 0.0
    warmup_steps: int = 5
    lr_schedule: str = "cosine"      # constant | linear | cosine
    grad_clip: float = 1.0
    grad_accum: int = 1              # 每 N 个 (prompt,target) 累积后再更新一次
    max_seq_len: int = 256
    append_eos: bool = True
    seed: int = 0
    log_every: int = 1
    grad_checkpoint: bool = False   # 梯度检查点：用重算换显存（12GB 卡必开）
    graft_from_hf: bool = True      # True=从 HF bf16 取行；False=从当前 packed 基座取（叠加训练用）
    ctx_budget: int = 0             # 多轮轨迹的上下文 token 预算（0=不裁剪；超出则丢最早的轮次）
    prefix_tokens: int = 0          # 目标开头 N 个 token 加权（0=不加权）
    prefix_weight: float = 1.0      # 开头 token 的损失权重

    # ---- 防遗忘
    kl_lambda: float = 0.3
    kl_every: int = 4                # 每 N 步算一次背景 KL（0 = 关）
    background_path: str = ""        # 每行一条背景 prompt；空则用内置 DEFAULT_BACKGROUND
    background_size: int = 16        # 每次 KL 随机抽的背景条数（原版 7b: 16）
    background_tokens: int = 64      # 每条背景截断 token 数（0=不截断；原版 48，短句不会触发）
    # ---- 以下为原版 multiround sidecar 预留字段（尚未接入主循环，不算已移植）
    lambda_prev: float = 0.3         # 预留：prev-KL（sidecar 未接）
    cum_guard: float = 0.3           # 预留：累计守卫（sidecar 未接）
    regression_size: int = 64        # 预留：回归集大小（sidecar 未接）

    # ---- 守卫
    guard_ratio: float = 0.5         # ||P-W_base||/||W_base|| 上限（0 = 关）
    guard_every: int = 1

    # ---- 早停（轮换样本的 CE 抖动大，必须用 EMA + 最小步数下限）
    early_stop_patience: int = 3     # EMA CE 连续 N 步不降则停（0 = 关）
    early_stop_ema: float = 0.9      # EMA 系数（越大越平滑）
    early_stop_min_steps: int = 0    # 早停生效前至少训练多少步（0 = max(20, 40% steps)）

    # ---- 验收
    verify_fix_ratio: float = 0.8
    verify_bg_kl_max: float = 0.05
    verify_bg_kl_max_single: float = 0.2   # 原版：单条背景 KL 上限
    verify_generation: bool = True
    max_new_tokens: int = 8          # probe/wrong_span 生成长度
    verify_max_new_tokens: int = 64  # 验收生成长度（长答案至少要能吐出前 30 字）

    # ---- 产物
    save_rows: bool = True
    writeback: bool = True
    ckpt_every: int = 12             # 每 N 步存一次 graft 检查点
    skip_verify: bool = False        # 分段训练用：本段不跑验收/不写版本

    # ------------------------------------------------------------ 工具
    @classmethod
    def load(cls, path: str | None) -> "PackedConfig":
        cfg = cls()
        if path and path != "":
            data = json.load(open(path, encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in known:
                    setattr(cfg, k, v)
        return cfg

    def apply_overrides(self, items: list[str]) -> "PackedConfig":
        for it in items or []:
            k, _, v = it.partition("=")
            k = k.strip()
            if not hasattr(self, k):
                raise KeyError(f"unknown config key: {k}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                setattr(self, k, v.lower() in ("1", "true", "yes", "on"))
            elif isinstance(cur, int):
                setattr(self, k, int(v))
            elif isinstance(cur, float):
                setattr(self, k, float(v))
            elif isinstance(cur, list):
                if isinstance(cur[0], int):
                    setattr(self, k, [int(x) for x in v.split(",") if x != ""])
                else:
                    setattr(self, k, [x.strip() for x in v.split(",") if x.strip()])
            else:
                setattr(self, k, v)
        return self

    def validate(self):
        assert self.steps >= 1, "steps 必须 >=1"
        assert self.topk_per_layer >= 1, "topk_per_layer 必须 >=1"
        assert 0.0 <= self.verify_fix_ratio <= 1.0
        assert self.min_rows >= 1, "min_rows 必须 >=1（否则可能选出空行集）"
        assert self.max_rows >= self.min_rows
        assert self.lr_schedule in ("constant", "linear", "cosine")
        assert self.lr > 0 and self.grad_clip > 0
        assert self.max_seq_len > 0
        assert self.kl_lambda >= 0
        assert self.guard_ratio >= 0
        assert 0.0 <= self.hard_frac <= 1.0
        assert self.guard_every >= 1, "guard_every 必须 >=1（避免除零）"
        assert self.log_every >= 1, "log_every 必须 >=1（避免除零）"
        assert self.kl_every >= 0
        assert self.max_new_tokens >= 1
        assert self.verify_max_new_tokens >= 1
        assert 0.0 <= self.early_stop_ema < 1.0
        assert self.early_stop_min_steps >= 0
        assert self.early_stop_patience >= 0
        assert self.ckpt_every >= 0
        assert self.grad_accum >= 1
        assert self.prefix_tokens >= 0
        assert self.prefix_weight >= 1.0
        assert self.ctx_budget >= 0
        assert len(self.layers) > 0 and len(self.targets) > 0
        return self

    def to_dict(self):
        return asdict(self)

    def background_prompts(self) -> list[str]:
        if self.background_path:
            import os
            if os.path.exists(self.background_path):
                return [ln.strip() for ln in open(self.background_path, encoding="utf-8") if ln.strip()]
        return list(DEFAULT_BACKGROUND)


# 原版 q-lamt configs/background.txt 的 32 条背景续写（2026-12-15 完整移植）
DEFAULT_BACKGROUND = [
    "The capital of France is",
    "2 + 2 =",
    "The opposite of hot is",
    "Python is a programming",
    "The sun rises in the",
    "A cat is a small",
    "Water boils at",
    "The largest planet is",
    "She opened the door and",
    "The quick brown fox",
    "今天天气很",
    "人工智能是一种",
    "中国的首都是",
    "请写一个计算两数之和的",
    "阅读下面的文字并回答",
    "The function returns the",
    "The weather in the city was",
    "A good programming language should",
    "The user asked for a summary of",
    "Machine learning models can",
    "The meeting will start at",
    "The history of the region is",
    "请解释一下这个概念：",
    "将下面的句子翻译成英文：",
    "这是一个用于测试的普通句子，",
    "The recipe calls for two",
    "A reliable system must",
    "The report shows that",
    "Before running the experiment,",
    "The student wrote a short",
    "In the next section we",
    "The answer to the question is",
]
