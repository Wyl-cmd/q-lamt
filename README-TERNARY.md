# Q-LAMT 三值化模型适配（K9 V4）

本目录是 [q-lamt](../q-lamt-inspect/q-lamt-main) 的适配副本，目标是在 **RTX 4070 Ti 12GB + 128GB 内存** 上对
KXNS-K9 的三值化模型（PQ2_0 / PTQ1_0）做行级修复训练。

原始 Q-LAMT 面向 NF4（bitsandbytes 4-bit）；三值化模型有两处不同：

1. **权重空间**：部署权重是 1024 块 Hadamard 折叠后的三值网格，行增量写回后必须能让 trit 翻转，否则会被网格抹掉；
2. **加载方式**：本地没有 bnb NF4 现场，改用 HF bf16 + accelerate CPU offload（借用内存）。

## 1. 本副本的改动

| 文件 | 改动 |
|---|---|
| `qlamt/runtime.py` | 新增 `quant="bf16_offload"`：`device_map=auto` + `max_memory={GPU:10GiB, CPU:118GiB}`；修正 offload 下 `self.device`、行读取/行范数的设备处理 |
| `qlamt/types.py` | 新增 `trust_remote_code/offload_folder/max_gpu_mem/max_cpu_mem`；`quant` 允许 `bf16_offload` |
| `configs/ternary.json` | 三值化模型配置：层池覆盖 `mlp.gate/up/down_proj`、`self_attn.o_proj`、`linear_attn.out_proj` |
| `ternary_release.py` | 三值化写回工具：trit 翻转检查、行编辑写回、折叠/转换/打包 |

## 2. 运行

```bash
# 查看模型信息（会加载 27B，约 2-4 分钟）
python -m qlamt.cli info --config configs/ternary.json

# 单次探针（一次前向 + 生成）
python -m qlamt.cli probe --config configs/ternary.json --prompt "The capital of France is"

# 行级修复（示例 failure）
python -m qlamt.cli fix --failure failures/smoke.json --config configs/ternary.json
```

`configs/ternary.json` 默认指向 V3 全参数 HF（`K9-V3-archive/02-全参数FP16-HF`）用于冒烟；
V4 HF 下载完成后把 `model_path` 改为 `H:/work/models/TB27B/v4-final-hf` 即可。

## 3. 三值化写回（关键）

Q-LAMT 的 `delta/splice` 训练在 fp32 行上进行；三值化部署的写回流程是：

```
HF 行 + ΔR  ->  fold（1024 块 Hadamard × 符号）  ->  128 值块 amax 三值化  ->  打包 PQ2_0
```

只有 `tern(fold(W+ΔR)) != tern(fold(W))` 的行才会真正生效。用 `ternary_release.py flipcheck`
检查修改前后的 trit 翻转：

```bash
python ternary_release.py flipcheck --orig <原始HF> --new <修改后HF> \
    --manifest H:/work/models/TB27B/finetune/hadamard_packing.json --out flip.json
```

- `flips > 0`：写回能在部署网格中保留；
- `flips == 0`：增量被网格抹掉，需要增大学习率/步数/行数，或改用 `splice` 直接给目标行值。

`pack` 子命令调用既有流水线（fold_only → convert_hf_to_gguf → fixedgrid_pack_pq2）生成 Q2 GGUF。

## 4. 采样参数（部署/评测必须分开）

V3 文档实测：

| 模式 | 参数 |
|---|---|
| instruct / Agent | `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5` |
| thinking | `temperature=1.0, top_p=0.95, top_k=20, min_p=0.05` |

不要用 greedy（`temperature=0`），否则 27B 三值模型会出现复读退化（实测）。

## 5. 已知限制

- 27B 在 12GB + CPU offload 下每次前向约数秒；消融搜索会放大成数十次前向，冒烟阶段已把
  `topk_per_layer/max_candidates/group_size` 调小；
- `grad_checkpoint` 在 offload 下可用，但速度更慢；
- Q-LAMT 原生 `release`（NF4 重量化）不适用于三值化，必须走 `ternary_release.py`；
- 训练只改点名行，基座其余权重不动。
