# Baseline 复现方案（weight-only 4-bit，Qwen3-14B → 后期 Gemma/Llama）

> 状态：方案稿，待 GPU 空闲后执行。
> 原则：**只要评测指标结果，来源不限**——官方 checkpoint / 自复现 / 已发表数字皆可，但同一张表内必须协议对齐可比。

## 1. Baseline 清单与来源策略

| 方法 | 类别 | Qwen3-14B 来源策略 | 参与度 | 备注 |
|---|---|---|---|---|
| RTN uniform | 均匀·朴素 | 已有（自复现） | 无 | draft 已在 |
| **AWQ** | 均匀·通道缩放 | **已完成**（`qwen3_14B_awq_w4g128`，PPL 8.3864） | 无 | 只补下游任务空列 |
| **PAROQuant** | 旋转（成对） | **官方 HF checkpoint `z-lab/Qwen3-14B-PARO`**，下载即评 | 无 | ICLR 2026；无需跑优化 |
| **OmniQuant** | 均匀·可学习clip | **自复现**（无公开 Qwen3-14B checkpoint / 论文无此数字） | 无* | 需改 Qwen3 适配 |
| **QuIP#** | 旋转+incoherence+码本 | **自复现**（同上，论文只有 Llama） | 可能需你 | 自定义 kernel，摩擦最大 |
| WSQ (ours) | 非均匀·Lloyd-Max | 已有 | — | 主角 |

\* OmniQuant 若 Qwen3 适配遇硬骨头会回来确认，不会瞎改。

> **GPTQ 不作为主表基线**（用户决定）。GPTQ 仅保留在 §5.3 D3 负交互机制实验（2×2 factorial，已有结果，本方案不涉及），及 §3.2 related work 讨论。

**来源优先级**：官方 checkpoint > 自复现 > 引用论文数字。引用论文数字**仅当** base 模型/协议完全一致时才可放同表（本项目 Qwen3-14B 在 OmniQuant/QuIP# 论文里都没有 → 必须自复现）。

## 2. 统一评测协议（所有方法强制对齐）

- **PPL**：WikiText-2 全量，滑窗 window=2048 / stride=512（复用 `scripts/eval_ppl_only.py` 的实现，禁止各仓库自带的 PPL 脚本，口径不一）。
- **下游任务**：`lm-eval-harness`（固定版本），任务与主表列对齐——MMLU、TruthfulQA(mc1/mc2)、MNLI、QNLI、adv_glue；固定 n-shot 与 seed。
- **base 对齐**：所有方法必须量化自**同一个 FP16 base**（`/home/wangsf/maosw/used/model/qwen3_14B`）。下载的 PARO checkpoint **先核对 config** 确认 base 一致，否则不可同表。
- **bits/param 如实报告**：每个方法算真实平均比特（含 scale/zero/码本/旋转开销），沿用 draft 的 bits 列（AWQ 4.156 / GPTQ 4.125 …）。旋转/码本类要单独说明开销口径。
- **产物**：每次评测输出统一 `results/baseline_<method>_<model>.json`（字段：method, model, bits, ppl, mmlu, ...），再由 `scripts/latex_table.py` 汇总成主表。

## 3. 环境隔离（关键）

各仓库依赖冲突严重（PAROQuant 要 CUDA12.9+vllm、QuIP# 要自定义 CUDA kernel、OmniQuant 依赖较老）。
→ **每个 baseline 独立 conda env**（`bl_paroquant` / `bl_omniquant` / `bl_quip`），**绝不污染主 env `quant_agent`**。评测统一在各自 env 内跑，结果 json 落到共享 `results/`。

## 4. 多模型扩展设计（Gemma / Llama）

harness 按 `--model` 参数化，一份评测脚本吃所有模型。各方法多模型可得性：

| 方法 | Qwen3 | Gemma | Llama | 扩展成本 |
|---|---|---|---|---|
| AWQ (autoawq) | ✅ | ✅ | ✅ | 低，改路径即可 |
| PAROQuant | ✅ HF | ✅ Gemma-4 系列 HF | ✅ Llama-2/3/3.1 HF | 低，下载对应 checkpoint |
| OmniQuant | ⚠️需适配 | ⚠️需适配 | ✅ 原生 | 中，逐模型加 config |
| QuIP# | ⚠️需适配 | ⚠️需适配 | ✅ 原生 | 高 |

→ 结论：AWQ / PAROQuant 多模型近乎零成本；OmniQuant / QuIP# 每加一个模型都要额外适配工时，扩展时优先排期。
→ 注意 PARO 的 Gemma 是 **Gemma-4** 系列、Llama 是 2/3/3.1；若你 base 选别的版本需重新确认 checkpoint。

## 5. 执行顺序（GPU 空闲后，分阶段）

**Phase 0 · 前置（不吃大显存，可先做）**
- 建 3 个隔离 env；装 lm-eval-harness；核对 HF 网络/镜像；核对 PARO checkpoint 的 base config。

**Phase 1 · 低成本、高确定性**
1. AWQ：补 MMLU/TruthfulQA/MNLI/QNLI/adv_glue 空列（模型已在）。
2. PAROQuant：下载 `z-lab/Qwen3-14B-PARO` → PPL + 下游任务。

**Phase 2 · 需复现搭建**
4. OmniQuant：clone → Qwen3 适配 → 校准+clip 训练 → 全套评测。

**Phase 3 · 硬骨头**
5. QuIP#：装 kernel → Qwen3 适配 → 复现；卡住则拉你决策（降配 / 近似 / 只做定性）。

**Phase 4 · 汇总**
6. 所有 json → `latex_table.py` → 更新 draft 主表 Table 1/2。

## 6. 待你确认（执行前）

1. **GPU**：何时空 / 用哪张卡（14B FP16 需 ~28GB，A100-40G 够）。
2. **lm-eval**：允许装 `lm-eval-harness`（仅评测，不动量化逻辑）。
3. **HF 网络**：服务器能否直连 HuggingFace 下 checkpoint+数据集；不行则配镜像（HF_ENDPOINT）。
4. **下游任务列**：确认 MMLU/TruthfulQA/MNLI/QNLI/adv_glue 的 n-shot 设定（保持全表一致）。

## 7. 交付物

- `scripts/run_baseline.py`（统一入口，`--method --model` 参数化）
- 各 `results/baseline_*.json`
- 更新后的 draft 主表 + bits/param 与开销说明
