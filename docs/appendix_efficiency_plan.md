# 附录效率对比实验计划（Efficiency Comparison）

## 背景

摘要/正文的核心卖点之一是"无需码本、保留均匀量化的硬件效率"，但目前正文 §Efficiency Analysis 只有定性描述（searchsorted 复杂度同 RTN、零额外存储），没有任何实测数字。审稿人必然追问：与 AWQ 等均匀方法、与码本类非均匀方法相比，效率到底如何？本实验补一张附录表格正面回答。

## 实验设置

- **模型**: Qwen3-8B（与正文表 1 统一）
- **位宽**: 4-bit 为主（与正文主结果对齐）；3-bit 可选补充
- **硬件**: 单张 A100-40GB，固定同一张卡跑完所有方法
- **环境**: 与正文实验相同 conda 环境，记录 torch/CUDA 版本写入表注

## 对比方法

| 方法 | 类别 | 备注 |
|------|------|------|
| RTN | 均匀，无校准 | 效率下界参照 |
| AWQ | 均匀，激活统计+网格搜索 | 正文主要对比对象 |
| GPTQ | 均匀，Hessian 迭代校正 | 正文声称 O(d³)/group，需实测支撑 |
| OmniQuant | 均匀，基于训练 | 已在正文表 1 |
| GPTQ-NF4 | 非均匀，16 级查表 | 码本类代表（scripts/gptq_nf4_experiment.py 已有） |
| QuIP (2/3-bit 已跑过) | 非均匀，格点/旋转 | 码本+旋转类代表（results/edge_quip2,3 已有精度数据） |
| **WSQ (ours)** | 非均匀，变换+均匀格点 | 无校准数据、无码本 |

## 测量指标与口径

1. **量化时间**（wall-clock，分钟）
   - `time.perf_counter()` 包住"加载 FP16 权重之后 → 量化权重全部产出"的完整过程
   - 含校准数据前向（AWQ/GPTQ/OmniQuant 用统一校准集：wikitext2，128 段 × 2048 tokens）
   - WSQ/RTN 无校准，如实报 0 校准开销

2. **量化峰值显存**（GB）
   - `torch.cuda.reset_peak_memory_stats()` 后执行量化，取 `torch.cuda.max_memory_allocated()`
   - 各方法统一逐层量化口径（避免有的方法整模型上卡、有的逐层上卡导致不公平）

3. **量化后推理显存**（GB）
   - 权重存储量：按位宽+scale/zero/码本实际字节数计算（WSQ 的 16 个 Lloyd-Max 级别为常量，计 0；NF4/QuIP 的码本按实际大小计入）
   - 推理峰值显存：加载量化模型后跑固定 2048-token 前向一次，记 `max_memory_allocated`
   - 注明 fake-quant 口径的方法（WSQ）与真实低比特 kernel 方法的口径差异，表注说明

4. **（可选）推理吞吐**：同一 2048-token 前向的 tokens/s，仅在口径能对齐时报告

## 执行步骤

1. 写统一测量脚本 `scripts/exp_efficiency_bench.py`：接收 `--method`，输出 JSON（time、peak_mem_quant、weight_bytes、peak_mem_infer）到 `results/efficiency/`
2. 每方法独立进程跑（避免显存统计串扰），每个跑 1 次即可（时间/显存波动小，若时间差异 <10% 再补 3 次取均值）
3. 汇总 JSON → LaTeX 表（`scripts/latex_table.py` 风格），放入 `paper_wsq_appendix.tex` 新增一节（Appendix C: Efficiency Comparison）
4. 同步更新 `docs/paper_draft_wsq.md` 对应小节；正文 §Efficiency Analysis 加一句引用附录表
5. 重新编译 LaTeX 确认页数与排版

## 预期结论（写作叙事）

- WSQ 量化时间与 RTN 同量级，比 AWQ（网格搜索）、GPTQ（Hessian 迭代）、OmniQuant（训练）低 1–3 个数量级
- WSQ 量化峰值显存 ≈ 逐层权重大小，无 Hessian/优化器状态
- WSQ 零码本存储，推理显存与均匀量化完全一致；对照 NF4/QuIP 的码本与查表开销
- 该表把摘要中"无需码本、保留硬件效率"的主张落到实测数字上

## 风险与备注

- OmniQuant 量化时间很长（训练式），可只跑 4-bit 一档并在表注说明
- QuIP 若 4-bit 配置缺失，用已有 2/3-bit 配置报告并在表注注明位宽
- 真实低比特推理显存若要严格对齐，需统一用 fake-quant + 理论存储量口径，表注写清楚，避免审稿人质疑口径混用
