---
name: catccos-ops-performance-eval
description: 对正确性已验证的 CATCCOS 算子建立等价端到端基线，在固定条件下采集并比较逐 rank 性能数据。
---

# Phase 6　性能基线采集

**输入**　正确性证据、同语义对照、目标 shape、参与 rank 和测量边界。

先读 [Phase 0](../catccos-ops-dev/SKILL.md) 的 `phase0_intake`。完整开发中若性能范围未确认，回到入口使用 AskQuestion 补问。用户直接要求只测性能时直接测量。需要开箱对比时，Round 0 保留首次精度通过版本的源码、配置、原始样本及开箱时间。独立的外部对照与开箱版本分列，缺少外部对照不妨碍同一算子前后版本的比较。

## 1. 选择语义等价的比较对象

先用 Phase 2 的同一组输入确认 baseline 和 candidate 每个 rank 的输出都正确。以双卡 MMRS 为例，baseline 可以是目标环境支持的等价融合算子，或“本地 GEMM → 按相同轴 ReduceScatter”的组合；AGMM 则按 AllGather → 本地 GEMM 的次序。查清 dtype、归约精度、输出归属、转置与分片，连同用户指定的旧实现一并记录。缺少等价对照时交付绝对时延并写明缺哪一项。

按用户目标挑 shape。需要覆盖时延与吞吐时各取一个代表性规模。记录设备/拓扑、rank、版本、输入布局与精度、stream、并发任务、缓冲策略以及代码版本。将复现命令和实际使用的参数保存在本次测量工件中。

## 2. 定义一次调用从哪开始、在哪里结束

- 写出计时起点与终点，例如“输入已就绪 → 各 rank 输出分片可供下一算子使用”。明确 workspace 分配、普通 GM 到对称区的复制、编译/JIT、启动和同步分别在哪个边界。
- 对照与候选使用相同的对齐、同步和计时方法。多 stream 有显式依赖时，让结束事件等待最后一条相关 stream。需要拆开看 AIC/AIV 时另采 timeline，正式端到端比较用相同插桩设置。
- 固定设备资源，分别预热到稳定再采样，记录预热与测量次数。对照和候选在同样条件下交替或分批执行；记录实际顺序和环境变化。每一轮收齐所有 rank，保存完成时延。

## 3. 从原始样本得出 Round 0

保存 CSV 表头 `case,variant,iteration,rank,us`。同一 case 固定 shape、layout、精度、rank 数和计时边界；基线名为 `baseline`。每个变体使用同一套迭代编号和重复次数，检查漏测和重复后，在仓根执行：

```bash
python .agent/skills/catccos-ops-performance-eval/scripts/compare_latency.py timings.csv --ranks 2
```

每一次迭代先取所有 rank 时延的最大值，再对这些最大值计算 median 和最近秩 p95；加速比用 baseline median 除以 candidate median。**手算校验**：假设某次两 rank 分别用时 80、100 µs，这次样本就是 100 µs。若三轮组时延为 100、110、120 µs，median=110、p95=120 µs。候选 median 为 100 µs 时，加速比为 1.10×。这些是演示数值，不能当作设备结果。

如果计时器只给整个进程组的完成时延，直接统计整组值并注明来源。带宽要写清有效 payload 字节、是否计入远端流量和时间分母。报告 GEMM 吞吐时说明工作量取本卡还是全组。

## 4. 采集并解释性能证据

按 [msprof 操作手册](references/profiling.md) 在环境支持时独立采集 R0 和调优候选。使用 [profile_ops.py](scripts/profile_ops.py) 的 worker、parse 和 timeline，按 rank 导出目标任务与流水指标。如果权限、工具或计数器受限，记下缺项和替代测量。单次 kernel 诊断不充当正式 e2e 数据。

### 输出可用于优化的证据

每行给出 shape/ranks、基线和候选版本、样本数、median、p95、加速比、正确性状态和原始样本位置。按 shape 观察首块耗时、稳态及尾部拖长的差异，保留慢 rank 的编号。正式测量有缺 rank、重复 rank、非有限/非正时延或负载变化时，标出无效组并重新采样。把数值表和用于解释瓶颈的时间线一并交给 Phase 6.5。

## 5. 对齐通算融合的验收口径

按 [通算基线和双表](references/measurement.md#通算基线的选择与实测) 先登记 `baseline_search`。优先核对同语义融合实现，其次顺序拼接计算与集合通信。无可用真实对照时说明原因，区分仅交付绝对时延与需要相对比较但对照环境受阻。用户指定的实现单列。

用户给了生产 shape 时按清单逐项测量，保留全部维度和原始顺序，不能只选 S/L 代表值。未指定场景按约定的 S/L 档执行。分别运行 A 对照、B CATCCOS 和 C 离线汇总，记录 SDK、设备、rank、实现和样本位置。每档输出端到端时延和适用的带宽指标，列实际覆盖、统计量、判断依据和与目标的差距。

**交付与下一步**　保存 `performance_report.md` 和原始样本，按 `optim_mode` 调度。

- `rounds` 一律进入 [Phase 6.5](../catccos-ops-performance-optim/SKILL.md)，没有数值目标或已达标都不能跳过。
- `if_unmet` 按用户给出的指标和阈值逐项判断。未达标进入 6.5，全部达标记录依据后交付。缺少判定条件时补问，缺实测数据时补测。
- `off` 测量后交付。来自优化轮的复测返回当前轮，不能重建 R0 或重新开始五轮。

## 操作手册

- [基线选择、计时口径和统计协议](references/measurement.md)
- [多卡时延汇总工具](scripts/compare_latency.py)
