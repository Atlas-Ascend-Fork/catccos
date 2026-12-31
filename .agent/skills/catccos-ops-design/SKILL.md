---
name: catccos-ops-design
description: 根据 CATCCOS 算子需求与已选实现路线设计逐 rank 语义、组件、计算通信流水、对称内存和验收条件，产出设计文档。
---

# Phase 1　算子设计

**输入**　已选择的实现路线、目标设备、算子需求和输出归属。 从 [Phase 0](../catccos-ops-dev/SKILL.md) 原样继承性能范围、调优模式、轮数、生产 shape 与执行约束。新算子缺少交付终点时先用 AskQuestion 补问，不能从模板默认关闭性能阶段。

## 1. 把需求写成每张卡都能验算的公式

定义 rank 数 R，源卡 s，当前输出卡 r。逐个列出 A、B、C 在每个 rank 的 shape、dtype、layout、stride，以及哪些维度是局部维度。标出集合通信发生在 GEMM 前还是后、拼接或切分在哪一维、累加与最终写出的精度。遇到不能从输入描述推断的分片顺序，先与用户对齐。

| 算子语义 | 当前 rank r 应得到的结果 |
|---|---|
| 沿 M 聚合 A，再乘本地 B | `C_r = concat_M(A_0, …, A_{R-1}) @ B_r`。每个 r 看到所有来源，仍使用自己的权重 |
| 各卡局部矩阵乘，再沿 M 做 ReduceScatter | `T = Σ_s (A_s @ B_s)`，`C_r = T[r*M/R:(r+1)*M/R, :]`。等分版本要求 M 是 R 的整数倍 |

AGMM 的手算例子可取 A₀=[1,2]、A₁=[3,4]，两卡的 B 分别选两维的第一个和第二个分量。C₀ 按行得到 1、3，C₁ 得到 2、4。把四个数写进设计，Phase 2 用它检查 oracle 的来源顺序和权重归属。

## 2. 在当前仓库定位可复用的实现

按 [通信封装选择表](../catccos-ops-code-gen/references/shmem.md#先选仓内封装) 为每条通信边列出实际实例化类型、视图基址、peer 传递方式、完成和发布责任。查现有封装是否支持目标 SoC、dtype、后端和同步范围，再决定复用或扩展。

沿用原需求分析的 `match_type`，记录“精确 / TLA 跨架构 / 近似 / 无匹配”和实际命中的文件与符号。把需求字段、PyTorch/NumPy 语义脚本与手算输出交叉核对。需要对齐方案时把这些随设计交给用户，代码阶段据此决定改 Config、迁移已有 kernel，还是定义新的通信调度。

- Ascend C 从 `examples/` 查相同集合通信、SoC 和数据布局的入口，沿设备侧别名追到 `include/catccos/` 的 kernel、CATLASS BlockMmad、通信 Block 和 swizzle。逐项标出“沿用符号 / 需要改变的行为 / 受影响的调用方”。能复用 kernel 时先判断改 Host 或 Config 是否足够。
- Python CATLASS 从 `python/tla_dist_dsl/examples/fusion_ops/` 追 `@tla.kernel`、Cube/Vector 分工和 `tla_dist.get_nbi`、`tla_dist.put_nbi` 及对应完成操作。检查本 checkout 的通信 lowering 是否同时支持所需 transport、dtype 和 stride。若仅前端接受，标为“可出 IR”，把设备支持列为待决定事项。
- 记录实际 SoC、可用计算与搬运资源、通信域和 workspace 上限的来源。tile 和并发度的初值引用匹配样例，单独列出需要测量的参数。

## 3. 推导一块数据从源到目的的全过程

给每段列出生产者、源地址、目的地址、有效长度、完成信号、消费者和复用条件。注明地址用“元素”还是“字节”、本地 GM 还是远端对称区，以及 flag 的作用域。

例如 AGMM 按每个来源的 M 维分段，段高 H、环形槽数 S。若设计采用 `[slot, source, H, stride]` 的 workspace，第 j 段第 i 行的 workspace 行号是 `((j % S)*R+s)*H+i`，输出行号是 `s*M+j*H+i`，有效段高是 `min(H, M-j*H)`。按此布局的容量是 `S*R*H*stride*sizeof(element)`，再算实现要求的对齐和额外工作区。其他布局需重新推地址。

以每来源 M=896、H=384、S=2 为例，段 0/1/2 各有 384/384/128 行。让段 2 跟段 0 映射到同一槽，分别写明以下条件。

1. AIV 确认段 0 的搬运对读者可见，才发布 ready。
2. AIC 等待对应 ready，读取有效行并完成最后一次消费，然后发布 release。
3. AIV 为段 2 覆写前等待段 0 的 release。跨 rank 集合屏障和本地 AIC/AIV 的 flag 各列出参与者及轮次。无搬运任务但仍须参与屏障的核也计入。

## 4. 固化设计与验收条件

在本次算子的 `design.md` 记录公式与手算例、组件与改动点、每 rank 内存表、分段地址与同步时序、尾块策略、精度约束和性能对照。把每个易错点对应到一个 case ID，例如来源顺序、同槽复用、最后一个 M tile、重复启动时的归约初值。若 workspace 不能容纳、进出屏障不对称或输出归属仍有歧义，先修设计再交给用例阶段。

## 5. 让设计能直接驱动代码和验收

按 [设计契约示例](references/design.md#通算融合设计契约) 输出结构化字段。先列出用户伪代码里每个中间量的输入 rank、形状和数学次序，再决定能否融合。若通信与非线性、bias、量化或转置换序，用独立样本证明等价。为每项能力填入当前版本的实现、适用限制、选择理由和验证 case。先定 AIC/AIV 分工和数据放置，再推 tiling，最后画出生产、交接、复用和排空时序。

明确 `schedule.compute.compute_path`、编译目标、参考实现、每个分片的地址函数和精度依据。性能任务同步登记 P1 融合、P2 顺序拼接或 P3 绝对值的选择依据。把占位字段和未决能力显式留下，缺少跨 rank 写者或读者的设计不能交给生成器。

**交付与下一步**　design.md、能力匹配表和验收条件；交给 testcase-gen。

## 操作手册

- [需求提取和 PyTorch 语义脚本](references/requirements.md)
- [分核、分片、跨卡同步和容量手算](references/scheduling.md)
- [融合数据流、stage 与容量](references/design.md)
- [算子模板索引](references/operator_index.md)
- [架构与 dtype 表](references/hardware_specs.md)
