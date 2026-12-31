# Phase 6　端到端性能测量

| 当前任务 | 入口 |
|---|---|
| 确定比较对象和计时边界 | [基线选择](#通算基线的选择与实测) → 下方 R0 协议 |
| 区分计算、通信、同步 | [独立分段](#分开测计算段通信段和完整调用) → [msprof 和 AscendTimer](profiling.md) |
| 筛选参数并复测 | [C++ 批量筛选](#用-dynamic_tiling-筛选-c-候选) → [优化实验](../../catccos-ops-performance-optim/references/optimization.md) |
| 交付结果 | [带宽与时延双表](#带宽口径和两张交付表) |

### Round 0 实测协议

1. 锁定 case 和计时边界。例如双卡 MMRS 对比语义等价的 fused 基线，或“本地 GEMM → ReduceScatter”串联。两方使用同一输入和输出 dtype、rank 数、布局与分片轴。若一方必须先将普通 GM 输入放进对称区，明确此成本是否属于用户看到的一次调用，另一方也在相同 API 边界计时。
2. 在相同资源上分开运行基线和候选，先各自验证结果，预热后用设备事件或有明确完成同步的时钟取样。多次重复、每次收齐所有 rank，避免把异步提交时延当作完成时延。留存设备、版本、命令及原始样本。
3. 采样 CSV 字段为 `case,variant,iteration,rank,us`，基线命名为 `baseline`；case 名包含 shape/layout 等会改变比较口径的维度。用 [compare_latency.py](../scripts/compare_latency.py) 对每次迭代取最慢 rank，再跨迭代算 median 和最近秩 p95。`python .agent/skills/catccos-ops-performance-eval/scripts/compare_latency.py timings.csv --ranks 2`。缺 rank、重复 rank、非正时延或不等样本数时重新采样。
4. 若只能获得整组一次调用的设备时间，直接报告该口径，不要虚构逐 rank 样本。算法带宽 = 约定有效 payload 字节 / e2e 时间；bus 带宽还要注明集合通信的折算因子。计算吞吐则按实际 GEMM 工作量和时间计算。分段打点用来解释差异，正式端到端比较在相同插桩设置下进行。

### 采样前检查

- 用户提供生产清单时逐项执行，重复 shape 也保留原编号。未指定时选一个启动敏感的小档和一个链路或计算饱和的大档。可从同进程预热 10、正式 40 次起步，看分批 median 和尾延迟是否稳定。记录环境变化和重采原因。
- 画出完整调用。AGMM 常有输入 staging → 发布 → 拉取与计算 → 输出可见。MMRS 常有部分积写入与远端归约交叠 → 排空。每次调用必需的对齐计入，两次样本之间为测量额外加的对齐排除。对称区直写和普通输入复制两版要分别标注 API 假设。
- C++ 在同一 stream 上放起止事件，完成后读取耗时，核对设备 API 的时间单位。若含 host 编排，用单调时钟包住提交及完成等待。多 stream 在终点前汇合，记录慢 rank 及最大与最小的差。不要用各 rank 的均值代替组时延。

### 分开测计算段、通信段和完整调用

| 问题 | 要保持不变的条件 | 结果能说明什么 |
|---|---|---|
| CATLASS 计算是否慢 | 相同 M/N/K、布局、输入和累加精度、核数。独立 GEMM 对照 `torch.mm`，标注输出 dtype | 分块、流水和搬运的代价 |
| 通信是否拖慢计算 | 相同有效字节、peer、分片、读写方向、归约方式和同步范围。单独测原语或临时移出计算段 | 拓扑、通信块和并发度的影响。移出一段也会改变资源竞争 |
| 整体是否有收益 | 两版都从输入可用计到本 rank 的输出可安全消费，逐次收齐各卡 | 优化取舍以此为准。把分段数据留作解释，勿把可重叠的耗时相加 |

AGMM 每个 rank 输入 `A[M,K]`、本地 `B[K,N]` 时，计算量约 `2*R*M*N*K` FLOP，逻辑接收量为 `(R-1)*M*K*bA` 字节。Python CATLASS MMRS 每个 rank 算完整 `A[M,K] @ B[K,N]`，计算量约 `2*M*N*K` FLOP，GET 有效量为 `(R-1)*(M//R)*N*4` 字节。这里 bA 为输入每元素字节数，R 为 rank 数。按单卡接收计，不重复加发送量。协议、padding、本地读写和 atomic 读改写另计。以字节数除以微秒再除以 1000 得到十进制 GB/s。

### Python CATLASS 采样示例

**仓内可直接运行的设备事件示例。** 在完成 Python CATLASS 安装和双卡正确性检查后，从仓根执行下例。设备数量和输入格式按目标替换。

```bash
cd python/tla_dist_dsl
torchrun --standalone --nproc-per-node=2 examples/fusion_ops/quant_matmul_alltoall.py \
  --format bf16 --group-size 0 --m 385 --n 1024 --k 256 --benchmark --warmup 10 --iterations 40
```

[measure_and_verify](../../../../python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py) 在每次 rendezvous 后于当前流记录起止 Event，等结束事件后把毫秒乘 1000 转成微秒。各卡的样本向量做 MAX，随后报告 mean 与 quantile(0.95)。脚本还会对拍输出。若要和本 Skill 的其他轮次比较，在 all_reduce 前另存每个 rank 的 samples_us，统一交给比较器。原始 mean 与插值分位数不能反推 median 和最近秩 p95。若业务还需额外 staging 或跨节点最终会合，在完整调用处另计 e2e。

**MMRS 的主机完成时延。** 参照 [MMRS 主机入口](../../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py) 的 `run`。它能设置预热和重复次数并输出正确性摘要，`rank_*.json` 不含逐次时延。下面的辅助函数放在测量入口中，初始化和编译完成以后调用。适用于同一进程组、同一设备上下文、单流顺序执行的同步端到端对比。

```python
from time import perf_counter_ns

def sample_us(launch, align_ranks, synchronize, warmup, repeat):
    samples = []
    for i in range(warmup + repeat):
        synchronize()
        align_ranks()
        synchronize()
        start = perf_counter_ns()
        launch()
        synchronize()
        elapsed = (perf_counter_ns() - start) / 1000
        if i >= warmup:
            samples.append(elapsed)
    return samples
```

- 在 MMRS 已构造好 `artifact` 后，取 `kernel_args = compile_args[1:]`。`launch` 可传 `lambda: artifact(*kernel_args, block_num=aic_count)`，另两个回调传 `shmem.aclshmem_barrier_all`、`torch.npu.synchronize`。用这个循环替换测量版中的普通 launch 循环，保留前后的初始化、对拍和清理。各 rank 的次数和次序一致。
- 上例计入 Python 提交和等待完成的时间，排除样本间对齐。若对称区复制、初始化输出或额外同步是每次调用的必需操作，放进 `launch` 一同计时。测纯设备时间可用同一流上的设备事件，跨流时处理完所有依赖再记结束事件。图重放与普通调用分开报告。
- 在采样完成后用已有 Gloo 控制组的 `dist.all_gather_object` 收齐列表，由 rank 0 按 `case,variant,iteration,rank,us` 写出 CSV。对照与候选先各自验证正确性。所有变体用相同迭代编号，核对每个 case 的编号集合一致，汇总脚本会拒绝迭代编号不一致的结果。对拍、日志和写盘都放在计时区外。
- profiler 另跑固定的少量迭代。若环境生成 `kernel_details.csv` 和 `step_trace_time.csv`，按进程、step、kernel 名和调用序号核对同一次运行。对照 host 空隙、拷贝、计算和同步。若只有 kernel 时长，补采流水指标或核时间线后再判断等待原因。

### Ascend C 获取 AIC 和 AIV 时间线

仓根的 [AscendTimer 说明](../../../../tools/README.md) 给出了带打点的 C++ 示例。先确认目标使用 `ENABLE_TIMER` 且已接入 host 导出。以下命令针对 `matmul_reduce_scatter`，使用匹配的环境和可用设备，在仓根执行。构建会重编目标，运行前留存已有输出。

```bash
bash examples/matmul_reduce_scatter/scripts/build.sh -DENABLE_TIMER=ON
bash examples/matmul_reduce_scatter/scripts/run.sh 0,1
python3 tests/dynamic_tiling/utils/process.py examples/matmul_reduce_scatter/output_timer/ mmrs
```

1. 检查本次 `output_timer/timer_rank_*.csv` 与 `output_timer/data/timer_rank_*_timeline.csv` 均有有效数据。后处理脚本在没找到文件时也可能正常退出，需确认各 rank 的 timeline JSON 已生成。
2. 在同一 rank、同一 `group_id` 下对齐 AIC、两个 AIV 的第 j 轮。用起止时间看首轮、稳态和尾轮，检查同一槽的第 j 与 j+2 轮。跨 rank 没有统一时钟时比较各自的相对时长和轮次，避免直接相减绝对时间戳。
3. 对照源码中 `Tik/Tok` 的位置。比如 `ascend950_allgather_matmul.hpp` 的 AIC 在等待 ready 后才开始打点，AIV 的区间包含跨卡 barrier。图上的空白还可能包含调度开销。要量化某段等待，在 wait 前后单独打点，正式复测关闭额外打点并显式配置 `-DENABLE_TIMER=OFF`。

### 用 dynamic_tiling 筛选 C++ 候选

先按 [批量测试接入](../../catccos-ops-correctness-eval/references/dynamic-tiling.md) 核对注册表、SoC 和 dtype。以下为 [测试框架](../../../../tests/dynamic_tiling/README.md) 已注册的 Ascend 950 FP16 MMRS 示例。脚本会复用或重建测试输出目录，使用独立测试副本或预先归档历史数据。先检查 `scripts/test_shapes.csv`，前 3 列按 **M、K、N** 排列。

```bash
cd tests/dynamic_tiling
bash scripts/build.sh -soc_type Ascend950
bash scripts/run.sh a5mmrs 1 0,1
bash scripts/run.sh a5mmrs 1 0 10 0,1
```

第三条做正确性验证。第四条从第 0 个 shape 起每 10 个为一批，持续到文件末尾。`include/tiling.h` 的 `GetTilings` 会联动 m0/n0、commTileM/commBlockM，并调用 `ValidateCocTilingParams` 过滤候选。看 `output/msprof/` 下的原始数据和各组 `result.csv`，再查 `best_result.csv`。`utils/get_best_result.py` 按算子、形状和转置方式取最小有效时间，需隔离不同卡数、dtype 和版本的结果。当前 `utils/process_data.py` 将重复样本和设备做均值汇总，不能从均值恢复每次最慢 rank。选出的配置还要回到正式入口和完整计时边界复测。Python CATLASS 用参数对象生成候选，不直接套用 C++ 的注册表。

把逐次数据、对应时间线和当前配置交给 [性能优化迭代](../../catccos-ops-performance-optim/references/optimization.md)。

### 通算基线的选择与实测

按下表从融合 API、等价组合到绝对指标依次核实。先在设计记录 `baseline_search`，Phase 3 预留实际调用路径，Phase 6 完成编译、同输入正确性和实测。独立对照可复用已有 benchmark 或算子内的 `baseline/`，避免把基线实现编进交付 kernel 的数据流。

| 顺序 | 查什么 | 何时可用 |
|---|---|---|
| P1 `cann_operator` | 在目标 CANN 版本查找 `aclnnAllGatherMatmul`、`aclnnMatmulReduceScatter`、`aclnnMatmulAllReduce` 等候选，核对版本文档、头文件、库符号、SoC 和限制 | rank 组、分片轴、输入输出、布局、归约精度和额外输出都等价。按实际接口查询 workspace、建立 executor、绑定通信组并在目标流执行，保存真实调用结果 |
| P2 `stitched` | P1 缺失、过期、签名或精度不兼容时，保留排除依据。组合支持的 GEMM 与 HCCL 集合通信 | AGMM 先 AllGather 再 Matmul，MMRS 先 Matmul 再 ReduceScatter，MMAR 先 Matmul 再 AllReduce。分步顺序执行，计入必要转换和中间写读。与相同 golden 对拍 |
| P3 `metric_only` | 两类真实基线都无法满足语义时，记录查过的 API、版本、排除条件和用户目标 | 仅给绝对时延和带宽，不算加速或相对达标。若用户要求真实比较、对照尚未装好或编译失败，标记该项受阻并保留首错 |

变长 AllToAllV 先构造 sendCounts 矩阵，逐对验证 `send[p,q]=recv[q,p]`，核对位移单位、本地段、零长度和总容量。若当前版本无适用 aclnn 封装，核实 `HcclAlltoAllV` 签名与实际支持。融合 MoE 还要覆盖分桶、重排、分组计算和回排，区分是否含路由。按实际非本地字节报告热点 rank 和全组总量，不能用均匀分发系数替代。

核对 HCCL 的 group 名、通信域、实际设备顺序和展开模式。若比较不同 `HCCL_OP_EXPANSION_MODE`，先查当前版本对该算子的支持，逐模式标明环境与结果。Host memcpy 或模拟通信只作调试，注明 `proxy` 和限制。单独 HCCL 原语不能代表整个融合算子。

**分三步采集。**

1. A 在独立进程环境跑真实 baseline。固定 S、L 的维度、layout、dtype、源数据、rank 和重复次数，记录 API、日志和原始样本。用用户正常入口比较时，两方都含所需的包装开销。
2. B 在匹配资源、独立的 CATCCOS 进程环境复测同一批 case。隔离加载库和环境变量，确认上一批进程退出。保留稳定的正式时延和另一批 profiler 数据。需要交替采样时按成对批次启动，不能让两套进程争同一组卡。
3. C 离线核对 case ID、shape 顺序、样本数量、设备和计时边界。按迭代取最慢 rank，分别报告 S 和 L。首次不达标时保留原始 Round 0，后续不能用新一轮的最好值覆盖它。

### 带宽口径和两张交付表

分别记录参与集合操作的逻辑数据量和实际跨 rank 的有效字节。这里 B 是单 rank 集合操作的完整逻辑消息。AGMM 按聚合后的 A 计算 `B=R*M*K*bA`，MMRS 按规约前的部分积计算 `B=M*N*bPartial`。上文已按远端接收字节算出的量等于 `B*factor`，不要再乘一遍。

- `algo_bandwidth_GBps = B/(1000*e2e_us)`。AllGather、ReduceScatter、均匀 AllToAll 的 `factor=(R-1)/R`，AllReduce 为 `2*(R-1)/R`。变长或稀疏分发按真实非本地字节推导。分母、字节数和数据类型要能复算。
- `e2e_bus_bandwidth_GBps = B*factor/(1000*e2e_us)`。若能独立量到对应设备区间，再报 `kernel_bus_bandwidth_GBps = B*factor/(1000*kernel_us)`，注明测的是融合 kernel 还是通信段。没有分段数据就填 N/A。这里是归一化指标，不代表实测物理链路峰值。
- 举例，双卡 Python CATLASS MMRS 的 `M=N=512`，部分积为 FP32，B 为 1,048,576 B。假设 e2e 为 100 µs，则算法带宽 10.486 GB/s、归一化总线带宽 5.243 GB/s。这些是公式演算。

在 `performance_report.md` 和交付摘要中都给出以下两表。标注实际 rank、计时边界、统计量、采样数、CANN 版本和源码版本。

| 规模 / case | 基线类型 | 对照 median / p95 µs | 当前 median / p95 µs | 对照 / 当前 | 达标与正确性 |
|---|---|---|---|---|---|
| S | 待测 | — | — | — | — |
| L | 待测 | — | — | — | — |

| 规模 / case | B 与 factor | 对照 / 当前算法 GB/s | 对照 / 当前 e2e bus GB/s | kernel 区间与 bus GB/s | 原始样本 |
|---|---|---|---|---|---|
| S | — | — | — | — | — |
| L | — | — | — | — | — |

以约定的端到端统计量裁决通算性能。任务采用参考对照阈值时，先在设计记录 `对照时延 / 当前时延 >= 0.8`，等价于当前时延不超过对照的 1.25 倍。若基线为 100 µs，125 µs 达线但没有加速。用户明确阈值、分位数或仅指定部分规模时按其要求逐项判断。

### 利用率与报告模板

从实际设备拓扑和目标版本资料确认峰值出处。单 peer 取同方向单路径能力，多 peer 同时传输才考虑可并发路径的聚合能力，并受共享上行和注入端上限约束。不能把机器总带宽当每 rank 分母。混合域分别报机内、跨域有效量及峰值依据。没有可靠峰值则利用率写 N/A。

- 通信利用率 = 100 × 同口径 kernel bus GB/s / 可用单向峰值 GB/s。纯通信专项按约定报告 kernel bus 指标，缺少真实对照时，可按任务约定采用 20% 通信利用率目标。融合任务沿用已确定的 e2e 目标。无可靠独立通信区间时，不把融合 kernel 归一化带宽解释成纯通信链路利用率。
- 有效 FLOP/s = 实际有效运算量 / 计算段秒数。稠密实数 GEMM 以 2MNK 为例，Grouped GEMM 对所有非空组求和，不含 padding。以对应 SoC、dtype、数据格式与计算单元的峰值为分母乘 100 得计算利用率。以端到端为分母时另列业务吞吐，纯搬运的计算栏为 N/A。
- 计时前检查输出契约。每次完整覆盖时可省去冗余 memset，若累加初值是调用语义的一部分则每次恢复并计入代价。预热和正式阶段用相同可见性条件。

在 performance_report.md 中按下列顺序填充，同轮对话同步给出前述时延表和带宽表。

| 部分 | 必填证据 |
|---|---|
| 1 任务与环境 | case ID、维度、布局、dtype、rank、拓扑、版本、入口、目标、采样边界和精度报告 |
| 2 对照 | 搜索过的实现、排除原因、选中的真实 API、调用顺序、展开模式、构建运行命令与日志 |
| 3 R0 | 每场景双表、FLOP 和字节推导、峰值来源、慢卡和瓶颈区间、开箱耗时 |
| 4 本轮实验 | 父版本、改动、预计变化、实际指标、正确性及回退决定，失败轮也保留 |
| 5 累计总览 | 每轮对上轮、best、R0 的时延改善与带宽变化，记录统计量和重复次数 |
| 6 最终对比 | 同一交付版本重测所有指定场景，对外部实现及 R0 分列，精度复验、调优耗时和措施 |
| 7 结论 | 已达目标、未达项、缺失设备或规模、适用边界、可复现命令与工件路径 |
