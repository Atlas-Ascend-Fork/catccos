# Phase 6 / 6.5　从慢 rank 定位到一处等待

先按 [测量协议](measurement.md) 采无额外插桩的端到端数据。再用同一份二进制或 Python CATLASS 编译配置做独立诊断。三类结果分别建目录，按 case、版本、rank 回链到原始文件。

| 想知道什么 | 证据 | 不能直接推出 |
|---|---|---|
| 用户等待多久 | 输入可用到各 rank 输出可消费，含每次必需的 staging、同步和转换 | 各流水线分别耗时 |
| 目标 kernel 慢在哪张卡 | msprof 逐进程任务表，按发射序号配对 | 多 kernel 串联的整体耗时，跨设备绝对时间差 |
| 第几个 stage 阻塞 | AscendTimer 同组区间、明确包住 wait 的探针或依赖图 | 从 MAC 占比推断 peer 迟到，或从 AIV 区间直接得到链路带宽 |

## 1. 同一个采集入口，两种实现

以下从仓根执行，假设已在指定容器加载对应 CANN、SHMEM、Python 和算子环境。记录 `command -v msprof`、版本、`msprof --help`、设备映射、输入种子与源码版本。使用 [worker](../scripts/profile_ops.py) 包住**单个 rank 的应用**。示例用 torchrun 分配环境变量，C++ 也可用已有 MPI/脚本启动器逐进程传 RANK、LOCAL_RANK、WORLD_SIZE。每个 case、每轮使用新的绝对输出路径。多节点要汇回各全局 rank 目录。

```bash
P="$PWD/.agent/skills/catccos-ops-performance-eval/scripts"
RUN="$PWD/profile-r0"
mkdir "$RUN"
# C++，沿用 examples/ascend950_matmul_reduce_scatter/scripts/run.sh 的数据和参数顺序
source examples/utils/setup.sh -soc_type Ascend950
python3 examples/utils/gen_data.py mmrs 1 2 1024 1024 1024 0 0 "$RUN"
timeout 600s torchrun --standalone --nproc-per-node=2 --max-restarts=0 \
  "$P/profile_ops.py" worker --root "$RUN/cpp" -- \
  "$PWD/build/bin/ascend950_matmul_reduce_scatter" '{ranks}' '{rank}' \
  tcp://127.0.0.1:8788 1024 1024 1024 "$RUN" 0,1
```

C++ 需先构建、确认端口可用并用示例自带入口验过相同输入。该 main 默认只循环一次，解析用 `--warmup 0 --repeat 1`，仅适合辨认任务。正式重复应放进同一进程，按次恢复累加初值、消费完成后复用 workspace、保持所有 rank 循环一致。切勿用启动 50 次进程替代稳态循环。

Python CATLASS 示例复用 MMRS 的 Python `run`，在该例可直接运行的 Python 环境执行。脚本的命令行没有 warmup 参数，所以生成临时驱动。先小批确认正确性和采样开销。以下取 2+5 次用来诊断，独立于正式测量。

```bash
export PYTHONPATH="$PWD/python/tla_dist_dsl/examples/fusion_ops:$PWD/python/tla_dist_dsl${PYTHONPATH:+:$PYTHONPATH}"
cat > "$RUN/bench.py" <<'PY'
from matmul_reduce_scatter import _argument_parser, run
args = _argument_parser().parse_args()
raise SystemExit(run(args, warmup_iters=2, repeat_iters=5, print_tensors=False))
PY
timeout 600s torchrun --standalone --nproc-per-node=2 --max-restarts=0 \
  "$P/profile_ops.py" worker --root "$RUN/dsl" -- \
  python3 "$RUN/bench.py" --m 2060 --n 2516 --k 166
```

- worker 为每个 rank 独占 `rank_N/`，拒绝复用旧目录，记录 msprof 输出到 `msprof.log`。外层保存启动命令、退出码和对应的正确性报告。任何 rank 超时、应用失败或导出不全时整批作废。先核对应用输出，msprof 返回 0 也不能替代正确性。
- 需要流水指标时，确认目标平台支持后在 `worker --root ...` 后、分隔符前加 `--metrics PipeUtilization`。计数器组不兼容时分别采，不能把两批不同迭代拼成一次调用。只有原始 PROF 数据时，按安装版帮助导出 CSV，保留原目录与命令。Python CATLASS 已用 torch_npu profiler 的场景也可直接进入离线步骤。
- 如果应用已有 torchrun、mpirun 或逐卡循环，替换其中的 worker 调用。重复套启动器会放大进程数，使多个进程争一张卡。

## 2. 匹配任务并对比轮次

核对每张卡的任务表，找到真实名称和单位。每进程、每形状、每次调用恰好有一个目标任务时使用以下命令。`KERNEL_RE` 取匹配完整名称的正则，特殊符号要转义。

```bash
find "$RUN/dsl" -name '*.csv'
python3 "$P/profile_ops.py" parse --root "$RUN/dsl" --pattern 'op_summary*.csv' \
  --kernel "${KERNEL_RE:?set the observed kernel regex}" --case mmrs_2060_2516_166_2p \
  --variant baseline --ranks 2 --warmup 2 --repeat 5 --output "$RUN/kernel-r0.csv"
# 对 r1、r2 各执行一次 parse，改变 root、variant、output，按轮次顺序汇总
python3 "$P/compare_latency.py" "$RUN/kernel-r0.csv" "$RUN/kernel-r1.csv" \
  "$RUN/kernel-r2.csv" --ranks 2 > "$RUN/kernel-comparison.csv"
```

1. 每 rank 选一份 `op_summary*.csv`、`kernel_details*.csv` 或 `task_time*.csv`。多份导出时用相对 glob 精确指定。默认按 Kernel Name、Op Name、Task Name、Name 顺序选择，必要时 `--name-column 'Name'`。支持 Task Duration(us)、Duration(us)、task_time(us)。其他单位先另存为明确换算过的表。
2. 先筛目标再按起始时间排序，无时间列时核对导出顺序。检查名称唯一和 W+N 条，再剔除前 W 条。异步多流乱序、分片导出、同名辅助任务、图重放展开、多 kernel 对照均需先按 step、stream、task ID 查证边界。不能按行号硬配或相加重叠任务。多任务对照用完整调用计时。
3. 导出逐次 `us` 和可识别的 MAC、MTE、Vector 等原始列，保留单位。缺列或 N/A 表示未测。筛 `slowest=1` 回查每次最慢 rank 的同一行计数器（并列保留），再看相同 rank 是否持续拖尾。对比同一芯片、同类核、同一计数器组，区分时间、cycle 和 ratio，勿将不同引擎的百分比相加。
4. R0 用 `baseline`，之后用唯一的 r1、r2 等。每个版本须提供相同的 case 集合和迭代编号，按每个 case 的完整样本组织文件。比较器按输入中首次出现的版本顺序计算 `improvement_prev_pct` 和 `improvement_baseline_pct`，公式为 100×(1−本轮/参照)，正值代表时延下降。`speedup_vs_baseline` 为 R0/本轮。外部基线另表。用相同命令另算 e2e 文件，不能将 kernel 与 e2e 混在一起。

## 3. 量化 AIC 和 AIV 交叠

按 [AscendTimer 接入](measurement.md#ascend-c-获取-aic-和-aiv-时间线) 生成原始周期表。先对照 Tik/Tok、动态事件名和核间时钟域，确保两侧探针确实包住目标工作。

```bash
python3 "$P/profile_ops.py" timeline examples/matmul_reduce_scatter/output_timer/data/timer_rank_0_timeline.csv \
  --compute 'AIC_\d+' --comm 'AIV_\d+' > "$RUN/overlap-rank0.csv"
```

按单次、单 rank、单 group 取区间并集 C、V，两个 AIV 同时忙只算一次。交叠 O=|C|+|V|−|C∪V|。例 C=[10,40)，两条 V 为 [20,35)、[30,50)，V 长 30，交叠 20，各覆盖 2/3。某组没有对应事件时分母为零的比例留空，先核对空闲核、尾轮和漏打点。分核不对应时不要用同组比例概括全卡。

| 现象 | 补哪对探针 | 验证实验 |
|---|---|---|
| AGMM AIC 首块空白 | AIV 请求到数据可见、AIC 等 ready 前后 | 优先本地块或缩短首批，核对下一轮 peer 顺序 |
| MMRS AIC 每隔两轮停顿 | FIX 等空槽、AIV 完成最后一次写回到归还该槽 | 改通信块或并行度，检查等待是否转移到尾部 |
| AIV 时长大但搬运少 | 分开 barrier、提交、quiet、atomic 写回 | 固定字节改变 peer 排序或热点分片，比较最大值与分布 |
| kernel 稳定，e2e 抖动 | host 提交、staging、事件等待和最后消费者 | 关联 step_trace_time 或 host trace，检查首次 JIT、跨流依赖和额外复制 |

## 4. SHMEM 原生周期打点

先用 CATCCOS 的 AscendTimer 定位设备等待。选定运行库支持周期采集时，可按本节采集 block 和 frame 的周期计数。只在专用调试目标引入宏。若依赖不提供该能力，沿用 AscendTimer，不直接访问内部设备状态。

**边界检查。** 常见实现的 block_prof 容量为 64，单 block 有 1024 个 frame。若 START/END 宏按 FRAME_CNT 检查 block 编号，需要额外按 block 数组的真实长度保护索引。调用方需独立确认 `block_id < ACLSHMEM_CYCLE_PROF_MAX_BLOCK` 和 `0 ≤ frame_id < ACLSHMEM_CYCLE_PROF_FRAME_CNT`，两端条件一致。不能保证时改用其他计时方法。检查混合核映射，同一计数槽不能由两个子核并发更新。未采核不能当作耗时为零。

1. 在初始化前为本批次设 `SHMEM_CYCLE_PROF_PE`，例如 0。换 rank 另起一批。选择最慢卡与普通卡各采一次。先记录无打点版本，避免为采集而改变正式性能数据。
2. 对同一条条件路径，成对包住 `SHMEMI_PROF_START(id)`、`SHMEMI_PROF_END(id)`。建议 ID 0 为整体，1 为搬入/搬出，2 为远端请求，3 为 signal/barrier/quiet 等待，4 为本地计算，5 为最后写回。若要拆 GET 与 PUT，另分 ID。不要同 ID 嵌套、跨早退或把未完成异步提交记作整段传输。
3. 等 stream 完成、finalize 之前，按所选版本调用 `aclshmemx_get_prof(nullptr, true)` 打印或以 `aclshmem_prof_pe_t *p = nullptr` 接收 `aclshmemx_get_prof(&p, false)`。检查目标 PE、非空指针和有效 ccount。当前版本返回库持有的数据，应在释放运行时前复制需要的字段。检查预热是否累计到同一数组，必要时分别拍起止快照求差。
4. 保存 `rank,block_id,frame_id,phase,count,cycles,cycles_per_us,avg_us,source_location`。平均每次 µs = Δcycles / Δccount / cycles_per_us，零计数标为未执行。使用实际采集接口导出的换算频率，或按目标设备核验 cycles_per_us，并将其写入报告。比较调用次数和累计时长，不能把单次平均当成整轮。重叠或嵌套区间不相加。
5. 这些宏可能执行 pipe barrier，造成周期扰动。用稀疏探针交叉核对，正式验收关闭额外插桩。累计周期没有起止时间，不能据此推算两条流水线的交叠。

## 5. 小规模仿真

若环境提供 CanSim，缩小 shape 但保留至少一次换槽、尾块和实际依赖，保存编译参数、指令轨迹和探针对应关系。用模拟结果提出假设，回生产 shape 关闭打点复测。
