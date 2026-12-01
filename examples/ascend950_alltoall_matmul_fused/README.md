# Ascend 950 AllToAll + MatMul 融合示例

适用于 Ascend 950PR / 950DT。MXFP8（默认）和 BF16 共用一个融合 kernel，按行分窗重叠 AllToAll 通信与 MatMul 计算，使用 FP32 累加并输出 BF16。

## 构建与运行

加载本机 CANN 环境，从仓库根目录进入示例目录。数据生成和校验需要 Python 3.10+ 和 NumPy。

```bash
source /path/to/cann/set_env.sh
cd examples/ascend950_alltoall_matmul_fused
```

支持单机或双机，每机最多 16 卡，总卡数为 2、4、8、16 或 32。两机参与卡数须相同。构建时的 `GROUP_SIZE` 和运行时的 `LOCAL_RANKS` 都填每机参与卡数。

### 单机 8 卡（UDMA）

```bash
SHMEM_RDMA_BACKEND=NONE GROUP_SIZE=8 bash scripts/build.sh
export NODE_COUNT=1 LOCAL_RANKS=8
DTYPE=mxfp8 M=10000 N=4096 K=2048 bash scripts/run.sh
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

### 双机 32 卡（机内 UDMA，跨机 RDMA）

以 HNS 1825 为例，两机使用匹配的 SHMEM SDK 和相同配置，各自执行下面的构建命令。

```bash
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1  # 按固件选择，legacy 模式填 0
export IBV_EXTEND_DRIVERS=/path/to/libhrn5-rdmav34.so
GROUP_SIZE=16 bash scripts/build.sh
```

两机填写同一个节点 0 地址，分别设置本机编号，在两台机器上启动对应命令。

```bash
export IPPORT=tcp://192.0.2.1:12560  # 替换为节点 0 的可访问地址
export NODE_RANK=0                   # 节点 1 填 1
export NODE_COUNT=2 LOCAL_RANKS=16
# 两机选择同一种输入格式
DTYPE=mxfp8 M=10000 N=4096 K=8192 bash scripts/run.sh
# 或
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

脚本默认生成输入并校验结果。所有节点都输出 `[PASS]` 表示通过。

## 算子入参与输入张量

`run.sh` 为每张卡启动一个进程，按以下顺序调用仓库 `build/bin/` 下的可执行文件。输入格式由环境变量 `DTYPE` 指定，默认 `mxfp8`。

```text
a2a_matmul rank_size rank_id ip_port M N K [data_path] [device_id_list]
```

| 参数 | 含义 |
| --- | --- |
| `rank_size`、`rank_id` | 总卡数和本进程的全局 rank（从 0 开始）。脚本按 `NODE_RANK × LOCAL_RANKS + 本机卡序号` 分配 rank。 |
| `ip_port` | 所有 rank 共用的节点 0 地址，格式为 `tcp://主机:端口`。 |
| `M`、`N`、`K` | `M` 是每卡输出行数，`N` 是输出列数（16 的正整数倍），`K` 是 AllToAll 拼接后的完整归约维度。每卡的 `localK = K / rank_size` 必须为正整数。 |
| `data_path`、`device_id_list` | 可选的输入输出目录和本机物理卡号列表（如 `0,1,2,3`）。使用脚本时，`DATA_PATH` 留空会自动生成数据。 |

| `DTYPE` | 每卡输入 | 每卡输出 |
| --- | --- | --- |
| `bf16` | BF16 的 A、B | BF16 的 C |
| `mxfp8` | FP8 E4M3 的 A、B，以及 E8M0 的 AScale、BScale。`localK` 须为 64 的倍数。 | BF16 的 C |

A 为行主序 `[rank_size × M, localK]`，按目标 rank 连续排列。B 为列主序 `[K, N]`，C 为行主序 `[M, N]`。MXFP8 每 32 个 K 元素共用一个 scale，AScale 和 BScale 的形状分别为 `[rank_size × M, localK/64, 2]` 和 `[N, K/64, 2]`。

MXFP8 按 `localK` 选择 256、128 或 64 的 K tile，再从 1～4 段中选择能整除 `localK / TileK` 的最大分组，一次搬入该组对应的 A/B scale。分组始终留在同一个来源的 K 分片内，不要求 `localK` 是 1024 的倍数。例如 `localK=512/768/1536` 分别搬入 2/3/3 段；1536 分两组搬入，2304 分三组搬入。没有更大合法分组时使用 1 段。实测扩大到最多 8 段未显示稳定的额外收益，因此默认保留 4 段上限，当前最大 tile 的 A/B 与 scale 缓冲合计为 432 KiB，实际 L1 用量另有编译期检查。

在 C++ kernel 入口，两种格式都先传 `problemShape = {rank_size × M, N, localK}`、本卡 rank、总卡数和窗高，再传张量指针。BF16 使用 `ptrA, ptrB, ptrC`，MXFP8 使用 `ptrA, ptrB, ptrScaleA, ptrScaleB, ptrC`。最后依次传 SHMEM 对称区基址、上一轮末票号和槽数。

单个形状用 `M`、`N`、`K` 指定。批量运行仓库用例时，按所需卡数设置上述启动环境，执行 `DTYPE=mxfp8 CSV_FILE=scripts/test_shapes.csv bash scripts/run.sh`，或将 `DTYPE` 改为 `bf16`。CSV 列顺序为 `DTYPE,M,K,N`，其中 MXFP8 小形状覆盖不同 K tile、scale 分组和尾块。

## SHMEM 与窗口同步

每卡默认使用 4 个槽（`RING_SLOTS=4`），每窗默认 512 行（`WINDOW_ROWS=512`）。窗口按递增的 `ticket` 编号，从 1 开始。每个接收 rank 在自己的 SHMEM 上记录以下进度。

1. **数据到达。** 发送 AIV 把本窗的 A（MXFP8 还包括 AScale）发往对端接收槽，并将票号写入对端的 `ready[来源 rank]`。UDMA 等数据写完再发通知。RDMA 在同一条队列上依次提交数据和通知。本卡分片由 AIC 直接从普通 GM 读取。
2. **开始计算。** 两种格式的 AIC 都先计算本卡的 K 分段，再按 rank 顺序遍历其他来源。首次读取某个远端来源前调用公共 `WaitSource(source, ticket)`，该来源的 A 和可选 AScale 到齐即可计算；输入视图缓存已就绪的来源。所有分段使用 FP32 累加，最后一次性转为 BF16 输出。协调 AIV 仍在所有其他 rank 的 `ready` 都达到本窗票号后推进本卡的 `frontier`，用于限制接收槽的释放进度。公共 ready 的 `WaitReady`、`WaitAll` 语义不变，其他算子仍可使用整窗等待。
3. **释放接收槽。** 每个 AIC 读完本窗输入后写 `done[核号]`，后续乘加和 C 回写仍可继续。没有分到 tile 的 AIC 可直接写 `done`。协调 AIV 按最慢 AIC 的进度推进本卡的 `free`，且不会超过所有来源都到齐的 `frontier`。例如，默认 4 槽时，发送端确认目标卡 `free >= 1`，才可以用第 5 窗覆盖第 1 窗。

RDMA 还使用本地 SHMEM 发送暂存区，复用发送槽前须确认上一笔使用该槽的 RDMA 请求已完成。连续调用时，各 rank 在轮次之间通过屏障同步，沿用同一布局时票号继续递增。槽数通过 `RING_SLOTS` 指定，至少为 2；用户堆按布局所需大小分配。窗高支持 256 的正整数倍。

Host 从当前设备读取 AIC 核数，kernel 使用实际启动的核数分配计算和尾窗任务。尾窗以 16 行为单位切分 M，遍历允许的分块数，并用各核前面窗口与尾窗累计处理的对齐行数估算负载，选择峰值最小的切分。行数为 256 整倍数的最后一窗也参与同一比较，包括完整的通信窗口。普通分块始终作为候选，同分时保留普通分块。所有重切分或重分配候选都要求最忙核的累计 MatMul 次数不超过普通分块，包括 M 分块数不变、只改变核分配的情况；N 方向有不完整块时保留普通分块。策略不依赖固定机型、核数或特定 shape。
