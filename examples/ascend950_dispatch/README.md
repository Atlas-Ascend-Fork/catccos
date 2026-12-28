# Ascend 950 Dispatch

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

本样例用于 MoE 专家并行。每卡对 BF16 token 逐行动态量化，按外部提供的 top-k 路由发送到目标卡，输出 INT8 token、反量化缩放因子和路由元数据。专家选择由调用方完成。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | MTE PUT。两条路径都用 `BlockQuantizeBf16Int8` 量化。`M < 512` 时直接写入目标卡 SHMEM 接收区，`M ≥ 512` 时先重排，再分块发送。 |

- 同一 token 命中同一个 rank 上的多个专家时，X 和 scale 只发送一份，top-k 索引及权重保留各专家槽位。
- 全局专家按 rank 连续、等量分布，接收时将全局专家索引转换为目标 rank 的本地专家索引。
- 接收结果按源 rank 升序排列，同一源 rank 内按原始 token 顺序排列，不按专家展开。
- 支持连续 rank 分组，通过 group-aware 调度分散目的访问、均分发送工作，不改变模型路由。
- 支持不同 rank 接收数量不相等、零接收和非整 tile 尾块，输出只包含有效行，不追加 padding token。
- 支持输出直接引用 SHMEM 接收区，或复制到调用者提供的独立 GM 输出缓冲。

## 样例参数说明

### Shape 符号

| 符号 | 含义 |
|---|---|
| `M` | 每 rank 输入 token 数，即本样例的 BS / token per rank |
| `H` | 每个 token 的 hidden 维度，CSV 中的 `K` 列对应此维度 |
| `RankSize` | EP rank 数，即 `rankSize` |
| `T` | 每 token 的 top-k 槽位数，即 `numTopk` |
| `E` | 专家总数，每 rank 部署 `E/RankSize` 个专家 |
| `N` | 本 rank 实际接收 token 数，即 `rankPrefixMatrix[RankSize-1, rankIdx]` |
| `O` | 输出缓冲的 token 容量，即 `numOutputTokens`，本样例设置 `O=N` |
| `S` | 本 rank 的实际发送份数，即 `sum(numTokensPerRank)`，包含发给自身的份数 |

以下名称对应 `DeviceOp::Arguments`。数据指针在接口中以 `GM_ADDR` 传递，
表中数据类型表示指针指向的元素类型。二维张量采用连续行优先布局，GM 行间不插入 padding。

### 输入

| 参数 | 输入输出 | Shape | 类型 | 说明 |
|---|---|---|---|---|
| `ptrX` | 输入 | `[M,H]`，RowMajor | BFLOAT16 / `bfloat16_t` | 本 rank 的原始 token 特征，每行独立量化 |
| `ptrTopkIdx` | 输入 | `[M,T]`，RowMajor | INT64 / `int64_t` | 每个 token 的全局专家索引，有效索引范围为 `[0,E)` |
| `ptrTopkWeights` | 可选输入 | `[M,T]`，RowMajor | FLOAT32 / `float` | 各 top-k 槽位的权重，`hasTopkWeights=true` 时有效，本样例启用，只随路由搬运，不乘入 X |
| `ptrNumTokensPerRank` | 输入 | `[RankSize]` | INT32 / `int32_t` | 本 rank 发往各目标 rank 的 token 数，同一 token→rank 去重后计数 |
| `ptrIsTokenInRank` | 输入 | `[M,RankSize]`，RowMajor | UINT8 / `uint8_t` | 非零表示该 token 需要发送到对应 rank，生成器使用0/1 |
| `ptrRankPrefixMatrix` | 输入 | `[RankSize,RankSize]`，RowMajor | INT32 / `int32_t` | 行为源 rank，列为目标 rank，`[s,d]` 表示源 rank 0至s发往d的包含式累积和，所有 rank 使用相同矩阵 |

路由张量和计数由调用者准备，必须相互一致，算子不在设备侧从 `ptrTopkIdx` 自动生成 mask 或全局 prefix。
本样例由 Python 预生成二进制文件。BF16 输入文件以 `uint16_t` 保存原始位模式，
device 按 `bfloat16_t` 解释，不做数值类型转换。

### 输出

| 参数 | 输入输出 | Shape | 类型 | 说明 |
|---|---|---|---|---|
| `ptrRecvX` | 输出 | `[O,H]`，RowMajor | INT8 / `int8_t` | 接收的量化 token，前 N 行有效 |
| `ptrRecvScales` | 输出 | `[O]` | FLOAT32 / `float` | 每行一个反量化 scale，近似恢复公式为 `x = recv_x * recv_scale` |
| `ptrRecvTopkIdx` | 输出 | `[O,T]`，RowMajor | INT64 / `int64_t` | 命中本 rank 的槽位转换为本地专家索引，其他槽位为-1 |
| `ptrRecvTopkWeights` | 可选输出 | `[O,T]`，RowMajor | FLOAT32 / `float` | 权重功能启用时，保留命中本 rank 的权重，其他槽位为0 |
| `ptrRecvSrcIdx` | 输出 | `[O]` | INT32 / `int32_t` | token 在其源 rank 输入中的行号，不是全局 token ID，源 rank 由接收分段和 prefix 确定 |

有效输出行数N取决于路由，各 rank 不要求相同。若 `O>N`，尾部不填充、不拷贝。
同 rank 多专家命中会保留多个有效 top-k 槽位，但只占一行 `recv_x`。

### 属性与调度参数

| 参数名 | 类别 | 类型 | 含义与约束 |
|---|---|---|---|
| `gemmShape` | 属性 | `Catlass::GemmCoord` | 取 `{M,1,H}`，用于描述 token 矩阵，不表示本算子执行 GEMM |
| `commBlockShape` | 属性 | `Catlass::MatrixCoord` | 取 `{commBlockM,H}`，限制通信块及 UB tile 的行数 |
| `rankIdx` | 属性 | `uint32_t` | 本 rank 编号，范围 `[0,RankSize)` |
| `rankSize` | 属性 | `uint32_t` | EP通信域大小，本样例范围 `[1,128]`，复用项目的 `MAX_RANK_SIZE` 限制 UB 路由表容量 |
| `groupSize` | 属性 | `uint32_t` | 连续分组的卡数，范围 `[1,RankSize]`，尾组可以不足该数 |
| `commInterval` | 属性 | `uint32_t` | 正整数，重排路径每个目标每轮窗口最多包含 `commInterval × ceil(AIV数/RankSize)` 个通信块，且不超过M行，Direct路径不使用该参数调度 |
| `numTopk` | 属性 | `uint32_t` | T，本样例要求 `1 <= T <= min(RankSize,128)` |
| `numExperts` | 属性 | `uint32_t` | E，本样例取 `RankSize × expertsPerRank`，`expertsPerRank>0` |
| `numOutputTokens` | 属性 | `uint32_t` | O，输出容量，调用者应保证能容纳N行，本样例取N |
| `hasTopkWeights` | 属性 | `bool` | 是否搬运 top-k 权重，本样例固定为true |

## 使用约束

- 所有 rank 使用相同的M、H、T、E和分组/调度配置，并选择相同 kernel，本样例不提供各 rank 不同输入M的运行模式。
- `M>0`、`H>0`、`commBlockM>0`，`commBlockM` 可以大于M，尾块按实际行数裁剪。
- `RankSize*M` 不超过 `uint32_t` 上限，路由计数及 prefix 还必须可由 INT32 表示。SHMEM 申请量须在可用堆容量以内。
- H不要求32 B对齐。量化 UB 需求为 `2048 + 11*roundUp(H,128) + 32` 字节，
  必须不超过 `Catlass::Arch::Ascend950::UB_SIZE`（248 KiB），以 `BlockQuantizeBf16Int8::CanImplement(H)` 为准。
- 输入仅支持有限 BF16 值。全零行输出全零INT8和scale=0，非零行的 `127/max(abs(x))` 必须能由FP32表示。
- 专家索引、mask、每目标计数和全局 prefix 必须描述同一份路由，容量预留不会自动修复不一致的路由。
- group调度只改变访问顺序和工作分配，不能消除目标rank/group热点，也不保证所有shape都能满核。
- 同一通信轮次不能混用Direct与重排kernel，它们的同步阶段不同。

## 编译运行与验证

准备好 CANN/Bisheng、SHMEM 及 Python 3 环境后，在 **CATCCOS 仓库根目录** 执行以下命令。构建脚本调用 `examples/utils/setup.sh` 配置依赖。

```bash
bash examples/ascend950_dispatch/scripts/build.sh

# 8卡功能测试
bash examples/ascend950_dispatch/scripts/run.sh 0,1,2,3,4,5,6,7

# 16卡功能测试
bash examples/ascend950_dispatch/scripts/run.sh \
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

`run.sh` 逐行读取 `scripts/test_shapes.csv`，调用 `get_data.py` 生成输入/golden，
启动各rank的原生程序，再由 `verify.py` 校验五类输出。
数据写入 `examples/ascend950_dispatch/out/`，下一shape会替换该目录中的二进制测试数据。

### 自定义 shape 与校验

`scripts/test_shapes.csv` 的列含义见下表。修改或增加行即可调整功能测试形状。

| 列 | 含义 |
|---|---|
| `M` | 每个 rank 输入token数 |
| `K` | hidden维度H |
| `group_size` | 每组rank 数 |
| `top_k` | 每个 Token 专家槽位数T |
| `experts_per_rank` | 每个 rank 专家数，总专家数为 `RankSize` 乘以该值 |
| `comm_block_m` | 通信块/UB tile的最大行数 |
| `comm_interval` | 重排路径每轮窗口的块数 |
| `route_mode` | 可选值为 `balanced`（默认）、`duplicate`（同token多专家命中同rank）、`skewed`（目标集中在首组，其他rank零接收） |

功能shape覆盖BS=1、2、4、8、12、16、20、24、28、32，以及非对齐hidden、511/512/513算法切换边界和非均衡路由。
`recv_x`、`recv_topk_idx`、`recv_topk_weights`、`recv_src_idx` 按位校验，
`recv_x_scales` 使用 FP32 相对误差 `1e-5`、绝对误差0，全零输入的scale必须为0。

## 数据布局与同步

[调度器](../../docs/zh/api/comm/block/comm_block_scheduler_dispatch.md) 用同一份路由确定发送数量和写入位置。对来源 `s`、目标 `d`，记 `prefix[s,d]` 为从来源 0 到 s 的累计行数。来源 s 写入区间 `[prefix[s-1,d], prefix[s,d])`，当 s 为 0 时起点取 0。多个专家位于同一目标卡时，一个 Token 只发送一次，保留所有命中的专家槽位。

[通信块](../../docs/zh/api/comm/block/comm_block_dispatch.md) 将特征值、缩放因子、专家索引、权重和原行号分别存放。输出可以直接引用对称接收区，也可以拷回独立 GM。使用前者时，要等消费者读完再复用接收区。

### 对称内存预算

每卡预留 1 GiB SHMEM 堆，按实际形状分配下表中的区域。`roundUp(x, 32)` 表示按 32 行向上取整。有效行之间没有填充。

| 区域 | 预留行数 | 每行字节数 |
| --- | --- | --- |
| 接收 | `roundUp(RankSize × M, 32)` | `H + 12 × T + 8` |
| 重排 | 直发为 0，其他情况为 `roundUp(M × T, 32)` | `H + 12 × T + 8` |
| 量化 | `roundUp(M, 32)` | `H + 4` |

接收区按最坏情况预留。即使各卡的实际接收量不同，各区域在每卡上的起点也要一致。量化输入和缩放因子不能与有效接收区重叠。

## 性能测试

先完成精度校验。在仓库根目录加载配套的 CANN、SHMEM，确认 `msprof` 可用。下例使用单机 16 卡，测试目录须为新目录。

```bash
source 3rdparty/shmem/install/set_env.sh
RUN_DIR="./tmp/dispatch_$(date +%Y%m%d-%H%M%S)"
python3 examples/ascend950_dispatch/scripts/run_perf.py run --ep 16 --output "$RUN_DIR"
# 仅重新汇总保存的采样结果
python3 examples/ascend950_dispatch/scripts/run_perf.py summarize "$RUN_DIR" --output "$RUN_DIR/performance.csv"
```

| 参数 | 含义 |
| --- | --- |
| `--ep`、`--devices` | 卡数和设备列表，默认从 0 开始连续取卡。 |
| `--group-size` | 同一通信组的卡数，默认 4，须整除 EP。设备排列应匹配实际拓扑。 |
| `--iters` | 每次测试的迭代数，至少 100。 |
| `--op-pattern` | 任务匹配规则，默认匹配 dispatch。 |

[run_perf.py](scripts/run_perf.py) 采用均衡路由，形状独立于功能 CSV。它从每卡 `op_summary*.csv` 读取 `Task Duration(us)`，取最后 100 次中最快的 70 次求平均，再对各卡的平均值求平均。分位数使用各卡入选的全部样本。若无结果，检查 `node_0/tprs_<M>/rank_<r>.log` 和导出的任务名。

`performance.csv` 使用每卡逻辑载荷 `M × 3584 × 8` 字节，含本卡路由，不含元数据。带宽按 `载荷 × 10⁶ / 平均耗时(μs) / 1024³` 换算。利用率以 Ascend 950PR&950DT 系列产品 目标平台的通信链路理论参考值 196 GiB/s 计算，该值不是跨平台实测保证。比较前需统一 EP、路由、量化类型和计时范围。

性能测试脚本固定 `top-k=8`，专家总数为 384。`EP` 可取 8 到 128，且必须整除 384。`--master` 默认是 `tcp://127.0.0.1:27029`，`--timeout` 默认是每个 shape 1800 秒。

报告的平均值只包含选中的 Kernel 采样，不包含编译、数据生成和 SHMEM 初始化。需要评估端到端时延或物理链路利用率时，应单独统计，并注意同一 rank 上多个专家可能共享一次 token 搬运。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_dispatch.hpp` 模板](../../docs/zh/api/comm/kernel/ascend950_dispatch.md) · [`ascend950_dispatch_direct.hpp` 模板](../../docs/zh/api/comm/kernel/ascend950_dispatch_direct.md)
