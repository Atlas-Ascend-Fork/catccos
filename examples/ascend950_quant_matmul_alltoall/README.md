# Ascend 950 QuantMatmul + AllToAll

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡先独立完成矩阵乘，再沿 N 轴均分乘积。目标卡 j 从每个来源 i 接收第 j 个列块，按来源卡号沿行拼接为 Y。令 `w = N/RankSize`，本卡逻辑乘积为 `C_i = A_i @ B`，则 `Y_j[i*M:(i+1)*M, :] = C_i[:, j*w:(j+1)*w]`。MX 输入按缩放因子反量化后做乘加，BF16 输入直接相乘。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | 通信方式为本卡 AIC 直写 Y、同机其他卡 UDMA PUT、跨机 RDMA PUT（RoCE）。分组由编译期的 `CATCCOS_HIERARCHICAL_GROUP_SIZE` 决定，须与实际拓扑匹配。 |

## 样例参数说明

`RankSize` 为参与通信的总卡数，每张卡对应一个 rank。`M` 为本卡 A 的行数，`K` 为公共维度，`N` 为 B 的列数。下表给出每卡逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | MXFP8 E4M3 / MXFP4 E2M1 / BF16 | 各卡独立的行分片。 |
| `B` | 输入 | `[K, N]` | 与 A 相同 | 各卡共享的权重。 |
| `aScale` | 输入 | `[M, K/32]` | FP8 E8M0 | 仅 MX 输入需要，每行沿 K 轴每 32 个值一组。 |
| `bScale` | 输入 | `[K/32, N]` | FP8 E8M0 | 仅 MX 输入需要，每列沿 K 轴每 32 个值一组。 |
| `Y` | 输出 | `[RankSize × M, N/RankSize]` | BF16 | 来源 i 写入第 i 段 M 行。 |

A、B、Y 均按行存储。MX 的缩放因子组数补齐到偶数，`aScale` 存为 `[M, ceil(K/64), 2]`，`bScale` 存为 `[ceil(K/64), N, 2]`。MXFP4 每字节存放两个值。

## 使用约束

- `RankSize` 取 2 至 32，最多两台机器。`rpn` 取 1 至 16，须与编译时的组大小一致，默认 16。跨机时各节点从设备 0 开始连续选卡。
- Host 要求 `1 ≤ AIC 核数 ≤ 64`，且 `2 × AIC 核数 ≥ RankSize`，确保每个目标对应一个 AIV。
- `M`、`K`、`N` 为正整数，`K` 为 32 的倍数，`N` 能被 `RankSize` 整除。MX 格式要求 `w` 为 256 的倍数，BF16 要求 `w` 为 128 的倍数。
- 每个对端用 `lanes` 个数据队列对（QP），范围 1 至 4。每轮 `H = M0 × QMMA_OPT_COMM_INTERVAL`，最多 8192 行。单个队列的窗口大小 `ceil(H/lanes) × w × 2` 字节不能超过 256 MiB。

## 双卡示例与分轮流水

两卡使用 MXFP8，`M = 769`、`K = 256`、`N = 1024`。卡 0 取每个来源的左 512 列，卡 1 取右 512 列，两卡的 Y 均为 `[1538, 512]`。显式设置 `QMMA_OPT_COMM_INTERVAL=2`，配合 `M0 = 128`，每轮最多处理 256 行。前 3 轮各处理 256 行，末轮只处理第 768 行，发送槽按 0、1、0、1 轮换。

![两卡 QuantMatmul AllToAll 的分轮数据流](../../docs/zh/images/quant_matmul_alltoall.svg)

1. **计算。** AIC 依次处理跨机、同机、本卡目标。远端列块写入 `TX[round % 2][peer]`，本卡列块直写 Y，无需保存整张 C。每个 AIC 按目标发布完成标记，标记独占 64 字节，含 epoch 和绝对轮次。
2. **发送。** `HierarchicalCommSwizzle` 将一个 AIV 分给一个目标。该 AIV 只等本目标的所有 AIC 标记到齐，再调用 `CommBlock` 发送整个窗口。远端按来源和绝对行号定位 Y。
3. **复用。** 只申请 `min(2, ceil(M/H))` 个发送槽。需要复用时，AIV 逐队列等待 UDMA 完成，RDMA 由 `CommBlock` 等待完成。本卡所有 AIV 汇合，包括负责本卡目标的 AIV 和空闲 AIV，通过 `slotReleased` 通知 AIC，随后才能覆盖旧槽。
4. **收尾。** `TileHierarchicalReady::Notify` 确认剩余发送完成后复用 QP0 通知对端。AIV 0 用 `WaitAll` 等待本卡收齐全部来源。Host 在融合内核前后分别执行 `HierarchicalBarrier`，槽轮换只需卡内同步。

[设备配置](ascend950_quant_matmul_alltoall_device.h) 选择矩阵乘与通信模板，[Host 入口](main.cpp) 负责分块、资源检查和启动。通信打点覆盖 AIV 提交、按目标等待和回收前的队列等待。

## 编译运行与验证

### 1. 编译项目

加载 CANN 与 Python 环境，从仓库根目录进入样例。下面三条构建命令按实际机器和组大小选一条。单机运行也需要与指定后端匹配的 SHMEM SDK，脚本会检查 `version.info` 中的后端、SoC 和子模块版本。

```bash
cd examples/ascend950_quant_matmul_alltoall

# HNS_1825 机器
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh

# XSCALE 机器
SHMEM_RDMA_BACKEND=XSCALE bash scripts/build.sh

# 8+8 跨机时，group size 必须与 QMMA_RPN 一起改成 8
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh \
  -DCATCCOS_HIERARCHICAL_GROUP_SIZE=8
```

- 可用 `QMMA_BUILD_DIR` 指定其他构建目录，默认为 `build/ascend950_quant_matmul_alltoall/`。
- 构建产物：`build/ascend950_quant_matmul_alltoall/bin/ascend950_quant_matmul_alltoall`。

### 2. 运行单机示例

```bash
# 单机双卡 MXFP8，默认 shape（逐行读取 scripts/test_shapes.csv）
bash scripts/run.sh 0,1

# 对应双卡分轮图，四轮分别处理 256、256、256、1 行
QMMA_M=769 QMMA_K=256 QMMA_N=1024 QMMA_OPT_COMM_INTERVAL=2 \
  bash scripts/run.sh local 0,1 0

# 指定 fmt=2（BF16）与单组 shape，并设置通信轮粒度
QMMA_M=256 QMMA_K=64 QMMA_N=1024 QMMA_OPT_COMM_INTERVAL=3 \
  bash scripts/run.sh local 0,1 2
```

`run.sh` 按 [test_shapes.csv](scripts/test_shapes.csv) 的 `M,K,N` 列生成输入和参考数据，启动并逐个校验各 rank。每个执行的用例都应显示 `precision PASS` 和 `[PASS]`。CSV 中不兼容的用例会跳过，检查汇总里的 `skipped`。设置 `QMMA_SKIP_VERIFY=1` 时仅运行，`[SKIP VERIFY]` 表示未检查精度。默认日志位于 `QMMA_DATA_DIR/logs/<run>/shape.../rank<N>.log`。

**参数说明**：

```text
run.sh [local] <device_list> [fmt] [slots] [lanes] [rpn] [world_size] [rank_start] [ip_port]
run.sh cross <node_id> <node0_ip> [local_device_start]
```

| 参数 | 说明 | 默认 |
| :-- | :-- | :-- |
| `device_list` | 本机参与运行的 NPU 编号列表，逗号分隔 | 必填 |
| `fmt` | `0`=MXFP8，`1`=MXFP4，`2`=BF16 | 0 |
| `slots` | 旧命令行兼容字段，当前实现忽略 | 2 |
| `lanes` | 每个 peer 的数据 QP 数，范围 `1..4`；完成通知复用 QP0 | 1 |
| `rpn` | 每节点 rank 数（node-major 编址），必须匹配编译期 group size | 编译值（默认 16） |
| `world_size` | 总 rank 数，必须不小于 2 | 设备数 |
| `rank_start` | 本节点起始 rank id | 0 |
| `ip_port` | SHMEM 初始化地址，跨机时指定节点 0 的可达地址 | `tcp://127.0.0.1:8788` |

### 3. 环境变量

| 环境变量 | 说明 | 默认 |
| :-- | :-- | :-- |
| `QMMA_OPT_COMM_INTERVAL` | 每轮行数为 `M0 × interval`。BF16 N128 档 `M0=256`，范围 `1..32`。其余档位 `M0=128`，范围 `1..64` | `clamp(⌈M/256⌉, 1, 32)` |
| `QMMA_M` / `QMMA_K` / `QMMA_N` | 单组 shape 的三个维度 | 读 CSV |
| `QMMA_TEST_SHAPES` | 自定义 shape CSV 路径 | `scripts/test_shapes.csv` |
| `QMMA_BUILD_DIR` | 构建目录 | `build/ascend950_quant_matmul_alltoall` |
| `QMMA_DATA_DIR` | 数据、缓存与日志根目录 | `out/qmma/functional` |
| `QMMA_LOG_DIR` | rank 日志根目录 | `QMMA_DATA_DIR/logs` |
| `QMMA_SHMEM_HEAP_MB` | 对称堆大小（MiB，须为偶数）；不设置时按 shape 自动计算 | 自动 |

### 4. 跨机运行

两端使用同一构建、矩阵形状、格式、队列数与轮粒度，在两端都将 `NODE0_IP` 设置为节点 0 的可达地址。
以下按每台 16 卡运行。请在两台机器上将 `192.0.2.1` 换成节点 0 的实际 IP，各执行对应节点的命令。

```bash
# 节点 0（16 卡示例）
export NODE0_IP=192.0.2.1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 0 "$NODE0_IP"

# 节点 1
export NODE0_IP=192.0.2.1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 1 "$NODE0_IP"
```

- `run.sh cross <node_id> <node0_ip> [local_device_start]` 中，`node_id` 为 0 或 1，`local_device_start` 只能为 0。
- `QMMA_RPN` 每节点 rank 数，必须等于 `CATCCOS_HIERARCHICAL_GROUP_SIZE`；`QMMA_WORLD_SIZE`
  为总 rank 数，`QMMA_LANES` 为数据 QP 数，`QMMA_FMT` 指定格式，默认 0。
- 结果写入 `out/qmma/cross_node_P<RankSize>/node<node_id>/`。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_quant_matmul_alltoall.hpp` 模板](../../docs/zh/api/dgemm/kernel/ascend950_quant_matmul_alltoall.md) · [`ascend950_hierarchical_barrier.hpp` 模板](../../docs/zh/api/comm/kernel/ascend950_hierarchical_barrier.md) · [双卡分轮图](../../docs/zh/design/pipeline.md)
