# Ascend 950 Hierarchical AllToAll

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

每卡把数据和对应的缩放因子分成等大的目标块。来源 i 将第 j 块直接写入目标 j 的第 i 个接收槽，满足 `output_j[i] = input_i[j]`，缩放因子以相同方式交换。样例逐字节验证传输结果，不进行量化或矩阵乘。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Ascend 950PR&950DT 系列产品 | 通信方式为本卡 MTE、同机其他卡 UDMA、跨机 RDMA。组内外按编译期的 `GROUP_SIZE` 区分，分组必须与实际服务器边界一致。 |

## 样例参数说明

`RankSize` 为总卡数，`m`、`n` 是发往单个目标的行数和列数。下表给出每卡逻辑形状，未计入各槽尾部的填充。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `input` | 输入 | `[RankSize, m, n]` | FP8 E4M3 | 按目标 rank 排列的行主序矩阵。 |
| `inputScale` | 输入 | `[RankSize, m, n/32]` | FP8 E8M0 | 每行每 32 个值对应一个缩放因子。 |
| `output` | 输出 | `[RankSize, m, n]` | FP8 E4M3 | 按来源 rank 排列。 |
| `outputScale` | 输出 | `[RankSize, m, n/32]` | FP8 E8M0 | 与接收数据使用相同的来源顺序。 |

## 使用约束

- `m`、`n` 为正整数，`n` 能被 32 整除。每个目标的有效字节数为 `m × n + m × (n/32)`，两种张量分别按 32 字节对齐。
- 运行脚本每机使用 1 至 16 卡，本地设备编号必须从 0 开始连续排列，总卡数不超过 32。各机参与卡数相同，编译和运行的 `GROUP_SIZE` 均设为该卡数。
- 每个对端使用 1、2 或 4 个队列对（`QP_NUM`），各节点设置相同。所有同组对端的已配置队列都须有可用的 UDMA 路由。

## 编译运行与验证

### 1. 编译样例

两端使用相同的 CANN、SHMEM、网络后端及用例文件。生成数据使用支持 `torch.float8_e4m3fn` 的 CPU 版 PyTorch 即可。命令从 CATCCOS 仓库根目录执行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd examples/ascend950_hierarchical_alltoall

# HNS_1825 示例。根据 SHMEM SDK 和目标网卡固件选择 0 或 1。
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1
GROUP_SIZE=16 bash scripts/build.sh
```

- [build.sh](scripts/build.sh) 默认给 SHMEM 传入 `-soc_type Ascend950` 和启用 RDMA、多链路的参数。XSCALE 平台请改设 `SHMEM_RDMA_BACKEND=XSCALE`，并执行 `unset SHMEM_HNS_1825_PI_ON_CHIP`。
- [setup.sh](../utils/setup.sh) 会复用已有的安装目录。切换 SDK 前核对 `version.info`、源码提交、固件和后端。运行脚本会比较当前 SDK 与构建时保存的版本快照。
- 两端都要完成设备和网卡配置。HNS_1825 使用自动拓扑时，检查驱动提供的 UDMA 信息和 `/var/run/ascend-topologyd/virtualTopology.xml` 中的 RoCE 地址。详见 [SHMEM RDMA 样例](https://gitcode.com/cann/shmem/blob/7719d8845c83cf240c28ee243b7a33c5716deee6/examples/rdma_demo/README.md)。

### 2. 单机运行

```bash
NODE_RANK=0 NODE_COUNT=1 GROUP_SIZE=16 IPPORT='tcp://127.0.0.1:8788' \
    bash scripts/run.sh 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

如只使用两张卡，用 `GROUP_SIZE=2 bash scripts/build.sh` 重新构建，再执行 `GROUP_SIZE=2 bash scripts/run.sh 0,1`。

### 3. 双机 32 卡

两端各 16 卡。提前设置 `RANK0_IP` 为节点 0 的可达地址，确认端口空闲。两台机器在各自的样例目录中执行相同的公共配置。

```bash
export NODE_COUNT=2 GROUP_SIZE=16 QP_NUM=1
export IPPORT="tcp://${RANK0_IP:?请设置节点 0 的 IP}:8788"
export DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

```bash
# 节点 0，rank 0～15
NODE_RANK=0 bash scripts/run.sh "$DEVICES"
```

```bash
# 节点 1，rank 16～31
NODE_RANK=1 bash scripts/run.sh "$DEVICES"
```

每卡的统计应显示 `mte=1 udma=15 rdma=16`。测试多 QP 时，在两端将 `QP_NUM` 同时改为 2 或 4，再执行各自的启动命令。一个对端仍由一个 AIV 负责。

### 4. 检查结果

[run.sh](scripts/run.sh) 读取 [test_shapes.csv](scripts/test_shapes.csv) 的 `m,n` 两列，默认覆盖 64、257 和 1024 行。可用 `CSV_FILE` 指定文件，用 `PYTHON` 选择解释器。

- [gen_data.py](scripts/gen_data.py) 按来源和目标卡号生成输入和参考值。每台机器只需生成本机数据。
- [verify_result.py](scripts/verify_result.py) 逐字节检查数据、缩放因子和对齐区域。各卡日志需出现 `PASS rank=N`，两端全部用例输出 `[PASS]` 且脚本返回 0。
- 日志默认在 `scripts/logs/<时间戳>-node<节点号>-qp<队列数>/world<总卡数>_m<m>_n<n>/`。`rank<N>.log` 记录单卡结果，`data/` 存放输入、参考值和输出。可用 `LOG_DIR` 指定日志根目录。初始化失败时，在两端设置 `SHMEM_LOG_LEVEL=INFO` 并查找最早的错误。

对于 rank `<r>`，发送输入文件为 `rank_<r>_a.bin` 和 `rank_<r>_a_scale.bin`，结果文件为 `output_<r>.bin` 和 `output_scale_<r>.bin`，对应标杆文件为 `golden_<r>.bin` 和 `golden_scale_<r>.bin`。每个文件按对端编号升序保存槽位，并包含对齐填充。

若日志出现 `invalid ip_port`，检查两端完整的 `tcp://IP:port` 地址；若建链失败，确认 rank 0 已监听且两端可访问同一地址；若出现 `aclshmemx_init_attr failed`，从 rank 日志中最早的 SHMEM 错误开始检查拓扑 XML、驱动和实际加载的 SDK。

## 实现说明

| 组件 | 本例的用法 |
| --- | --- |
| [分层调度](../../docs/zh/api/comm/block/comm_block_hierarchical_swizzle.md) | 每个 AIV 负责一个目标，最多 32 个。MTE 每块 64 行，末块按剩余行数裁剪。网络路径对数据、缩放因子各调度一个逻辑块。 |
| [块搬运](../../docs/zh/api/comm/block/comm_block_hierarchical_copy.md) | MTE 按 Tile 搬运。网络路径按队列切分连续片段，行间有填充时逐行传输有效列。 |
| [完成通知](../../docs/zh/api/comm/tile/tile_hierarchical_ready.md) | 同一个 AIV 传完数据和缩放因子再发布标记。AIV 0 用 `WaitAll` 等待全部来源，AIC 0 用 `WaitReady` 等待本卡汇总。 |
| [全卡同步](../../docs/zh/design/synchronization.md) | 输入就绪和输出结束时分别执行分层屏障，确保对应资源可用。 |

复用同一通知区时，每次发送使用递增的非零 `epoch`。接收数据保留到消费完成，循环使用接收槽时还需要消费者发出释放信号。

## 相关文档

[算子总览](../../docs/zh/operators.md) · [`ascend950_hierarchical_alltoall.hpp` 模板](../../docs/zh/api/comm/kernel/ascend950_hierarchical_alltoall.md) · [`ascend950_hierarchical_barrier.hpp` 模板](../../docs/zh/api/comm/kernel/ascend950_hierarchical_barrier.md)
