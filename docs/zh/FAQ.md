# 常见问题

[English](../en/FAQ.md)

[文档索引](../README.md) · [算子总览](operators.md) · [C++ 快速上手](quickstart.md)

以下命令从 CATCCOS 仓库根目录执行。排查多卡任务时，保留各 rank 的日志，先定位最早失败的进程和步骤。

## 环境与编译

### Ascend 950 上应该编译哪个样例？

先用 `npu-smi info` 确认设备型号和空闲卡，再对照[算子总览](operators.md)选择平台及通信方式。Ascend 950PR&950DT 系列产品可从[双卡 MatMul + ReduceScatter](../../examples/ascend950_matmul_reduce_scatter/README.md) 开始。样例脚本为 SHMEM 传入 `-soc_type Ascend950`，为 CMake 传入 `-DCATLASS_BISHENG_ARCH=a5`。配置日志应出现 `Ascend950 kernel arch (dav-c310)`。

### CMake 找不到 bisheng，或提示缺少 C++ 标准头文件怎么办？

先加载所用 CANN 的 `set_env.sh`，检查 `ASCEND_HOME_PATH`。项目在该目录下查找 `tools/bisheng_compiler/bin/bisheng` 和 `compiler/ccec_compiler/bin/bisheng`。手动配置 CMake 时可用 `-DCCEC=/实际路径/bisheng` 指定编译器。若报 `cstdint file not found`，用 `bisheng -v -E -x c++ /dev/null` 检查选中的 GCC 和头文件目录，确认已安装对应版本的 C++ 标准库开发包。详见[环境要求](../../README.md)。

### 为什么改了 SoC 或 RDMA 后端，仍然加载旧 SHMEM？

[setup.sh](../../examples/utils/setup.sh) 优先使用有效的 `SHMEM_HOME_PATH`，其次复用仓库中的安装目录。已有安装时，新的构建参数可能被忽略。先核对主仓记录的提交、当前子模块和实际 SDK。

```bash
git rev-parse HEAD:3rdparty/shmem
git submodule status 3rdparty/shmem
sdk="${SHMEM_HOME_PATH:-$PWD/3rdparty/shmem/install}"
printf '%s\n' "$sdk"
grep -E '^(SOC Type|Commit Id|RDMA Backend)' "$sdk/version.info"
```

切换平台或后端时，使用与目标匹配的 SDK，并在同一环境下重新编译样例。遇到 `SHMEM SDK differs` 时，检查运行脚本读取的 SDK 与编译时保存的 `version.info` 快照。部分脚本直接加载 `3rdparty/shmem/install/set_env.sh`，应同时检查该路径。

## 初始化与运行

### 多卡启动停住，或报 `aclshmemx_init_attr failed` 怎么查？

1. 用 `npu-smi info` 核对设备是否可用，检查各进程的 rank 编号、设备映射和总卡数。若某个 rank 提前退出，先解决它的首条报错。
2. 跨机时确认各节点使用同一 rank 0 地址和端口，且地址从其他节点可达。在 rank 0 机器上用 `ss -ltn` 检查启动前有无端口冲突、启动后是否监听。
3. 对[分层 AllToAll](../../examples/ascend950_hierarchical_alltoall/README.md)，各节点本地卡号须从 0 开始连续排列。编译和运行的 `GROUP_SIZE` 均应等于每机参与卡数，分组须匹配真实通信域。用 `SHMEM_LOG_LEVEL=INFO` 重跑，在 rank 日志中查找最早的 `[shmem]` 错误。
4. 若初始化已完成，只有多轮运行停住，检查发送槽复用前的完成等待、各 rank 进入屏障的顺序及接收标记。参见[同步机制](design/synchronization.md)。

### 换了卡数，为何用例被跳过或提示形状不合法？

先看样例的 CSV 表头和每卡输入定义。常见的 `M,K,N` 与可执行程序的参数顺序可能不同。以 [QuantMatmul + AllToAll](../../examples/ascend950_quant_matmul_alltoall/README.md) 为例，`K` 必须是 32 的倍数，`N` 能被 `RankSize` 整除，且 `N/RankSize` 满足 MX 的 256 列或 BF16 的 128 列对齐。若使用 8 卡运行 MX，`N=1024` 时每卡只有 128 列，改为 `N=2048` 后每卡有 256 列。

## 精度与性能

### 命令结束后怎样判断精度通过？

核对实际执行的用例数、各 rank 退出状态及比较结果。`[SKIP]` 和 `[SKIP VERIFY]` 不计入精度通过。检查输出时留意两点。

- [MatMul + ReduceScatter](../../examples/ascend950_matmul_reduce_scatter/README.md) 将各卡行块拼成一个 `output.bin`。按卡输出的样例则需逐一核对 `output_<rank>.bin` 与对应的参考文件。
- 若文件大小正确而数值不符，先核对切分轴、来源顺序和输出类型。MX 输入还应核对缩放因子的分组、打包顺序与 B 的存储布局。例如[沿 N 轴切分的 MXFP8 样例](../../examples/ascend950_mxfp8_matmul_alltoall/README.md) 若误用沿 M 轴的参考数据，元素总数相同，排列却不同。

### 为什么脚本报告的耗时和端到端耗时差别很大？

先确认统计范围是否包含数据生成、初始化和同步，再对齐卡数、设备映射、形状、路由、预热与采样次数。例如 [Dispatch 性能测试](../../examples/ascend950_dispatch/README.md) 从 `msprof` 导出的 `op_summary*.csv` 读取 `Task Duration(us)`。每个 rank 取最后 100 次中的最快 70 次，先逐卡平均，再跨卡平均。慢样本已被过滤，分析长尾时应回看原始记录和最慢 rank。若缺少导出文件，先检查对应的 `rank_*.log` 和 profiler 输出目录。
