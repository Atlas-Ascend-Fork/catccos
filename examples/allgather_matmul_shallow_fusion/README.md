# AllGather + MatMul（浅融合）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡按来源 rank 的顺序沿行拼接 A，再与本卡 B 相乘。来源卡 `i` 的结果占用 `C[i × M : (i + 1) × M, :]`，值为 `Aᵢ × B`。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品 | AIV 通过 MTE GET 读取其他卡的 SHMEM 数据，按轮交换就绪信号。AIC 计算聚集后的 A 与本卡 B 的乘积。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 本卡左矩阵，按行存储。 |
| `B` | 输入 | `[K, N]` | FP16 | 逻辑形状不变，存储顺序由 `transB` 控制。 |
| `C` | 输出 | `[RankSize × M, N]` | FP16 | 每个来源连续占 M 行。 |

## 使用约束

- 脚本仅用于单机。CSV 回归支持 2、4、8、16 卡，单个用例支持 2、4、8、16 卡。设备必须可通过 SHMEM 互访，编号互异且升序排列。
- M、N、K 为正整数，须在 `uint32_t` 范围内。A 固定行主序。`transB = 0`（默认）时 B 按 `[K, N]` 存储，`transB = 1` 时按 `[N, K]` 存储。
- 两种布局均先按非转置输入生成 ACLNN 标杆，要求 `K、N ≤ 65535`。以下容量限制针对每卡 1 GiB SHMEM 数据区，输入输出、同步标志、工作区和标杆还需额外内存。
- 96 KiB 通信缓冲须能放下一行 FP16 输入，要求 `K ≤ 49152`。共享数据量须满足 `2 × RankSize × M × round_up(K, 256) < 1073741824` 字节。

## 编译运行与验证

### 编译与单例运行

在仓库根目录的 Bash 中执行。环境准备遵循[仓库说明](../../README.md)，并加载与目标硬件匹配的 CANN toolkit、PyTorch 和 `torch_npu`。已有匹配的 SHMEM 安装时可先加载其 `install/set_env.sh`。

```bash
source "${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
source examples/utils/setup.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch, torch_npu, numpy, scipy'
bash examples/allgather_matmul_shallow_fusion/scripts/build.sh /tmp/catccos-build
run_root=$(mktemp -d /tmp/allgather_matmul_shallow_fusion.XXXXXX)
CATCCOS_SEED=2026 bash examples/allgather_matmul_shallow_fusion/scripts/run.sh 0,2 3 257 255 \
    /tmp/catccos-build/bin "$run_root/case"
```

编译目标为 `dav-c220`。首次使用空的构建目录，切换源码、CANN、SHMEM 或硬件后更换目录。请保留完整的 `bin/`，其中包含 `liballgather_matmul_shallow_fusion_impl.so`。

### CSV 批量运行

```bash
bash examples/allgather_matmul_shallow_fusion/scripts/run.sh 0,2 /tmp/catccos-build/bin
```

[scripts/test_shapes.csv](scripts/test_shapes.csv) 的列顺序为 `M,K,N,transB,seed`。CSV 用每行的种子生成数据。自定义用例按 `M N K` 传参，默认随机生成数据，可设置 `CATCCOS_SEED=2026` 在相同环境下复现。

```text
run.sh device_id_list [bin_dir [new_output_dir]]
run.sh device_id_list M N K bin_dir new_output_dir [transB]
allgather_matmul_shallow_fusion rank_size rank_id ip_port M N K data_path [device_id_list [transB]]
```

`bin_dir` 默认是 `/tmp/catccos-build/bin`。指定的 `new_output_dir` 必须尚不存在，批量运行时可省略以使用临时目录。脚本设置 `ASCEND_RT_VISIBLE_DEVICES`，传给程序的是局部编号 `0,1,…`。直接启动时每个 rank 对应一个进程，布局、形状和通信参数须一致。

`CATCCOS_PORT` 默认为 18871，`CATCCOS_TIMEOUT` 默认为每个 rank 120 秒，不含生成和校验时间。并发任务需使用不同端口、输出目录和空闲设备。

### 结果验证

输入为 `rank_<id>_a.bin` 和 `rank_<id>_b.bin`。各卡的 A、B 使用相同的测试数据，结果分别写入 `rank_<id>_output.bin`。

脚本用 `gen_data.py agmm --double-golden` 生成 CPU FP32 和 ACLNN FP16 双标杆，调用 `verify_result.py --golden_low` 比较结果。批量运行时每行对应一个 `case-<序号>/`，其中 `output/` 保存数据，`gen-data.log`、`rank-<id>.log` 和 `verify-<id>.log` 分别记录生成、执行和校验过程。所有校验均应显示 `PASS`，任一用例失败会返回非零退出码。

## 相关文档

[`allgather_matmul_shallow_fusion.hpp` 模板](../../docs/zh/api/dgemm/kernel/allgather_matmul_shallow_fusion.md) · [算子总览](../../docs/zh/operators.md)
