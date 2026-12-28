# GroupedMatMul + AllToAllV（小 M）

[main.cpp](main.cpp) · [English](README_en.md)

## 功能说明

各卡先用本地专家的权重执行分组矩阵乘，再按 token 计数表将结果送回来源卡。每个来源按全局专家顺序接收 M 行。

| 支持产品型号 | 通信方式 |
| --- | --- |
| Atlas A2 系列产品 | AIV 通过 MTE PUT 将每组计算结果写入来源卡的 SHMEM 分片。 |

## 样例参数说明

`RankSize` 为参与通信的卡数，每卡一个 rank。`E` 为专家总数，`L = E / RankSize` 为每卡专家数。下表给出每卡的逻辑形状。

| 参数 | 输入输出 | Shape | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| `A` | 输入 | `[M, K]` | FP16 | 按本地专家和来源 rank 分组的输入。 |
| `B` | 输入 | `[L, K, N]` | FP16 | 本卡每个专家一份权重。物理布局由 `transB` 控制。 |
| `tokensPerExpert` | 输入 | `[RankSize, E]` | INT32 | 第 `i` 行第 `j` 列为来源卡 i 分配给专家 j 的 token 数。 |
| `C` | 输出 | `[M, N]` | FP16 | 回传给本卡的有效结果。 |

参数表中的专家侧输入 `A` 与回传结果 `C` 均按 `M` 行描述，对应样例数据脚本的均衡路由场景。一般非均衡路由时，专家输入行数是本卡专家接收总行数，回传结果行数是本卡原始发送总行数。

## 使用约束

- 脚本仅用于单机。CSV 回归支持 2、4、8、16 卡，单个用例支持 2 至 16 卡。设备必须可通过 SHMEM 互访，编号互异且升序排列。
- M、N、K 为正整数，须在 `uint32_t` 范围内。A 固定行主序。`transB = 0`（默认）时 B 按 `[K, N]` 存储，`transB = 1` 时按 `[N, K]` 存储。
- 两种布局均先按非转置输入生成 ACLNN 标杆，要求 `K、N ≤ 65535`。以下容量限制针对每卡 1 GiB SHMEM 数据区，输入输出、同步标志、工作区和标杆还需额外内存。
- `local_experts` 默认为 2，须为正整数，且 `RankSize × local_experts` 须在 `uint32_t` 范围内。M 必须能被 `RankSize` 整除。各卡使用相同的非负计数表，每行之和为 M，A 的行序与表中计数一致。
- 对称区按目标 rank 分片，要求 `2 × RankSize × M × N < 1073741824` 字节。样例按所需容量分配 A，多余行补零。

## 编译运行与验证

### 编译与单例运行

在仓库根目录的 Bash 中执行。环境准备遵循[仓库说明](../../README.md)，并加载与目标硬件匹配的 CANN toolkit、PyTorch 和 `torch_npu`。已有匹配的 SHMEM 安装时可先加载其 `install/set_env.sh`。

```bash
source "${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
source examples/utils/setup.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch, torch_npu, numpy, scipy'
bash examples/grouped_matmul_alltoallv_small_m/scripts/build.sh /tmp/catccos-build
run_root=$(mktemp -d /tmp/grouped_matmul_alltoallv_small_m.XXXXXX)
CATCCOS_SEED=2026 bash examples/grouped_matmul_alltoallv_small_m/scripts/run.sh 0,2 32 257 255 \
    /tmp/catccos-build/bin "$run_root/case"
```

编译目标为 `dav-c220`。首次使用空的构建目录，切换源码、CANN、SHMEM 或硬件后更换目录。请保留完整的 `bin/`，其中包含 `libgrouped_matmul_alltoallv_small_m_impl.so`。

### CSV 批量运行

```bash
bash examples/grouped_matmul_alltoallv_small_m/scripts/run.sh 0,2 /tmp/catccos-build/bin
```

[scripts/test_shapes.csv](scripts/test_shapes.csv) 的列顺序为 `M,K,N,transB,local_experts,seed`。CSV 用每行的种子生成数据。自定义用例按 `M N K` 传参，默认随机生成数据，可设置 `CATCCOS_SEED=2026` 在相同环境下复现。

```text
run.sh device_id_list [bin_dir [new_output_dir]]
run.sh device_id_list M N K bin_dir new_output_dir [local_experts [transB]]
grouped_matmul_alltoallv_small_m rank_size rank_id ip_port M N K data_path [device_id_list [local_experts [transB]]]
```

`bin_dir` 默认是 `/tmp/catccos-build/bin`。指定的 `new_output_dir` 必须尚不存在，批量运行时可省略以使用临时目录。脚本设置 `ASCEND_RT_VISIBLE_DEVICES`，传给程序的是局部编号 `0,1,…`。直接启动时每个 rank 对应一个进程，布局、形状和通信参数须一致。

`CATCCOS_PORT` 默认为 18871，`CATCCOS_TIMEOUT` 默认为每个 rank 120 秒，不含生成和校验时间。并发任务需使用不同端口、输出目录和空闲设备。

### 结果验证

输入文件为 `a_gm_<id>.bin`、`b_gm_<id>.bin` 和 `global_tokens_per_expert_<id>.bin`。输出 `output_<id>.bin` 前 M 行有效，其余补零至 `RankSize × M` 行。

脚本用 `gen_data_gmm_alltoallv.py gmmata --double-golden` 生成 CPU FP32 和 ACLNN FP16 双标杆，调用 `verify_result.py --golden_low` 比较结果。批量运行时每行对应一个 `case-<序号>/`，其中 `output/` 保存数据，`gen-data.log`、`rank-<id>.log` 和 `verify-<id>.log` 分别记录生成、执行和校验过程。所有校验均应显示 `PASS`，任一用例失败会返回非零退出码。

## 相关文档

[`grouped_matmul_alltoallv_small_m.hpp` 模板](../../docs/zh/api/dgemm/kernel/grouped_matmul_alltoallv_small_m.md) · [算子总览](../../docs/zh/operators.md)
