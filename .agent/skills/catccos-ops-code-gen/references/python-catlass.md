# Phase 3 / 4　Python CATLASS（tla_dist） 路线手册

本手册适用于 **CATCCOS 仓内各类通算融合算子**的 Python CATLASS（tla_dist） 开发。从 Phase 1 的逐 rank 公式和 Phase 2 的用例/golden 开始，最终交付一个**可导出 IR、可编译启动、可逐 rank 对拍**的算子（需要测性能时再衔接 Phase 6 / 6.5）。

**标准 8 步生成顺序**：
`1. 确定语义和能力` → `2. 设计参数和空间` → `3. 写 Cube 计算` → `4. 分配任务和工作区` → `5. 写通信和同步` → `6. 接入主机端` → `7. 分层验证` → `8. 测量和优化`

下文路径默认相对 `python/tla_dist_dsl/`，先阅读 [Python CATLASS README](../../../../python/tla_dist_dsl/README.md)，再按目标算子的通信顺序选取仓内参考示例（下表仅为示例，不限于这些算子）：

| 通用职责 | 仓内参考位置 | 新算子落点 |
|---|---|---|
| 公共参数与布局 | [examples/common/params.py](../../../../python/tla_dist_dsl/examples/common/params.py) | 共享参数复用 `TilingParams`、`SwizzleParams`，专有参数与校验放在新算子 |
| 计算 + 归约骨架（`GET+ADD`） | [matmul_reduce_scatter.py](../../../../python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py) | `examples/fusion_ops/<op>.py`（`@tla.jit` 辅助函数 + `@tla.kernel` 入口） |
| 按 peer 推送骨架（`PUT+notify`） | [quant_matmul_alltoall.py](../../../../python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py) | 同上，按需复用 `examples/common/comm/` 下的公共原语 |
| IR 导出与真机执行双入口 | 同族参考示例中的 `dump_tlair` / `run` / `main` | 同文件暴露两条入口，共用同一套形状与配置推导 |
| IR、lowering 与端到端测试 | `tests/test_example_ir.py`、`tests/lit/kernel/`、`tests/end_to_end/` | 补目标算子的 IR、参数、lowering 与逐 rank 数值用例 |

---

## 1. 确定语义和能力

先按 [仓内封装选择表](shmem.md#先选仓内封装) 匹配已有通信函数（分层发送优先从公共 Block 的 `put_peer_window` / `put_mte_block` 查起，归约拉取可参考示例的 `block_comm`）。设备原语在 helper 里用 `tla_dist` 表达。

### 1.1 先写清数据归属公式

明确 `R = world_size`、源 rank `s`、目标 rank `r`，列出每个 tensor 的逻辑 shape、物理 stride、dtype、所在存储（GM / UB / L1 / L0）以及**谁写、谁读、何时可覆盖**。每张卡必须使用独立输入，不能拿单卡结果乘 `R` 当 golden。

- **计算先 → 通信归约**（如 MMRS 示例）：
  - 每个 `s` 算全部目标分片：本地分片直接写 `output_shard`，远端分片写对称 workspace（按目标编号摆放）；
  - 每个 `r` 等全部生产者就绪后，跳过自己，从每个 `s != r` 拉取并累加到本地输出（恰好 `R` 份贡献）。
- **后处理位置约束**：例如带 `bias` 时，**必须在所有远端 ADD 完成后**再统一加一次（给每个有效元素唯一写者）；若错误放进 `block_mmad`，结果会多出 `(R-1) * bias`。
- **通信先 → 计算**（如 AllGather + Matmul）：重新推导“AIV 收集输入 → AIC 消费输入”的槽位与信号方向。
- **按 peer 推送、互不重叠**（如 QuantMatmul-AllToAll 示例）：
  - 每个目的 `r` 的收件区按来源互不重叠拼接，通常只有单写者，无需 ADD；
  - 将**输入计算精度**与**通信传输类型**分开核对（如量化输入留在本地计算，已算完的结果参与通信）；
  - 远端窗口按 `[stage, peer, row, shard_col]` 连续组织，窗口超单次上限时分段；
  - 按后端顺序协议通知与等待（参考 `examples/common/comm/tile/remote_copy.py` 与 `hierarchical_ready.py`）。

### 1.2 先核对当前版本的可执行能力

动手前检查 `catccos/tla_dist/_comm.py`（及同目录 `rma.py`、`direct.py`）、`csrc/mlir/lib/Passes/TlaDistLowerCommPass.cpp` 与 `tests/frontend/ops/test_comm.py`。计算 API 以当前固定的 `catlass.tla` 为准，通信/生命周期/编译适配由 `catccos.tla_dist` 提供。

| 能力维度 | 通用核对要点 |
|---|---|
| **AIV 标量路径** | 在 `with tla.vector():` 内显式调用 `get_nbi(dst, src, pe, params)` / `put_nbi(dst, src, pe, params)`；核对两端 dtype、布局（通常要求 `RowMajor`、列 stride 为 1）及动态行距支持 |
| **MTE** | GM↔GM 的 `MTERemoteCopyParams` 需传暂存 UB 与事件号；GM↔UB 使用默认参数并自行管理后续读写依赖 |
| **Atomic ADD** | 本地 GM 目的累加需核对支持类型；远端 PUT ADD 须验证目标链路 DMA_ADD、dtype、对齐与初值 |
| **UDMA / RDMA** | GM↔GM 使用 `UDMARemoteCopyParams` / `RDMARemoteCopyParams`；RDMA 需先查 SHMEM 构建开关、控制 UB 与网卡后端；消费前按目标 PE 与实际 QP 调 `tla_dist.quiet(pe, params)` |
| **跨卡同步** | 单机 MTE 可配合 `sync_all("mte")` 与本地 pipe barrier；RDMA 多队列须确认每条队列已排空（默认 auto barrier 可能仅覆盖 QP 0）；UDMA 用逐 PE/QP 完成接口 |
| **SIMT** | 按 README 确认线程/warp/block 参与者与对应签名（如 `quiet_warp` / `quiet_block`），不要套用标量签名 |

---

## 2. 设计参数和空间

### 2.1 区分运行时值与编译期配置

- **运行时值**：`tla.Tensor`、`rank: tla.Int32`、`world_size: tla.Int32`。从 `origin_shape` 读动态维度，用 `tla.range` 写设备循环。**注意：`tla.tile_view(x, shape, coord)` 的 `coord` 按块计，不要再乘一次块长。**
- **编译期配置**：用冻结的 `dataclass` 与 `tla.Constexpr` 字段描述 tile（记 `BM/BN/BK = l1_tm/l1_tn/l1_tk`、`SK = l0_tk`）、分组、方向、确定性等。改配置后必须同步更新校验、fake tensor、真实分配、编译与 launch 实参。

### 2.2 分配和编译前做主机端校验

在启动上下文与校验函数（如 `_validate_swizzle`、`_validate_tiling`）中提前拦截非法配置：
- `M / N / K / R` 及各 tile 为正，`0 <= rank < R`，满足算子整除要求（如等分要求 `M % R == 0`）；
- 计算 tile 各维满足硬件对齐（如 16 的倍数），`BK % SK == 0`；优先取 `BK > SK` 让一次 L1 装载供给多次 MMAD；
- MMAD 块按两维能整分为 `comm_block`，再整分为 `comm_tile`；`comm_tile_n` 需满足 UB 行 32 B 对齐（如 FP32 为 8 的倍数）；
- 核对通信核数、分组因子与 `rank_size` 的整除关系（如 `C * I % R == 0`、`comm_data_split * comm_npu_split <= C`）。

### 2.3 先算片上容量表，再 `tla.allocate`

> **`tla.allocate` 的第一个参数是元素数，但容量核对须按字节汇总所有同时存活的槽。**

| 片上空间 | 估算公式（以输入每元素 `b` 字节为例） | 典型对齐参考 |
|---|---|---|
| L1（A/B 双槽） | `2 * (BM + BN) * BK * b` | 512 |
| L0A / L0B（双槽） | `2 * BM * SK * b` / `2 * SK * BN * b` | 512 |
| L0C（单槽，FP32 累加） | `BM * BN * 4` | 512 |
| AIV 通信 UB（双槽） | `2 * comm_tile_m * align_up(comm_tile_n, 32/elem_bytes) * elem_bytes` | 256 |

逐空间对照目标 SoC 可用容量，并另计布局转换、后处理和同时存活的临时张量；超限时优先调小对应维度或缩短临时量寿命。对称 GM 空间按第 4 节单独核算。

---

## 3. 写 Cube 计算（`block_mmad`）

1. **先跑独立 GEMM**：用真实 shape、dtype、布局和累加精度，先写只做 `A @ B → C`（写普通 GM、不加远端通信和后处理）的开发版 kernel，与同条件的 `torch.mm` 对拍小整块、长 K 和尾块。确认配置后再逐层接入分片写回、远端通信和后处理，每加一层就对拍中间值。
2. **双槽流水顺序**：将缓冲指针和事件封装进 `_MmadBuffers`、`_MmadFlags`，在 `@tla.kernel` 中分配一次，`with tla.cube():` 内初始化可用事件和槽号后调用 `@tla.jit` 计算函数：

| 步骤 | 要点与循环边界 | 事件归还时机 |
|---|---|---|
| 准备 `L0C` | 用 `tla.make_tensor_like(..., tla.arch.L0Clayout)` 构造累加器 | 进入外层 K 循环前等 `l0c_available`，防上块尚未写回 |
| `GM → L1` | 外层循环 `ceil(K / BK)` 次，按 `l1_buf_idx` 选槽、等可写、`tla.copy` | MTE2 发 `l1a/b_loaded`；MTE1 在消费完最后一个 L0 子块后归还 |
| `L1 → L0A/B` | 内层循环 `ceil(l1_a.origin_shape[1] / SK)` 次；A 用 `zN`、B 用 `nZ` | MTE1 发 `l0_ab_loaded`；CUBE 消费完才归还这对 L0 槽 |
| `CUBE → FIX` | 完整 K 累加结束经 `l0c_ready` 交 FIX 写回 GM | FIX 发 `l0c_available` 供下一块复用 |

3. **`init_c` 规则**：只在一个输出块的**首次**乘加时为 `True`，否则会丢失前序 K 分段累加结果：

```python
tla.set_flag(flags.l0_ab_loaded)
tla.wait_flag(flags.l0_ab_loaded)
tla.mmad(l0_c, l0_a, l0_b, init_c=(l1_k_idx == 0 and l0_k_idx == 0))
```

> 每次内/外循环翻转 `l0_buf_idx` / `l1_buf_idx` 并返回供下一块与下一轮沿用。务必测 `K = 64, 65, 256, 257` 等奇数次内循环，验证跨块切槽无误。

---

## 4. 分配任务和对称工作区

以“每目标分片切块 + 双槽对称区”为例（其中 `ceil_div(x, y) = (x + y - 1) // y`，`D` 为每目标总块数，`P` 为每轮每目标预留槽数）：

```text
rows = ceil_div(H, BM)            cols = ceil_div(N, BN)
D = rows * cols                   P = C * I // R
rounds = ceil_div(D, P)           stage = j % WORKSPACE_STAGES
q = min(P, D - j * P)             # 第 j 轮每个目标的有效块数
workspace_shape = (WORKSPACE_STAGES * C * I * BM, BN)  # 每源 rank 对称区
```

- **先切分片、再切输出块**：先用 `tla.tile_view` 从全局张量切出目标分片，再切分片内的 `(BM, BN)` 块，防止分片高度非 `BM` 倍数时跨分片读取。
- **区分 `q` 与 `P`（高频易错点）**：**拆分有效任务用 `q`，计算对称槽距必须用固定预留值 `P`**。否则尾轮会读到错误槽位。
- **区分本地与远端**：`dst_rank == rank` 直接写本地输出视图；其余写 `workspace_block`（通过 `tla.make_layout` 保留物理 stride 和有效 `origin_shape`）。

```python
# 计算任务循环内的视图衔接示意（具体坐标推导按当前算子公式调整）
a_shard = tla.tile_view(a_gm, a_shard_shape, tla.make_coord(dst_rank, 0))
a_block = tla.tile_view(a_shard, a_block_shape, tla.make_coord(output_block_row, 0))
b_block = tla.tile_view(b_gm, b_block_shape, tla.make_coord(0, output_block_col))
output_block = tla.tile_view(
    output_shard, matmul_block_shape, tla.make_coord(output_block_row, output_block_col)
)
workspace_layout = tla.make_layout(
    matmul_block_shape, tla.make_stride(_tiling.l1_tn, 1),
    origin_shape=tla.make_shape(a_block.origin_shape[0], b_block.origin_shape[1]),
    layoutTag=tla.arch.RowMajor,
)
workspace_block = tla.make_tensor(
    symmetric_workspace.ptr, workspace_layout,
    coord=tla.make_coord(workspace_block_idx * _tiling.l1_tm, 0),
)
target_block = output_block if dst_rank == rank else workspace_block
l1_buf_idx, l0_buf_idx = block_mmad(
    a_block, b_block, target_block, buffers, flags, l1_buf_idx, l0_buf_idx, _tiling
)
```

---

## 5. 写 Vector 通信和同步

### 5.1 搬运核 vs 同步核

在 `with tla.vector():` 中，用 `tla.arch.block_idx()` 获取逻辑核号、`tla.arch.sub_block_idx()` 区分子块。
- **空任务核不能提前 `return`**：只让负责搬运的 AIV 进入任务循环，其余 AIV 跳过任务循环后仍必须到达跨核/跨卡同步点。
- **先查有效边界再建视图**：尾块中若某个通信子块起点已超出有效范围，直接跳过；进入 `block_comm` 后按有效 `origin_shape` 向上取整遍历 `comm_tile_m/n`，并跨块、跨轮传递 `remote_buf_idx`。

### 5.2 UB 双槽与事件对管理

```python
# 单槽 GET+ADD 调用示意（外层须配套初始化、另一槽翻转与退出前 wait）
tla.wait_flag(flags.remote_available_0)
remote_ub = tla.make_tensor_like(buffers.remote_ub_ptr_0, workspace_tile, tla.arch.RowMajor)
tla_dist.get_nbi(
    output_tile, workspace_tile, pe,
    tla_dist.params.MTERemoteCopyParams(
        atomic_mode=tla.params.AtomicMode.ADD,
        ub_workspace=remote_ub, event_id=flags.remote_submit_0,
    ),
)
tla.set_flag(flags.remote_available_0)
```

- 每槽分配独立 FP32 UB（行按 32 B 补齐），并配对使用 `remote_submit`（MTE2→MTE3 的 `event_id`，合法范围 `[0, 8)`）和 `remote_available`（MTE3→MTE2）。
- 切换为 `PUT` 时远端变为目的端，需重新核对对称存储、唯一写者/归约方式、初值、完成点与读取顺序，不能只替换函数名。

### 5.3 一轮典型的双向同步顺序（以双槽 `cross_flag` 为例）

每个 stage 创建一对 `tla.cross_flag(..., mode=2)`（双槽共 4 个事件），每个 `wait` 都必须有唯一匹配的发布路径：

| 顺序 | 发布与等待 | 保护对象 |
|---|---|---|
| 1 | `j >= WORKSPACE_STAGES` 时，AIC 在 FIX 上等该槽 `aiv_to_aic_stage_*` | 前 `WORKSPACE_STAGES` 轮的远端读者已退出 |
| 2 | AIC 写完后在 FIX 上 `cross_core_set_flag`，配对 AIV 在 MTE2 上 `cross_core_wait_flag` | 同卡计算结果已发布 |
| 3 | 全部 AIV 执行 `pipe_barrier(ALL)` + `tla_dist.sync_all("mte")` | 所有 rank 的源槽与本地初值就绪 |
| 4 | 搬运 AIV 执行 `block_comm`，完成后全部 AIV 再做一次 `pipe_barrier` + `sync_all("mte")` | 所有 rank 本轮访问结束 |
| 5 | 仅当 `j + WORKSPACE_STAGES < rounds` 时，AIV 在 MTE3 上发 `aiv_to_aic_stage_*` | 下次覆写前有对应发布，尾轮不多发 |

> 排障提示：仅在**第 `WORKSPACE_STAGES + 1` 轮**开始出错，优先查同槽握手与尾轮槽距；全员卡死在跨卡同步，优先核对每卡轮数与提前退出分支。

---

## 6. 接入主机端

### 6.1 保持 IR 导出和真机运行共用同一接口

1. 先 `from catccos import tla_dist`，再 `from catlass import tla`；用 `@tla.kernel` 暴露设备核，`@tla.jit` 拆出计算、通信和索引 helper。
2. `dump_tlair` 使用 `tla.make_fake_tensor`（带上 stride、`origin_shape`、坐标、布局标签与 `mark_layout_dynamic()`）调用 `kernel.dump_mlir(type_args=...)`。
3. 真机 `run` 按布局处理内存连续性（列主序先 `permute(1, 0).contiguous()` 再标 `ColumnMajor`），经 `tla.from_dlpack` 包装，确保实参的逻辑 shape、物理 stride、dtype、顺序与 `fake_tensor` 一致。

### 组织一次分布式执行

新算子 Host 入口优先复用 [examples/common/shmem_utils.py](../../../../python/tla_dist_dsl/examples/common/shmem_utils.py) 完成分组、初始化与路由检查（外层已管理运行时时勿重复初始化）：

```python
from contextlib import ExitStack
from common.shmem_utils import (
    check_shmem, init_shmem, resolve_group_size, shmem_ip_port, validate_udma_routes,
)

group_size = resolve_group_size(args.group_size, rank_size, ranks_per_node)
ip_port = shmem_ip_port(ranks_per_node < rank_size, args.shmem_port)
with ExitStack() as cleanup:
    init_shmem(shmem, dist, rank, rank_size, heap, group_size, ip_port)
    cleanup.callback(lambda: check_shmem(shmem.aclshmem_finalize(), "SHMEM finalize"))
    validate_udma_routes(shmem, dist, rank, rank_size, group_size)
    # 在此按相同顺序分配对称张量并登记释放（先 free 张量，再 finalize），编译并启动 kernel。
```

标准执行生命周期：
1. **绑卡与核数校验**：从 `torchrun` 读取 `RANK/WORLD_SIZE/LOCAL_RANK` 绑卡，确认各 rank 使用相同的 `aic_count`。
2. **对称分配**：各 rank 按相同顺序和大小调用 `shmem.aclshmem_create_tensor`，保证 heap 容量足够。
3. **编译与调用**：配置 `CATLASS_DSL_CACHE_DIR` / `CATLASS_DSL_FORCE_RECOMPILE` 后调 `bc_compile.init()`；共享缓存时 rank 0 先编译、barrier 后其他 rank 复用：

```python
kernel_args = (ta, tb, tworkspace, tout, rank_arg, world_arg, tiling, swizzle)
artifact = tla_dist.compile(op_kernel, *kernel_args)
shmem.aclshmem_barrier_all()
artifact(*kernel_args, block_num=aic_count)
torch.npu.synchronize()
```

4. **有序收尾**：导出结果并对拍；在设备上下文有效时，按 **先 `aclshmem_free_tensor` → 再 `aclshmem_finalize` → 最后销毁进程组** 的顺序清理。

> **小改动验证技巧**：只需调 `comm_interval` / `swizzle` 等静态参数时，可用 `dataclasses.replace(op["TILING"], ...)` 在独立脚本中同时跑 `dump_tlair` 和 `run`，不改动公共默认值；并确保校验、IR、compile 和 launch 共用同一份配置对象。

---

## 7. 分层验证

首次构建先按 Python CATLASS README 完成依赖初始化、`bash build.sh` 和 `python -m pip install -e '.[test]'`（注意设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`），再按由浅入深三层验证：

| 验证层次 | 参考命令（相对 `python/tla_dist_dsl/`） | 通过依据 |
|---|---|---|
| **0. 导入** | `python -c "from catccos import tla_dist; from catlass._mlir import ir"` | native bridge、固定子模块与当前 Python 匹配 |
| **1. 前端 & IR** | `python <op>.py --dump-tlair --world-size 2 ...`<br>`python -m pytest tests/test_example_ir.py tests/frontend/ops/test_comm.py -q -ra` | IR 含预期通信 op、atomic、sync 和双向 cross flag；空间汇总与容量表一致 |
| **2. 设备 lowering** | `cmake --build csrc/mlir/build --target check-tla-dist-lit` | `tla_dist.*` 全部降级为底层 SHMEM 调用，atomic 复位，无残留 op（作用域/列步长/后端诊断见 `tests/lit/comm/`） |
| **3. 真机多卡** | `ASCEND_RT_VISIBLE_DEVICES=0,1 timeout -k 30s 180s torchrun --standalone --nproc-per-node=2 <op>.py --force-recompile` | 先独测通信原语（如 `tests/end_to_end/test_remote_copy_mte.py`），再跑融合算子整块、尾块、跨槽三轮并逐 rank 对拍 |

**重点覆盖的验证用例**：
- 仅单源 rank 非零并交换源（查漏算本地、重复算 self、peer/偏移错）；
- 多组 K 边界（整除、`tile±1`、奇数次内循环，查 `init_c` 与切槽错误）；
- 分片尾行、列尾块、轮数 > 槽数、同进程重复 launch（查槽覆写与残留）；
- 全部支持的 row/col 布局与 dtype 组合；
- 非法整除、dtype 不一致、分组超核数、非法 stride 等负例在预期层次拒绝。

排查细节见 [Python CATLASS 构建与诊断](../../catccos-ops-compile-debug/references/python-catlass-build.md) 和 [逐 rank 正确性验证](../../catccos-ops-correctness-eval/references/validation.md)。

---

## 8. 测量与优化衔接

1. **开发期快速预筛**：在修改 tile 前先算有效面积占比 `H*N / (rows*BM*cols*BN)` 和每轮波次数 `ceil_div(q*R, C)`，结合假设数据读量与 `max(t_mac, t_mte1, t_mte2, t_fix)` 过滤掉超容量或明显低效的候选；纯 GEMM 骨架可参考 `≤ 1.08 × torch.mm` 作同口径筛查线。
2. **正式采集与迭代**：先确保逐 rank 精度通过，再把首次 JIT、SHMEM 初始化与 CPU golden 排除在稳态计时外。按 [Phase 6 测量手册](../../catccos-ops-performance-eval/references/measurement.md#dsl-采样示例) 采集 CSV 并做跨卡统计，按 [Phase 6.5 优化手册](../../catccos-ops-performance-optim/references/optimization.md) 基于实际瓶颈逐轮验证并保留/撤回。
3. **交付内容**：附上代码版本、算子入口、实际生效的配置、复现命令、三层测试结果、未验证环节，以及优化最终配置的完整对比与原始数据位置。
