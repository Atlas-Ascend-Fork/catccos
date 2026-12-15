# DeepEP MegaMoE DSL

本示例参考 `ops-deepep` 的单机 MegaMoE 实现，支持 1–8 卡的 A8W4 路由专家和每卡 0–8 个 A8W8 共享专家。
一次 MIX kernel launch 完成从输入打包到 Unpermute 的全部计算和通信。Combine 直接回传 BF16 结果（`COMBINE_NO_QUANT`）。
输入为预量化的 FP8 E4M3，路由专家权重为 FP4 E2M1，共享专家权重为 FP8 E4M3FN，每 32 个元素共用一个 E8M0 scale。

Host 侧布局、权重打包、工作区、编译和启动在 [`host/`](host/)。
CPU 参考与校验在 [`validation/`](validation/)。

下文用 `B` 表示每卡实际 token 数，`H` 表示 `hidden`，`I` 表示 `intermediate`，`K` 表示 `topk`。
`W` 为 EP 卡数，`E` 和 `S` 分别为每卡路由专家数和共享专家数，`A` 为每卡 AIC group 数。

## 路由专家

各 AIV 用双缓冲打包分配给它的 token 数据和 scale。发布带 epoch 的路由计数并完成输入准备后，各 rank 握手，再进入 Count/Prefix。
Dispatch 采用哪种模式、路由 GMM2 是否滞后一个 wave，均由 `B` 决定。

| 实际每卡 token 数 B | Dispatch | GMM2 |
| --- | --- | --- |
| `1 <= B <= 256`（Decode） | 从前缀和定位起点，按来源 rank 顺序搬运 | 同 wave |
| `257 <= B < 512`（Prefill） | 按 PE 配额搬运 | 同 wave |
| `B >= 512`（Prefill） | 按 PE 配额搬运 | 滞后一个 wave，末尾补跑 |

路由 GMM1 对所有 `B` 使用 `[gate128, up128]` 配对任务。GMM1 和 GMM2 分别轮转分核，共用 AIV0 和 AIC 的缓冲槽。
AIV0 将 FP4 权重按原值的 `1/64` 展开为 FP8。两个 UB 输出槽各容纳 64 KiB 数据，按 256 B 向量交错存放。
AIV0 将展开的权重紧凑写入 L1，轮换使用四个 64 KiB 权重槽。AIC 写回计算结果时将其乘以 64，补偿权重展开时的缩放。

每个 wave 以 M256 块为单位分配路由任务，每个专家的尾块不足 256 行也计一块。
设 `T = ceil_div(2 * A, I / 128)`，[默认预算](policy.py)取决于以下条件。

| 条件 | 每个 wave 的 M256 块数上限 |
| --- | --- |
| Decode，`S = 0` 或 `B < A` | `2 * T` |
| Decode，`S > 0` 且 `B >= A` | `max(2 * T, min(E, 2 * A))` |
| Prefill | `max(T, ceil_div(A, ceil_div(H, 256)))` |

显式设置 `m_groups_per_wave` 可覆盖默认预算。AIV1 分区使用 UB，交替推进 Dispatch、SwiGLU/MX 量化和 Combine。
它等待 GMM1 的 FIX 写回后读取 gate/up，等待 GMM2 的 FIX 写回后发布回传就绪计数。
Combine 完成后，各 rank 再次握手，随后按原 top-k 顺序加权归并。

## 共享专家

用 `num_shared_experts=S` 指定每卡的共享专家数，默认值为 0。
每个共享专家在本卡计算全部 `B` 个输入 token，GMM1 之后使用相同的 SwiGLU 限幅和 MXFP8 量化。
Decode 和 Prefill 均在 AIV 准备路由输入期间启动共享 GMM1。AIC 直接从 GM 预取各共享专家的原生 FP8 权重到 L1。
所有 AIC 完成共享 GMM1 后，AIV1 在路由调度循环中穿插执行共享 SwiGLU 和量化。
各 AIC 完成本核的路由任务、收到 AIV0 释放 L1 权重槽的信号并等到全部共享激活就绪后，执行分配给本核的共享 GMM2 任务。
共享 GMM2 的写回可与最终跨卡握手重叠，Unpermute 会等待所有 AIC 完成共享 GMM2。
共享 GMM1/GMM2 的 N 维分块宽度在 Decode 时分别为 192 和 224，在 Prefill 时均为 256，尾块按实际列数处理。
`experts_per_rank`、top-k ID 和 `max_output` 仅作用于路由专家。在 Unpermute 中，先按 slot 顺序用
FP32 累加路由加权结果，再按专家顺序加上每个本地共享专家的 BF16 输出，最后舍入到 BF16。

## 样例参数说明

下表中 `x↑n` 表示将 `x` 向上对齐到 `n` 的倍数。
kernel 入口为 `mega_moe(*routed, rank, _layout, shared_tensors)`，禁用共享专家时传入 `None`。
`routed` 是按 `TENSOR_NAMES` 排列的 30 个 tensor，顺序固定。

### 调用方提供

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `data_bytes` | Input | `(B, H)` | `uint8` | 预量化的 FP8 E4M3 字节，layout 为 `RowMajor` |
| `scale_bytes` | Input | `(B, H/32)` | `uint8` | 每 32 个元素一个 E8M0 scale |
| `topk_ids` | Input | `(B·K,)` | `int32` | 全局专家 ID，按 token、slot 展平。`MegaMoELauncher.set_inputs` 也接受 `(B, K)` 并自动展平 |
| `topk_weights` | Input | `(B, K)` | `float32` | 调用方按 token 归一化的路由权重，Unpermute 直接使用 |
| `weights` | Input（权重） | `(E+1, I·H+256)` | `int8` | GMM1 的 FP4 NZ 权重，`prepare_gmm1_weights` 的结果；末行和 padding 为哨兵 |
| `weight_scales` | Input（权重） | `(E+1, 2I·(H/32)+256)` | `uint8` | GMM1 的 E8M0 scale |
| `weight2` | Input（权重） | `(E+1, I·H/2+256)` | `int8` | GMM2 的 FP4 NZ 权重，`prepare_gmm2_weights` 的结果 |
| `weight_scales2` | Input（权重） | `(E+1, H·(I/32)+256)` | `uint8` | GMM2 的 E8M0 scale |
| `rank` | Input | 标量 | `int32` | 当前 rank |
| `_layout` | Input | — | `FusedLayout` | host 与 kernel 共用的编译期布局，由 `mega_moe_layout` 生成 |
| `shared_tensors` | 权重和工作区（可选） | 见下文 | `SharedExpertTensors` | `S > 0` 时由本卡提供 |

路由专家的两层 FP4 权重按 N256、K512 窗口和 N128 子块打包。每个 N256 分块内，E8M0 scale 沿输入维度每 64 个元素分为一组，按组、输出列、组内两个 scale 的顺序排列。
GMM1 在打包前将 gate 和 up 的权重及 scale 按 128 列交错排列。

`shared_tensors` 包含以下 8 个本地 tensor。`MegaMoELauncher.tensors` 中对应的名称带 `shared_` 前缀。

| 字段 | shape | dtype | 用途 |
| --- | --- | --- | --- |
| `weight1` / `scale1` | `(S, 2I·H)` / `(S, 2I·H/32)` | `uint8` | 共享 GMM1 的 FP8 NZ 权重字节和 E8M0 scale |
| `weight2` / `scale2` | `(S, H·I)` / `(S, H·I/32)` | `uint8` | 共享 GMM2 的 FP8 NZ 权重字节和 E8M0 scale |
| `gate_up` | `(S·B, 2I)` | `bfloat16` | 共享 GMM1 输出，前半为 gate，后半为 up |
| `quant_data` / `quant_scales` | `(S·B, I)` / `(S·B, I/32)` | `uint8` | 共享 SwiGLU 量化后的 FP8 数据和 E8M0 scale |
| `result` | `(S·B, H)` | `bfloat16` | 按共享专家、token 排列的共享 GMM2 输出 |

### 输出与工作区

记 `R = max_output + 3`。下表列出 `MegaMoELauncher` 分配的路由工作区和输出。标 † 的 5 个 SHMEM 对称窗口在所有 rank 上须有相同的分配顺序、shape 和 dtype。
启动器按 [`workspace_specs`](host/workspace.py) 的顺序分配对称窗口，依次为 `rank_sync`、`packed`、`route_counts`、`routes`、`expanded`。

| 参数 | 属性 | shape | dtype | 说明 |
| --- | --- | --- | --- | --- |
| `output` | Output | `(B+3, H)` | `bfloat16` | 前 `B` 行是各 token 的最终输出，末 3 行保持哨兵 |
| `packed` † | 工作区 | `(capacity, record_bytes)` | `uint8` | 打包后的 token 记录；kernel 以 `int32` 的 `(capacity, record_bytes/4)` 视图读取 |
| `route_counts` † | 工作区 | Decode `(W+1, E↑8)`，Prefill `(E+1, W)` | `int32` | 高 8 位为 epoch，低 24 位为路由计数 |
| `expert_counts` | 工作区 | `(A, E↑8+8)` | `int32` | 按 `max_output` 裁剪后的各专家有效行数，每个 AIC 一份 |
| `routes` † | 工作区 | `(W·E+1, capacity↑8)` | `int32` | 路由索引 |
| `prefix` | 工作区 | `(A, (W·E)↑8+8)` | `int32` | 按本地专家、来源 rank 顺序计算的完整前缀和，每个 AIC 一份 |
| `count_ready` | 工作区 | `(A, 16)` | `int32` | 各核第 0 列标记计数就绪。`[0, 1:4]` 记录共享 GMM1、激活量化和 GMM2 的完成核数 |
| `data` / `scales` | 工作区 | `(R, H)` / `(R, H/32)` | `uint8` | Dispatch 取回的量化输入及其 scale |
| `metadata` | 工作区 | `(R, 8)` | `int32` | 前三列为来源 rank、token、slot，供 Combine 回传使用 |
| `dispatch_ready` / `activation_ready` / `quant_ready` / `gmm2_ready` | 工作区 | `(E+1, (⌈max_output/256⌉+1)·16)` | `int32` | 各阶段的就绪计数，末行为 guard |
| `gate_up` | 工作区 | `(R, 2I)` | `bfloat16` | 路由 GMM1 输出，gate 和 up 按 128 列交错排列 |
| `gmm1_ready` | 工作区 | `(A+1, 16)` | `int32` | 对应 kernel 形参 `gmm_issued_counts`，每核前两列分别记录 GMM1 tile 和 GMM2 slice 的提交数 |
| `activation` | 工作区 | `(R, I)` | `bfloat16` | 仅在 `debug_intermediates=True` 时写出的路由 SwiGLU 输出 |
| `quant_data` / `quant_scales` | 工作区 | `(R, I)` / `(R, I/32)` | `uint8` | MXFP8 量化后的激活及其 scale |
| `gmm2_output` | 工作区 | `(R, H)` | `bfloat16` | GMM2 输出 |
| `expanded` † | 工作区 | `(B·K+3, H)` | `bfloat16` | Combine 回传的专家输出，末 3 行保持哨兵 |
| `rank_sync` † | 工作区 | `(sync_words(2·A), 1)` | `int32` | 跨 rank 握手，由 `host.workspace.initialize_rank_sync` 原地初始化 |

`record_bytes = H↑256 + (H/32)↑32`。`packed` 中每行的 scale 从字节偏移 `H↑256` 开始，行内 padding 不参与校验。
`initialize_workspace` 将有效路由计数、就绪计数和 `expanded` 的前 `B·K` 行清零，按首次 epoch 初始化 `rank_sync`，并在保护区保留哨兵。
相邻两次跨 rank 握手在 `rank_sync` 内交替使用两组信号槽，避免下一轮覆盖对端尚未读取的计数。
功能回归会在 launch 前另写哨兵，检查 kernel 是否正确重置计数和可能被裁剪的槽位。

## 使用范围说明

- 单机示例使用 `1 <= W <= 8`。`1 <= B <= capacity < 2^24`，`capacity` 默认等于 `B`。
- `E >= 1`，`1 <= K <= W·E`。每个 token 的 `K` 个专家 ID 须互不重复且位于 `[0, W·E)`。
  `set_inputs` 每次复制前都会校验 `topk_ids` 的类型、形状和取值。直接调用 kernel 时，请在每次更新输入后调用 `host.launcher.validate_launch_inputs`。
- `H` 是 64 的正整数倍且不超过 8192，`I` 是 128 的正整数倍，`S` 在 `0..8`。
- `clamp_limit` 在 `(0, FLOAT32_MAX]`，默认不限幅。指定限幅 `L` 后，gate 的上限为 `L`，up 限制在 `[-L, L]`。
- `W·E·capacity`、`B·K·H`、`max_output·2I`、`R·H`、`S·B·max(H, 2I)` 和单个路由专家每层的 FP4 权重字节数都须小于 `2^31`。
  `max_output` 默认取 `W·capacity·min(K, E)`。按下文 V4 Pro 的 EP8 配置和默认 `max_output`，`R·H` 的限制要求 `capacity <= 6241`。
- 每个 AIC group 对应两个 AIV（`layout.aiv_jobs == 2 * workers`）。所有 rank 使用相同的 layout、AIC group 数、堆大小、首次 epoch 和启动顺序。
  同一布局连续 launch 时保留 `route_counts` 和 `rank_sync`，切换布局时重新初始化。
- `--heap-size` 默认每卡 256 MiB。`host.workspace.symmetric_bytes(layout, workers)` 返回 5 个对称窗口的总字节数。堆小于这一总量时，`MegaMoELauncher` 会报出所需字节数。
  例如 V4 Pro、EP8、每卡 32 个 AIC group、`capacity = B = 4096` 时，仅对称窗口就需要约 371 MiB，可设 `--heap-size $((1<<30))`。

## 代码组织

```plain
./mega_moe
├── mega_moe.py               # MIX kernel 入口 mega_moe、TENSOR_NAMES、命令行入口
├── prepare.py                # Pack、Route、计数器重置、Count/Prefix
├── dispatch.py               # 按来源 rank 取回 token 并写入本卡工作区
├── communication.py          # AIV1 调度 Dispatch、激活量化、GMM2 完成通知和 Combine
├── events.py                 # 融合 kernel 的流水线事件
├── compute.py / gmm.py       # GMM1/GMM2 与 L1/L0 流水
├── weight_prologue.py        # 权重展开
├── activation.py             # 路由专家和共享专家的 SwiGLU/MX 量化
├── combine.py                # 专家输出跨 rank 回传
├── unpermute.py              # 按 top-k 权重归并专家输出
├── shared_experts.py         # 本地共享专家的 FP8 投影、阶段同步和工作区形状
├── layouts.py                # FusedLayout 及各阶段布局（host 与 kernel 共用）
├── policy.py / constants.py  # host 缓冲配置和常量
├── schedule.py               # 分核与 wave 调度
├── protocol.py               # 同步协议
├── host/                     # host 侧，不包含 kernel 代码
│   ├── tensor_utils.py       #   TLA tensor 封装与 AIC group 数查询
│   ├── layout.py             #   mega_moe_layout：由模型形状生成 FusedLayout
│   ├── weights.py            #   权重打包（路由专家 NZ、共享专家 FP8）
│   ├── workspace.py          #   工作区的形状与初值、对称窗口、哨兵
│   ├── offline.py            #   离线编译参数与 TLA IR 导出
│   ├── launcher.py           #   共享编译入口、进程组、SHMEM 和 kernel 启动
│   └── benchmark.py          #   性能计时
├── validation/               # 命令行实现、CPU 参考与校验
└── README.md
```

| 文件 | 职责 |
| --- | --- |
| [**`mega_moe.py`**](mega_moe.py) | kernel 入口与命令行入口；直接调用 kernel 时从本文件导入 `mega_moe`、`TENSOR_NAMES`。 |
| [**`host/`**](host/) | 布局、权重打包、工作区、编译与启动、性能计时。直接调用 kernel 时使用 `mega_moe_layout` 和 `host/weights.py` 的打包函数。 |
| [**`validation/`**](validation/) | 输入构造、独立的 CPU 数值参考、结果校验和命令行实现。 |
| `layouts.py` / `policy.py` / `constants.py` | 布局、host 缓冲配置和常量。 |
| `schedule.py` / `protocol.py` | 分核、同步协议。 |

Host 侧 TLA tensor 辅助在 `host/tensor_utils.py`。

## 输入与权重打包

`data_bytes` 和 `scale_bytes` 必须以 `torch.uint8` 存储预量化输入。权重更新后调用一次 [`pack_weights`](host/weights.py)。
下表列出打包前的形状，其中 `(N, D)` 在 GMM1 中为 `(2I, H)`，在 GMM2 中为 `(H, I)`。原始 GMM1 权重和 scale 沿 `N` 维的前 `I` 项对应 gate，后 `I` 项对应 up。

| 专家 | 权重形状和 dtype | E8M0 scale 形状和 dtype |
| --- | --- | --- |
| 路由专家 | `(E, N, D/2)`，FP4 字节，`torch.uint8` 或 `torch.int8` | `(E, N, D/64, 2)`，`torch.uint8` |
| 共享专家 | `(S, N, D)`，`torch.float8_e4m3fn` | `(S, N, D/64, 2)`，`torch.uint8` 或 `torch.float8_e8m0fnu` |

路由权重和 scale 也可直接传入 `prepare_nz_weights` 返回的一对 tensor。启用共享专家时，各 rank 使用相同的共享权重和 scale。
功能回归启用 `debug_intermediates`，额外写出 BF16 `activation` 并更新 `activation_ready`。冒烟、性能测试和直接调用的默认布局关闭这两项写入。

## 使用示例

请先完成[依赖安装和构建](../../README.md#dependencies-and-build)，并从 `python/tla_dist_dsl` 执行。
命令行入口需要 PyTorch 和 NumPy。上板时还需 `torch_npu` 和与运行库匹配的 `shmem` Python 包。

### 命令行参数

```text
mega_moe.py [-h] [--tokens TOKENS] [--hidden HIDDEN] [--intermediate INTERMEDIATE]
            [--experts-per-rank EXPERTS_PER_RANK] [--num-shared-experts NUM_SHARED_EXPERTS]
            [--topk TOPK] [--clamp-limit CLAMP_LIMIT] [--pattern {balanced,random,skewed}]
            [--seed SEED] [--block-num BLOCK_NUM] [--device DEVICE] [--heap-size HEAP_SIZE]
            [--world-size WORLD_SIZE] [--capacity CAPACITY] [--ranks-per-node RANKS_PER_NODE]
            [--max-output MAX_OUTPUT] [--m-groups-per-wave M_GROUPS_PER_WAVE] [--input-dtype {fp8}]
            [--repeat REPEAT] [--epoch EPOCH] [--skip-golden] [--iters ITERS] [--warmup WARMUP]
            [--cache-dir CACHE_DIR] [--force-recompile] [--dump-tlair] [--compile-only]
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--tokens` / `--hidden` / `--intermediate` | `513` / `576` / `384` | 每卡 token 数 `B`、`H`、`I` |
| `--experts-per-rank` / `--topk` | `3` / `2` | 每卡路由专家数 `E`、Top-K |
| `--num-shared-experts` | `0` | 每卡共享专家数 `S` |
| `--clamp-limit` | 不限幅 | SwiGLU 限幅 |
| `--pattern` | `balanced` | 路由模式：`balanced` 按 rank 优先轮转，`random` 每个 token 不放回地随机选取，`skewed` 所有 token 选中同一组专家 |
| `--seed` | `20260922` | 输入与权重的随机种子；后续迭代依次加 1 |
| `--block-num` | `-1` | AIC group 数。`-1` 在上板时使用全部 cube core，离线导出或编译时使用 3 个 group |
| `--device` | `0` | 未设置 `LOCAL_RANK` 时使用的 NPU 设备号 |
| `--heap-size` | `268435456` | SHMEM 堆字节数，须不小于 5 个对称窗口的总和 |
| `--world-size` | `2` | 只用于离线导出或编译。上板时读取 `WORLD_SIZE`，未设置时为 1 |
| `--capacity` | `tokens` | 每卡输入容量 |
| `--ranks-per-node` | `0` | 控制 Prefill 的 PE 遍历顺序。默认从本 rank 开始轮转，设为小于 `W` 的正数时须整除 `W` |
| `--input-dtype` | `fp8` | 预量化输入格式 |
| `--max-output` | `W·capacity·min(K, E)` | 本卡路由专家的输出行容量，允许为 0。超出容量的路由结果被裁剪，对应槽以零参与归并 |
| `--m-groups-per-wave` | 由 `policy.default_m_groups_per_wave` 决定 | 每个 wave 的路由 M256 块预算，取值为 `[1, 2^22)` 内的整数 |
| `--repeat` | `2` | 功能回归或启动冒烟的迭代次数，每次重新生成输入和权重 |
| `--epoch` | `0x81` | 首次握手的 epoch，`0x80..0xff` |
| `--skip-golden` | off | 跳过 CPU 参考与精度校验，仅启动冒烟 |
| `--iters` | `0` | 采集的 launch 次数。大于 `0` 时进入性能测试并跳过精度校验 |
| `--warmup` | `5` | 性能测试在采集前的预热次数 |
| `--cache-dir` | `artifacts/deepep_mega_moe/fused-cache` | 上板时按 rank 分子目录，`--compile-only` 直接使用此目录 |
| `--force-recompile` | off | 忽略已有的 kernel 缓存 |
| `--dump-tlair` | off | 导出 TLA IR 后退出，不初始化 NPU |
| `--compile-only` | off | 离线编译 kernel 后打印二进制路径 |

离线选项优先于设备运行，同时指定两项时只导出 TLA IR。上板时，`--iters > 0` 进入性能测试，使用同一份输入和权重，忽略 `--repeat` 的迭代次数。
验证精度时保持 `--iters` 为默认值 `0`，并省略 `--skip-golden`。

### 执行示例

离线入口，不初始化 NPU：

```bash
python -m examples.mega_moe.mega_moe --help
python -m examples.mega_moe.mega_moe --dump-tlair
python -m examples.mega_moe.mega_moe --num-shared-experts 1 --dump-tlair
python -m examples.mega_moe.mega_moe --compile-only
```

单卡默认形状（`tokens=513`）的功能回归可直接运行，rank 和设备号默认为 0。

```bash
python -m examples.mega_moe.mega_moe
```

8 卡、V4 Pro 形状：

```bash
# 每卡 256 个 token 的功能回归，随机路由
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random

# 加入每卡一个共享专家
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random --num-shared-experts 1

# 仅启动冒烟，跳过 CPU 参考和精度校验
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --num-shared-experts 1 --skip-golden

# 性能测试示例，关闭共享专家，使用默认限幅，预热 5 次后采集 30 次 launch
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 \
  --tokens 64 --seed 2026 --pattern balanced --iters 30 --warmup 5
```

下面的片段展示如何在每个 rank 上复用启动器。调用方提供本卡的路由权重及 scale `w1, s1, w2, s2`、两组共享专家 `(weight, scale)` 和输入序列 `steps`。
各 rank 执行相同次数的迭代。

```python
from examples.mega_moe.host.layout import mega_moe_layout
from examples.mega_moe.host.launcher import MegaMoEInputs, MegaMoELauncher
from examples.mega_moe.host.weights import pack_weights

# workers 是 AIC group 数，各 rank 相同。
layout = mega_moe_layout(
    world=8, tokens=256, hidden=7168, intermediate=3072, experts_per_rank=48, topk=6,
    workers=32, num_shared_experts=1, clamp_limit=10.0,
)
# shared_l1、shared_l2 分别是 GMM1 和 GMM2 的 (weight, scale)，形状见“输入与权重打包”。
weights = pack_weights(layout, w1, s1, w2, s2, shared_l1, shared_l2)
with MegaMoELauncher(layout, block_num=layout.aiv_jobs // 2, cache_dir="artifacts/deepep_mega_moe/fused-cache") as launcher:
    launcher.set_weights(weights)
    for data_bytes, scale_bytes, topk_ids, topk_weights in steps:
        launcher.set_inputs(MegaMoEInputs(data_bytes, scale_bytes, topk_ids, topk_weights))
        launcher.launch()
        output = launcher.tensors["output"][: layout.tokens].clone()  # 保留本轮 [B, H] BF16 输出
```

`MegaMoELauncher` 管理本 rank 的 SHMEM、工作区和编译产物。使用 torchrun 时，`RANK` 指定 rank，`LOCAL_RANK` 指定设备号，`WORLD_SIZE` 须与 `layout.world` 一致。
首次启动前，launcher 会等待所有 rank 完成工作区初始化。所有 rank 使用相同的 `initial_epoch`（默认 `0x81`）。
`operand_specs(layout)` 给出输入和打包后权重的形状与 dtype。在同一设备 stream 上更新输入、启动和读取输出，下一次启动会复用输出缓冲区。
只启动一次时可用 `run_from_tensors(layout, inputs, weights, block_num=layout.aiv_jobs // 2)`，它返回本卡输出的副本。
不需要共享专家时省略 `shared_l1`、`shared_l2`，`mega_moe_layout` 的 `num_shared_experts` 保持 `0`，launcher 传入 `shared_tensors=None`。

### 预期输出

单卡默认形状（`tokens=513`）的功能回归，退出码为 `0`，输出类似：

```text
rank=0 passed=True launches=1 input=fp8 tokens=513 shared_experts=0 gmm2_lag=True aic_groups=32 repeat=2 mixed_bad_ratio=0.000000
```

`launches=1` 表示每次迭代启动一次融合 kernel。每轮统计本 rank 最终输出中混合误差超过 0.01 的元素占比，`mixed_bad_ratio` 报告各轮中的最大占比。
`--skip-golden` 时跳过 CPU 参考和精度校验，改为打印 `golden=skipped`。例如 8 卡 `--tokens 256 --num-shared-experts 1 --skip-golden` 的 rank 0 输出如下。

```text
rank=0 passed=True launches=1 input=fp8 tokens=256 shared_experts=1 gmm2_lag=False aic_groups=32 repeat=2 golden=skipped
```

性能测试（上面的 `--tokens 64 --seed 2026 --pattern balanced --iters 30`）在 8 张 Ascend 950DT 上输出类似：

```text
rank=0 passed=True mode=perf tokens=64 shared_experts=0 pattern=balanced aic_groups=32 warmup=5 iters=30 rounds=15/30 rank_max_mean_us=596.0 mean_us=595.3 min_us=593.5 max_us=598.2 output_finite=True
```

性能测试先启动一次 kernel，检查本 rank 的输出是否全为有限值（`output_finite`），再执行 `--warmup` 次预热和 `--iters` 次采集。
在 profiler 内，每个 rank 先对一个 `8192 × 8192` 的 FP32 张量原地执行 128 次 `exp` 来对齐设备队列，再连续启动融合 kernel。
该张量占 256 MiB，`exp` 耗时不计入融合 kernel 耗时。

统计时保留最后 `ceil(iters / 2)` 轮，`rounds=15/30` 表示采集 30 轮、保留 15 轮。`rank_max_mean_us` 为各轮最慢 rank 耗时的均值，`mean_us` 为各轮最快 rank 耗时的均值。
`min_us` 和 `max_us` 是保留轮次中所有 rank 耗时的最小值和最大值。每个 rank 打印一行。性能模式的 `passed=True` 只表示脚本执行成功，精度需通过功能回归验证。

## DeepSeek V4 Pro 配置的八卡算子精度验证

在单机 8 张 Ascend 950 上，用合成输入和权重验证 A8W4 路由专家算子的精度。
模型配置使用隐藏维度 7168、专家中间维度 3072、384 个路由专家、Top-K 为 6、
SwiGLU 限幅为 10。按 8 卡均分，每卡 48 个路由专家。整模精度需另行加载官方
checkpoint。精度命令中可通过 `--num-shared-experts 1` 加入每卡一个共享专家。 [DeepSeek V4 Pro 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)

[`reference.make_inputs()`](validation/reference.py) 按 rank 生成 FP8 输入、FP4 路由专家权重、E8M0 scale、路由索引和权重。
默认 seed 为 `20260922`，每轮加 1。默认采用 `balanced` 路由，`random` 模式允许负的路由权重。三种模式都按每个 token 的权重绝对值之和归一化。
启用共享专家时，所有 rank 使用相同的 FP8 共享权重和 scale。Host 侧将原始权重和 scale 打包为设备布局，CPU 参考单独计算各阶段结果。

按上面的 V4 Pro 配置估算，**仅路由权重和 scale 就需要约 102.5 GiB 主机内存**。
8 个进程各自保存全部 rank 的权重和 scale，含 NZ 填充及哨兵约 12.8 GiB。还须为打包副本、工作区、进程间汇总和 CPU 参考计算预留内存。
CPU 参考逐个解码有任务的专家。减小 `--tokens` 可以缩小工作区，路由权重占用保持不变。
仅验证启动时可用 `--skip-golden`，每个进程只生成本卡输入和权重，跳过精度校验。

完成依赖安装和构建后，从 `python/tla_dist_dsl` 运行。以下命令使用每卡 256 个 token
和随机路由。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random
```

功能回归时，每个 rank 在每轮生成所有 rank 的输入和权重，用 CPU 参考与本卡全部有效 token 的最终输出比较。
启用共享专家时还会单独检查本卡的共享专家输出。两项检查均要求所有值有限，混合误差大于 0.01 的元素占比最多为 5%，单元素混合误差上限为 0.1。
量化字节、跨卡 Combine 写回、Unpermute 和哨兵还有独立的[阶段检查](validation/README.md#校验内容)。
通过条件是命令退出码为 `0`，且 rank 0–7 均打印 `passed=True`。
可用 `--tokens 1` 覆盖小 token 数，用 `--tokens 257` 覆盖 prefill 切换点，
用 `--tokens 512` 覆盖 GMM2 滞后切换点，用 `--pattern skewed` 覆盖偏斜路由。

验证和测试入口如下。

- MegaMoE 的 pytest 用例位于 [tests/](../../tests/)，文件名以 `test_mega_moe` 开头；需要上板的用例由环境变量
  `MEGAMOE_NPU_DEVICE`、`DEEPEP_MEGAMOE_NPU_DEVICES` 开启，未设置时跳过。
- [验证工具](validation/)：输入构造、CPU 数值参考和结果校验。
- 编译缓存默认保存在 `artifacts/deepep_mega_moe/`，由 Git 忽略。命令行性能测试使用临时目录保存 profiler 数据，成功后删除。

## EP8 性能测试

2026-12-09 在单机 8 张 Ascend 950DT 上对测 catccos DSL 和 `ops-deepep` C++。
DSL 来自当时的工作区快照，基于 `ce5cdf5` 并包含未提交改动。
每卡运行 1 个 rank，使用 32 个 AIC。软件环境为 CANN 9.2.0、PyTorch 2.10.0、torch_npu 2.10.0.post7。

| 模型文本 MoE 形状 | 隐藏维度 | 专家中间维度 | 路由专家总数 | 每卡路由专家 | 每卡共享专家 | Top-K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Pro | 7168 | 3072 | 384 | 48 | 1 | 6 |
| DeepSeek V4.1 Flash | 5120 | 2304 | 384 | 48 | 1 | 6 |

两种形状的 SwiGLU 限幅均为 10。两实现使用相同的合成输入和权重，随机种子为
`20260922`，按 rank 优先做确定性均衡路由。输入为 FP8 E4M3，路由专家权重为 FP4 E2M1，
共享专家权重为 FP8 E4M3FN，scale 为 E8M0，输出为 BF16。
[DeepSeek V4 Pro 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) ·
[DeepSeek V4.1 Flash 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)

每档在编译、权重打包和输入拷贝完成后预热 8 次。每批在 NPU profiler 内先对 `8192 × 8192` 的
FP32 张量原地执行 128 次 `exp` 以对齐设备队列，再连续启动 30 次融合内核，保留后 15 次。
每轮取 8 个 rank 的融合内核最大耗时，合并两批共 30 个样本后计算 p50 和 p95。
下表单位为 µs，p50 降幅按 `(1 − DSL p50 / C++ p50) × 100%` 计算。

### DeepSeek V4 Pro

| 每卡 token 数 | DSL p50 | C++ p50 | DSL p50 降幅 | DSL p95 | C++ p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 111.768 | 146.501 | 23.71% | 113.324 | 150.096 |
| 32 | 603.551 | 621.635 | 2.91% | 606.520 | 626.298 |
| 64 | 620.423 | 634.009 | 2.14% | 624.398 | 636.146 |
| 128 | 645.534 | 653.454 | 1.21% | 648.445 | 657.998 |
| 256 | 687.099 | 702.000 | 2.12% | 692.451 | 703.868 |
| 257 | 761.708 | 823.028 | 7.45% | 763.896 | 825.072 |
| 512 | 807.344 | 858.725 | 5.98% | 844.632 | 890.538 |
| 1024 | 1232.441 | 1309.444 | 5.88% | 1270.168 | 1379.701 |
| 2048 | 2297.235 | 2368.106 | 2.99% | 2314.932 | 2376.692 |

### DeepSeek V4.1 Flash

| 每卡 token 数 | DSL p50 | C++ p50 | DSL p50 降幅 | DSL p95 | C++ p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 74.249 | 106.389 | 30.21% | 75.742 | 109.664 |
| 32 | 342.476 | 365.838 | 6.39% | 344.817 | 369.268 |
| 64 | 352.461 | 374.439 | 5.87% | 354.845 | 376.587 |
| 128 | 368.673 | 387.723 | 4.91% | 370.775 | 388.915 |
| 256 | 400.424 | 424.039 | 5.57% | 404.239 | 425.688 |
| 257 | 441.717 | 503.828 | 12.33% | 443.599 | 504.948 |
| 512 | 465.598 | 511.481 | 8.97% | 470.890 | 516.661 |
| 1024 | 681.442 | 748.782 | 8.99% | 692.846 | 775.106 |
| 2048 | 1270.019 | 1346.176 | 5.66% | 1271.998 | 1348.022 |

V4 Pro 的 DSL 与 V4.1 Flash 的 C++ 在 2048 tokens 档位均使用补采的两批有效样本。
对每种形状，九档的 72 份逐卡 BF16 输出均与 C++ 逐位一致。在 32、256、257、1024
tokens 下将前一半 token 路由到相同的 6 个专家、其余 token 随机路由，再恢复均衡路由，32 对逐卡输出也均逐位一致。
命令行的 `--pattern skewed` 会让全部 token 选择同一组专家。

当前[命令行性能测试](host/benchmark.py)每次采集一批，输出 `rank_max_mean_us` 等统计量。该均值与表中两批样本的 p50、p95 口径不同。
使用表中配置时，在 8 卡命令中指定对应的 `--hidden`、`--intermediate` 和 `--tokens`，并使用
`--experts-per-rank 48 --topk 6 --num-shared-experts 1 --block-num 32 --clamp-limit 10 --seed 20260922 --warmup 8 --iters 30 --pattern balanced`。
两种配置在每卡 4096 个 token、默认 `capacity` 下均需调大 `--heap-size`。
