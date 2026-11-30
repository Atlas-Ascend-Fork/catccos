# DeepEP MegaMoE DSL

本目录包含 A8W4 decode 和 prefill 的算子实现、配置、运行入口和验证工具。
示例使用 FP8 E4M3 输入、FP4 E2M1 权重、E8M0 scale、无共享专家，
MTE/SHMEM、TopkWeightsPrefetch=false、COMBINE_NO_QUANT。
完整流水线在一次 MIX kernel launch 中执行。

| 实际每卡 token 数 | GMM1 权重列布局 | Dispatch | Combine 行缓冲 |
| --- | --- | --- | --- |
| `1 <= B <= 256`，`world <= 8` | `[gate128, up128]`，每对执行一次物理 N256 投影 | 按来源 rank 的前缀定位并搬运连续行 | 6 槽 |
| `B > 256` | `[gate \| up]`，分别执行 gate 和 up 投影 | 轮询 peer 配额 | 2 槽 |

Decode 的默认 wave 预算为 `ceil_div(2 * AIC 核数, ceil_div(intermediate, 128))`。
源 rank 在本卡打包完成后直发路由，再按来源 rank 发布带 epoch 的 count。
每个接收端检查 count 的 epoch 后即可 Dispatch。Combine 完成后，各 rank 再握手并执行 Unpermute。

直接调用内核时，从 `examples.mega_moe.weights` 导入 `prepare_gmm1_weights`，在 launch 前
调用 `prepare_gmm1_weights(weights, scales, layout)`，将普通 NZ 权重和 scale 转成当前 batch 的布局。
首次使用时清零 count 的有效槽和 `rank_sync`。
所有 rank 使用相同的布局与 launch 顺序，同一布局连续 launch 时保留 count 和 `rank_sync`。
切换布局时重新初始化对称工作区。

| 文件 | 职责 |
| --- | --- |
| `mega_moe.py` | 完整kernel、tensor参数顺序、离线IR和命令行入口 |
| `prepare.py` / `dispatch.py` / `communication.py` | Pack、Route、Count/Prefix、Dispatch与AIV1通信调度 |
| `compute.py` / `gmm.py` / `weight_prologue.py` | GMM1/2、权重展开和L1/L0流水 |
| `weights.py` | launch 前准备 GMM1 权重和 scale |
| `activation.py` / `combine.py` | SwiGLU/MX量化、Combine和Unpermute |
| `layouts.py` / `policy.py` / `constants.py` | 布局、host缓冲配置和常量 |
| `schedule.py` / `protocol.py` | 分核、同步协议 |

验证和测试入口如下。

- MegaMoE 的 pytest 用例位于 [tests/](../../tests/)，文件名以 `test_mega_moe` 开头。
- [验证工具](validation/)：输入构造、CPU数值参考和结果校验
- 运行产物及缓存：`artifacts/deepep_mega_moe/`，由Git忽略

从 `python/tla_dist_dsl` 的已配置CANN/DSL环境运行：

```bash
# 离线入口，不初始化NPU。
python -m examples.mega_moe.mega_moe --help
python -m examples.mega_moe.mega_moe --dump-tlair
```

直接导入kernel不加载验证工具。`dump_tlair`、`_fake_args`和运行入口按需加载
`examples.mega_moe.validation`，生产设备阶段不依赖测试包。

## DeepSeek V4 Pro 配置的八卡算子精度验证

在单机 8 张 Ascend 950 上，用合成输入和权重验证 A8W4 路由专家算子的精度。
模型配置使用隐藏维度 7168、专家中间维度 3072、384 个路由专家、Top-K 为 6、
SwiGLU 限幅为 10。按 8 卡均分，每卡 48 个路由专家。整模精度需另行加载官方
checkpoint，并覆盖共享专家。 [DeepSeek V4 Pro 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)

精度入口通过 `reference.make_inputs()` 按 DeepEP MegaMoE benchmark 的规则生成
FP8 输入、FP4 专家权重、E8M0 scale、路由索引和权重。默认 seed 为 `20260922`，
默认采用 `balanced` 路由。相同 seed、模型形状、每卡 token 数、EP 数和路由模式
生成与 DeepEP 相同的首轮数据，DSL 会将权重转换成设备所需的 NZ 布局。
后续迭代依次将 seed 加 1。

完成依赖安装和构建后，从 `python/tla_dist_dsl` 运行。以下命令使用每卡 256 个 token
和随机路由。
[依赖安装和构建](../../README.md#dependencies-and-build)

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random
```

每次迭代都用同一批原始输入、路由和权重在 CPU 上独立计算最终输出，并与各 rank
的全部有效 token 比较。按 DeepEP MegaMoE 的规则，所有值必须有限，混合误差
大于 0.01 的元素占比最多为 5%，单元素混合误差上限为 0.1。量化字节、跨卡
Combine 写回、Unpermute 和哨兵仍有独立的阶段检查。
通过条件是命令退出码为 `0`，且 rank 0–7 均打印 `passed=True`。
可用 `--tokens 1` 覆盖小 token 数，用 `--tokens 257` 覆盖 prefill 切换点，
用 `--pattern skewed` 覆盖偏斜路由。

## EP8 性能测试

以下是 DeepEP C++ 基线和 catccos DSL 在 EP8 情况下的性能对比，耗时降幅按 `(1 − catccos 耗时 / DeepEP 耗时) × 100%` 计算。

| 每卡 token 数 | DeepEP（µs） | catccos（µs） |  耗时降幅 |
| ---: | ---: | ---: | ---: |
| 1 | 154.95 | 140.12 | 9.57% |
| 64 | 898.75 | 873.49 | 2.81% |
| 128 | 931.13 | 904.27 | 2.88% |
| 256 | 967.91 | 940.44 | 2.84% |
| 257 | 902.00 | 885.26 | 1.86% |
| 512 | 958.93 | 941.31 | 1.84% |
| 1024 | 1293.17 | 1264.05 | 2.25% |
| 2048 | 2315.93 | 2292.90 | 0.99% |
| 4096 | 4460.41 | 4333.91 | 2.84% |

- **硬件与软件**　单机 8 张 Ascend 950DT，EP=8，每卡 1 个 rank、32 个 AIC。
  CANN 9.2.0，PyTorch 2.10.0，torch_npu 2.10.0.post7。
- **模型与输入**　H=7168，I=3072，384 个路由专家（每卡 48 个），Top-K=6，
  无共享专家，SwiGLU 无限幅。采用 A8W4，输入为 FP8 E4M3，权重为 FP4 E2M1，
  两者均使用 E8M0 scale，输出为 BF16。各实现使用相同的合成输入、权重和归一化
  Top-K 权重（seed=2026），按 rank 优先做确定性均衡路由。
- **计时**　两版均在编译、权重打包和主机拷贝完成后预热 5 轮，随后对
  `100000 × 30000` 的 FP32 张量执行 20 次 `exp` 以对齐设备队列。使用 NPU profiler
  采集 30 轮从 Pack 到 Unpermute 的融合内核耗时。取后 15 轮，每轮取 8 个 rank
  的最大耗时，再对这 15 个值求平均。
