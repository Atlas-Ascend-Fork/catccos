# Phase 1　通算融合设计

将下列信息写进目标算子的设计；已有设计可增量补充。它同时供 C++、Python CATLASS、golden 和走读使用。SHMEM 开发流程中的语义契约在这里用公式、表格或伪代码表达，Python CATLASS（tla_dist） 是另一项具体的实现选择。

| 设计项 | 需要落到纸面的问题 |
|---|---|
| 输入输出 | 对每个输入列 shape、dtype、累加类型、布局/stride、设备及 rank 分片/复制规则；给出合法 shape 和拒绝条件。 |
| 集合通信语义 | 写出本地计算、通信、最终结果的次序；缩约算子、通信组、分片轴、rank 顺序、输出归属、原子累加的初值。 |
| 能力映射 | 列仓内最接近的示例、真实类型或 Python 原语、可复用部分、差异、需要的新组件；记录 SoC 与所选 transport 的组合。 |
| 调度 | AIC 每次负责哪块输出、如何遍历 K；AIV 如何分配 peer 与数据块；有效核数从启动形态/设备取得。给出 tile、尾块、chunk、stage 的含义。 |
| 地址和容量 | 给出源、目的的 rank 和元素偏移、行 stride、单位、有效范围；为本地 GM、对称 GM、UB、L1、L0 分别核算峰值字节，计入对齐、槽数及同时存活的临时块。 |
| 同步 | 说明写入提交、传输完成、peer 可见、消费者读完与可覆盖各由何事件保证；跨 rank barrier 的参与者及次数须一致。检查首轮、最后一轮、无任务核及慢 rank。 |
| 验收 | 将每个重要不变量映射到一个 case；有性能目标时记录等价 baseline、形状、并行规模、测量边界和指标。 |

### 两个容易混淆的语义

* AllGather + Matmul，A 沿行分片，B 为本地输入：`C_r = concat(A_0,…,A_{R-1}, axis=0) @ B_r`。来源决定输出行段，目的 rank 决定乘哪个 B。
* Matmul + ReduceScatter，M 可被 R 整除且按行均分：先用各 rank 自己的 A、B 乘出 `P_s`，再取 `sum_s(P_s)[r*M/R:(r+1)*M/R, :]`。输出只有本 rank 的分片。若要支持不均匀切分，另写每个 rank 的起止规则。

### stage 的设计示例

对双缓冲 AllGather，设每个来源一轮最多发 H 行，`j` 为轮次，`i` 为块内有效行，`s` 为来源。缓冲区行号为 `((j % stages) * R + s) * H + i`；输出行号为 `s*M + j*H + i`。对称区 A 至少需要 `stages * R * H * aligned_row_stride * sizeof(A)` 字节；再加同时分配在同一区域的其他对象。写一轮、发 ready、AIC 读完释放、复用前等释放；检查所有参与者按相同顺序申请相同大小的对称区。这个布局来自 AllGather 样例，其他算子根据自身数据流重新推导。

### 把需求交给两个生成器

先完成 [需求分析六步与两个语义 oracle](requirements.md)。把结果写入算子的 design.md。以双卡 MMRS 为例，下表就是 Phase 2、3、4 共同读取的契约；开发时把引用替换为本次算子的文件和符号。

| 字段 | 示例值与后续用途 |
|---|---|
| interface | 两卡各持 A[M,K]、B[K,N]；沿 M 等分，M % R = 0；C_r[M/R,N]；分别声明输入、累加、通信和输出 dtype |
| semantics | 先 P_s=A_s@B_s，再 C_r=sum_s(P_s)[r*M/R:(r+1)*M/R,:]。oracle 用各卡独立输入复现这个表达式 |
| topology | 所有 rank 使用相同分组及 rank 顺序；算出目的 rank 与该目的负责的行；给一个本地块、一个远端块的偏移例子 |
| schedule.compute | 指定 Cube 路径、L1/L0 tile、K 尾块、AIC 任务分配。C++ 用实际 Config/BlockMmad 符号，Python CATLASS 用 block_mmad 与 tensor 类型 |
| schedule.comm | 指定 peer、GET/PUT、完成点；若使用 atomic ADD，给出本地贡献和远端贡献的次序、输出初值和重复运行的清零点 |
| memory | 用“槽数 × 每槽实际 tiles × 对齐 stride × 元素字节”列出对称 GM、每核 L1/L0、UB；总量与目标平台及分配字节逐项比对 |
| ordering | 标明 AIC 写何处，何时发布；远端读前等什么，何时确认不会再读这一槽；列首轮、稳态和末轮的差异 |
| correctness / performance | 把至少一个 case ID 关联到每种不可破坏的条件；需要性能时选定等价基线、目标规模和端到端测量单位 |

交付前以同一块数据分别从写端和读端推导最终 `(rank, row, col)`。两条推导不一致时先改设计图或布局表达式。C++ 路线继续读 [配置](../../catccos-ops-code-gen/references/cpp-config.md)、[kernel](../../catccos-ops-code-gen/references/cpp-kernel.md)；Python 路线继续读 [Python CATLASS](../../catccos-ops-code-gen/references/python-catlass.md)。

### 通算融合设计契约

先写逐 rank 的数学关系、输入输出和精度，再写实现、并行分工、容量和验证。以下 YAML 可放进目标 `docs/design.md`，也可使用同字段的现有设计表。它描述一例已知能够推导地址的双卡 Python CATLASS MMRS，性能与设备分配仍要按本次任务核实。

```yaml
meta:
  op_name: matmul_reduce_scatter
  op_kind: fused_compute_comm
  route: tla_dist
  torch_required: false
  performance_required: true
  performance_auto_optim: false  # 本例明确只测性能，实际任务继承 phase0_intake
  optim_mode: "off"
  max_opt_rounds: 0
source:
  revision: "10edf9b"
  reference: python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py
  assumptions: ["M can be divided by R", "20 available AICs per rank"]
interface:
  inputs:
    - {name: A, shape: [M, K], dtype: f16, layout: row, role: local}
    - {name: B, shape: [K, N], dtype: f16, layout: row, role: local}
  outputs:
    - {name: Y, shape: ["M/R", N], dtype: f32, layout: row, visibility: local_shard}
semantics:
  local: "P_s = A_s @ B_s"
  collective: "sum over s, then scatter along M"
  output: "Y_r = sum_s(P_s)[r*H:(r+1)*H, :], H=M//R"
topology: {soc: Ascend950, world_size: 2, group: all_ranks, transport: mte}
buffers:
  symmetric: {name: workspace, shape: [51200, 256], dtype: f32, stages: 2}
  local: {name: output, init: local_product, combine: remote_get_add}
schedule:
  compute:
    compute_path: device_catlass_coc
    implementation: catlass.tla.mmad
    accumulator: f32
  core_partition:
    mode: CoC
    aic_count: 20
    aiv_work: "sub_block 0, logical id < 20"
    sync_participants: "both AIV sub-blocks, all ranks"
  tiling: {bm: 128, bn: 256, bk: 256, sk: 64, comm_interval: 10, tail: origin_shape}
  phases: [wait_reuse, produce, publish, pipe_drain, sync_all_mte, get_add, pipe_drain, sync_all_mte, release_if_reused]
correctness:
  oracle: "CPU FP32 matmul per rank, sum, slice"
  tolerance: {method: allclose, rtol: 0.015625, atol: 0.0625}
  invariants:
    - {id: self_once, case: rank_marker, check: one_nonzero_source}
    - {id: slot_reuse, case: tail_three_rounds, check: "5122x2516x330, M/N/K"}
performance:
  metric: e2e_us
  scales: [S, L]
  baseline_search: "verify fused API precision, else FP32 GEMM result + ReduceScatter"
```

**把约束写成可验证的决策。**

1. **计算。** C++ 以仓内固定 CATLASS 的 Config、BlockMmad 为基准，Python 以相同版本的 `tla.mmad` 为基准。交付融合路径在设备侧算矩阵并与通信协作。显式允许的 `host_aclnn` 过渡版本说明原因、额外 GM 和启动成本、升级条件，区分串行对照和融合实现。
2. **能力映射。** 每行填 `需求 | 仓内文件与符号 | 能直接复用的范围 | 缺口 | 实现或拒绝策略 | case_id`。例如 MMRS 需要 FP32 归约时，先核实模板实参。`examples/ascend950_matmul_reduce_scatter/main.cpp` 默认 `ElementD=half`，Python MMRS 通信输出为 FP32。不能把前者的存储、atomic 或误差预算直接套给后者。
3. **数据放置。** 比较源直接落对称区、源先写普通 GM 再 staging、目的直接落最终输出三种方案。逐块列出源与目标的 rank、对称基址、元素偏移、字节数、权限及生命周期。普通 GM 不能当成可远端解析的对称地址。变长场景按各 rank 一致的容量申请，传有效长度，检查前缀和、零长度和最大偏移。
4. **调度。** 标出参与通信的核、只参加 barrier 的核和计算核。按目标 kernel 验证逻辑 block 与 sub-block 的编号方式。对每个槽给出 `写者 → 完成事件 → 可见范围 → 读者 → 释放者 → 下一次写`。无任务的核也要能走完所有匹配事件。若采用点对点通知，列出 peer、槽、轮次和跨 launch 的序号复位。
5. **预演。** 手算一块首轮、一块尾轮和一块首次复用。对每种情况核对访问区间在分配范围内，每个有效输出仅被规定来源贡献一次，所有等待均有人发布。列出不支持组合应在哪一层报错、用哪个负例覆盖。把输入语义、编译和测试命令交给下一阶段。

### 设计评审到构建、验收的交接

将以下字段并入前面的契约。缺信息时区分待用户决定与可在目标环境核实的事实。保留约束来源和判断结果，避免下一阶段重新猜测。

| 交接项 | 需要填入的实际内容 | 进入下一阶段的依据 |
|---|---|---|
| 语义与能力 | shape_relations、每 rank 的局部公式、跨 PE 操作、输出可见性、临时区与别名、允许的 cast | 任意输出坐标可回溯到输入，原语与设备实现有对应符号 |
| 设计审查 | [分核推演](scheduling.md)、通信量、活跃链路、容量、尾轮、事件和失败策略 | 说明为何某些 peer 无法同时传输，估算峰值分母和可能的串行段 |
| 构建契约 | 工作树版本、实际 CANN/SHMEM、SoC、目标、编译命令、产物位置、运行参数、设备映射 | 用相邻示例证明入口存在，确认源码和部署产物属于同一版 |
| 验证契约 | 不变量→case ID→oracle→判定规则、失败类型、超时、输出文件、复验范围 | 负例能拒绝，正例能逐 rank 归属，计算和通信错误可区分 |
| 性能契约 | 生产场景原顺序、计时界面、baseline_search、目标、对照不可用时的处理、优化轮数 | 继承 Phase 0。明确只交付某一阶段时标记后续项未请求 |
