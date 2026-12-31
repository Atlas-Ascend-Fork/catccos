# Phase 4　逐 rank 正确性验证手册

---

## 1. 真机验收基本要求

按约定的环境和设备列表编译运行，先跑最小卡数冒烟（smoke），再覆盖本次承诺的全部功能用例：
- **隔离输出目录**：每次运行使用全新的输出目录，避免失败重试时误读上一轮旧文件。
- **逐进程检查退出码**：逐个 PID 收集每个 rank 的退出状态（裸 `wait` 或仅看最后一条命令不足以判断整组成功）；超时后终止本次进程组并保留首个错误和各 rank 最后到达的阶段，切勿误停其他作业。
- **检查重入初值**：存在性能插桩或多次迭代时，检查每轮初始条件（尤其是 `atomic ADD` 的输出清零或覆盖写）。
- **最小记录字段**：`case, rank, expected_shape, actual_shape, exit, mismatch_count, max_error, status` 和首个错误坐标；用 `PASS`、`FAIL`、`SKIP（原因）` 区分状态。

---

## 2. 通用多卡启动与对账

将 Phase 2 的 `cases.json` 固定到本次任务目录，对任意算子均按 **“① 生成输入与 golden → ② 逐 rank 启动并收集退出码 → ③ 统一 checker 校验”** 执行（完整命令模板见 [catccos-ops-correctness-eval/SKILL.md](../SKILL.md#1-用同一批输入启动每个-rank)）：

- **输出布局对齐**：单一合并输出（各卡写 `output.bin` 对应偏移）使用 `--layout combined`；各卡独立导出 `rank_<r>_output.bin` 使用 `--layout per-rank`。
- **注意参数顺序**：部分算子的 CSV/生成器参数顺序（如 `M, K, N`）与二进制参数顺序（如 `M, N, K`）不同，启动前须核对。
- **多入口一致性**：C++ example、Python CATLASS（`torchrun`）、Torch 绑定和 `dynamic_tiling` 批量测试都必须读取同一份输入、同步后导出结果，并用同一套数学参考（oracle）比对。

| Phase 2 `cases.json` 字段 | Phase 4 填写内容 |
|---|---|
| ID、类别、shape、rank、布局、dtype、seed | 实际运行命令、数据来源与输出文件 |
| 预期成功/拒绝、逐 rank 公式或预期错误 | 每个 rank 的退出码、数值差异、首错坐标或匹配的错误原因 |
| 覆盖的不变量（尾块、同槽复用、变长分片等） | `PASS` / `FAIL` / 未执行原因（全量表保留失败与跳过行） |

> **仓内参考示例**：950 C++ MMRS 可参考 `examples/ascend950_matmul_reduce_scatter` 与 `.agent/skills/catccos-ops-testcase-gen/scripts/mmrs_case.py`（`generate` + `run-950` / `check`）；该示例仅覆盖单机行主序 FP16 单次正例，压力、负例、其他算子及 Python CATLASS 变体应编写对应的适配器。

---

## 3. 使用 `run_case_matrix.py` 运行全量矩阵

仓内提供的 [run_case_matrix.py](../scripts/run_case_matrix.py) 可统一调度 C++ 与 Python CATLASS 算子测试：

```bash
set -euo pipefail
runner=.agent/skills/catccos-ops-correctness-eval/scripts/run_case_matrix.py
work=${CATCCOS_CASE_ROOT:?point to this operator test directory}
adapter="$work/run_one.py"
run=$(mktemp -d)
python "$runner" --timeout 300 "$work/cases.json" "$run/matrix" -- python "$adapter"
```

- **调度协议**：runner 按顺序为每条非性能 case 新建编号目录（保存 `case.json`、`argv.json`、`run.log`），并以 `python run_one.py <case.json绝对路径> <本条结果目录>` 调用适配器。适配器在目录内创建新的输入子目录、运行真实入口、收齐各 rank 结果后写入 `result.json` 并返回明确退出码。Linux 下超时会结束适配器及其同进程组子进程。
- **不同路线适配要点**：
  - **C++**：串起数据生成、多 rank 二进制启动与 checker，拒绝复用已存在的数据目录。
  - **Python CATLASS**：用 `torchrun` 启动目标入口并按 `case.json` 传入 shape/dtype/layout/seed/核数；各 rank 写独立结果文件，避免并发覆盖同一摘要。重复启动压力测试必须在**同一进程**内逐次对拍并记录真实 `checked` 次数。
- **`result.json` 格式约定**：
  - 正例：
    ```json
    {"case_id": "op_s", "passed": true, "ranks": [
      {"rank": 0, "exit": 0, "passed": true, "checked": 1, "max_abs_error": 0.0},
      {"rank": 1, "exit": 0, "passed": true, "checked": 1, "max_abs_error": 0.0}
    ]}
    ```
  - 负例（超时、崩溃或环境不可用**不算**预期拒绝）：
    ```json
    {"case_id": "reject_m", "passed": true, "observed_error": "m must be divisible by world_size"}
    ```

---

## 4. 先验 checker、再查精度标准与失配定位

### 4.1 反向测试 checker
在正式验收前，取临时副本人为注入错误（**交换两个来源块 / 截短一行 / 改一个有效元素超阈值 / 注入 `NaN` / 移走一个 rank 文件**），分别跑 checker，确认都返回非零退出码或明确失败。对负例确认捕获的是约定的参数错误，而不是超时、崩溃或找不到库。

### 4.2 精度判定速查（`rtol` / `atol` / `eb`）

完整分类与规则见 [case-matrix.md §3 精度判定规则](../../catccos-ops-testcase-gen/references/case-matrix.md#3-精度判定规则运行前先冻结不准事后放宽)，运行时**先查结构与 `NaN`/`Inf`，再按事先冻结的判据算误差**：

| 算子分类 / 模式 | `rtol` / `atol` | 平均偏置 `eb` 上界 | 判定说明 |
|---|---|---|---|
| **纯搬运 `MOVE` / 整型 `COMPUTE_INTEGER`** | `0` / `0` | `0` | 逐元素（必要时逐比特）完全相等 |
| **量化 `COMPUTE_QUANT`** | FP16 参考 `2^-8` | 按量化契约 | 须先核对 scale、舍入、饱和与解码规则 |
| **普通浮点 `COMPUTE_FLOAT`**（`<2048` / `≥2048`） | • **FP16**：`2^-8` / `2^-7`<br>• **BF16**：`2^-7` / `2^-6`<br>• **FP32**：`2^-11` / `2^-10` | • **FP16**：`2^-10`<br>• **BF16**：`2^-7`<br>• **FP32**：`2^-14` | 双统计要求：逐点满足 `abs(diff) <= rtol * max(abs(golden), 1)`，且 `eb = abs(mean(diff)) / max(abs(golden))` 不超界（`atol = rtol`） |
| **高精度浮点 `COMPUTE_FLOAT_HIGH_PRECISION`** | FP16/BF16：`2^-11`<br>FP32：`2^-14` | 同对应 dtype | 仅用于明确声明的高精度契约 |
| **常规 `allclose`（任务另有约定时）** | 按任务约定冻结 | — | 逐点判 `abs(diff) <= atol + rtol * abs(golden)`（**不可与双统计阈值混用**） |
| **可选双参考兜底（预先允许时）** | 相对同精度参考 | — | `MaxRE / MeanRE / RMSE` 比值分别 `≤ 10 / ≤ 2 / ≤ 2`；分开记录 `basic_pass / reference_pass / final_pass` |

> **禁止**：仅因报错就临时调宽容差。缺 rank、漏块、非有限值、错位等结构错误不能靠阈值放行。

### 4.3 常见错误现象与排查方法

| 错误现象 | 验证方法（单变量对照） | 排查方向 |
|---|---|---|
| **固定间隔整行出错** | 仅修改行距（padding stride），在 padding 区填入标记值后复测 | 若出错周期随行距变化，重点检查物理 stride、元素/字节单位换算与尾块拷贝 |
| **本地正确、远端部分全零** | 仅让单个源 rank 填非零数据，分别导出「发布后」和「GET 后」的数据 | 若发布后正确而 GET 后出错，重点检查 peer 编号、对称地址偏移与同步可见性 |
| **前几轮正确、后续轮次出现旧值** | 在同一进程内连续运行 `1 / S / S+1` 轮（`S` 为缓冲槽数）并逐轮对比 | 跨轮出错查同槽复用与 release 信号；跨次启动出错查 epoch、初值与缓存签名 |
| **整体结果固定偏大、偏小或呈倍数偏差** | 暂时关闭可选 bias，仅激活单个源 rank，对比归约前后的中间结果 | 重点检查本地贡献是否重复累加、bias 叠加次数、scale 位置与累加精度 |
| **相同输入结果偶发不一致** | 分别运行固定顺序对照版本和多次并发版本，均与同一份 golden 逐点比对 | 区分浮点累加顺序差异与同步缺失导致的丢写；记录最差一轮，不可只保留通过结果 |

复验顺序：**原失败 ID → 同机制相邻边界 → 完整功能集 → 目标入口**。改动共享协议、缓冲布局、模板分派或编译依赖后，将受影响的旧证据标为待复验并保留历史报告。

---

## 5. 报告审核标准

1. **`case_matrix_report.md`**：保留全部 case ID 与状态。重复 ID、复用输出目录、缺失/重复 rank、非零退出、checker 失败、重复次数不足均不能判通过；`defer` 须写具体原因；仅含 `performance` 的清单不能通过功能验收。
2. **`correctness_report.md`**：汇总用例数、实际设备、运行版本、原始命令及输入/输出位置；逐行列 `case_id | rank | shape/dtype | tolerance | exit | max_abs/max_rel/eb | 首错坐标 | 状态 | 日志`（不适用指标注明原因）。缺 M 档或仅 smoke 的完整任务继续补测。
3. **不变量对账表**：另列 `invariant | 触发输入 | 判定方法 | case_id | 结果`（如单源标记查仅贡献一次、padding 哨兵查尾块不越界、跨槽+换 seed 查复用、归约后普通写查 atomic 复位）。未测不变量也须列出。
4. **放行条件**：非性能 case 全部通过且承诺的不变量均有证据，才可交给 Phase 5（`interim` 走读）。修复后必须用新输出目录，保留最早失败日志。
