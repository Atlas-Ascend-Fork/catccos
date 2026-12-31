---
name: catccos-ops-correctness-eval
description: 使用已有 case 和独立 golden 验证 CATCCOS 算子的多卡数值正确性，收集每个 rank 的结果及失败证据。
---

# Phase 4b　正确性验证

**输入**　Phase 2 的原始 case 与 golden、Phase 4a 的可运行入口、rank 与设备列表。

## 1. 用同一批输入启动每个 rank

从 Phase 2 的 `cases.json` 中取出 `shape`、`seed`、`ranks`、`dtype`、容差和输出格式约定。为每轮验证创建**独立的临时输出目录**，先做最小卡数冒烟（smoke），记录设备映射和每个进程的退出码，再跑全量功能矩阵；失败重试时保留上一轮原始日志。

### 通用多卡启动与验收模板

无论哪种算子，执行步骤都一致：**① 生成输入与 golden → ② 为每个 rank 启动独立进程并收集各自退出码 → ③ 所有进程成功后统一调用 checker 校验**：

```bash
set -euo pipefail
run=$(mktemp -d)
case_dir="$run/case"
devices=${CATCCOS_TEST_DEVICES:-0,1}
port=${CATCCOS_TEST_PORT:?set an available bootstrap port}
ranks=<RANK_SIZE>

# 1. 使用 Phase 2 的独立脚本生成输入与 golden
python "<GEN_SCRIPT>" generate "$case_dir" --ranks "$ranks" --seed "<SEED>" <SHAPE_ARGS>

# 2. 按逻辑 rank 启动多进程，分别保存 stdout/stderr 并收集退出码
pids=()
for (( r = 0; r < ranks; r++ )); do
    timeout 90s "<EXEC_BIN>" "$ranks" "$r" "tcp://127.0.0.1:$port" \
        <RUNTIME_SHAPE_ARGS> "$case_dir" "$devices" >"$run/rank-$r.log" 2>&1 &
    pids+=("$!")
done

rc=0
for (( r = 0; r < ranks; r++ )); do
    if wait "${pids[$r]}"; then status=0; else status=$?; rc=1; fi
    echo "rank=$r exit=$status"
done
(( rc == 0 ))

# 3. 统一用独立 checker 校验（注意按实际输出布局选择 combined 或 per-rank，并传入真实输出 dtype）
python "<CHECKER_SCRIPT>" check "$case_dir" --layout "<combined|per-rank>" --dtype "<OUT_DTYPE>"
```

- **输出布局对齐**：单一合并输出（各卡写 `output.bin` 自己负责的分片）选 `combined`；各卡独立导出 `rank_<r>_output.bin` 选 `per-rank`。
- **其他入口一致**：Python CATLASS（`torchrun`）、Torch 绑定和 `dynamic_tiling` 批量测试都必须**加载同一份输入**，同步后导出结果，再用同一套数学参考（oracle）比对。
- **注意参数顺序**：部分算子的 CSV/生成器参数顺序（如 `M, K, N`）与二进制参数顺序（如 `M, N, K`）不同，启动前须核对清楚。

> **仓内参考示例**：950 C++ MMRS 可直接复用 `.agent/skills/catccos-ops-testcase-gen/scripts/mmrs_case.py`（配合 `build/bin/ascend950_matmul_reduce_scatter`）作为上述模板的参考实现。

## 2. 从进程成功查到输出正确

若交付包含 CATCCOS 批量测试，还需从 `tests/dynamic_tiling` 的入口重放同一 case。先在 `utils/info.h` 补枚举和名称映射，从 `tests/dynamic_tiling/include/operator_host.h` 引入 host，在对应 SoC/dtype 的 `impl/kernel_*.cpp` 实现 launch，再到 `include/launch_map.h` 注册。剩下按需补 LUT 和 CMake。验收时保留 dispatcher 选中的配置、输出和逐 rank 结果，与直接 example 的输出对照。

1. **进程与文件。** 每个预期 rank 都退出成功，并能证明输出来自本次运行。用输出契约推得应有的元素数、字节数和分片起止；单个 rank 的 PASS 仅覆盖它的输出。
2. **数值。** 按实际 dtype 解码输出，逐 rank 比较 shape、首错坐标、不匹配数量、最大误差和非有限值。坐标同时记录 shard 内坐标与全局坐标。上面的脚本使用小整数生成输入，默认零容差；其他输入使用 Phase 2 事先约定的容差。
3. **负例。** 对设计声明拒绝的输入，记录谁先检查、退出状态和具体诊断。若入口接收了非法 shape 并写出文件，记为失败。自测 checker 时在副本中篡改值，保留算子原始结果。
4. **重复与边界。** 先跑整 tile，再跑尾 tile 和首次跨槽复用；归约路径连续启动两次抓初值残留。对真实接口支持的 dtype、分片数、布局逐项填表。

## 3. 按首错分流

| 首个可重复的差异 | 优先核对 |
|---|---|
| 各 shard 数值正确但顺序交换 | rank→设备、全局行偏移、concat/split 轴、peer 映射 |
| 只在尾块出现差异或越界 | 有效 M/N/K、源和目的 stride、输出文件偏移 |
| 第 S+1 段或反复运行才错 | release 和覆写先后、异步搬运完成、同一暂存区被在途操作复用 |
| 第二次启动多出上次结果 | atomic ADD 前的目的块初始化、本地贡献写入位置、同步边界 |

每行写出 case、rank、退出码、误差、首错坐标、日志和结论。数值错误退回实现或设计，修复后重跑同一 case 及邻近边界；最终明确通过范围和未运行 case 的原因。

## 4. 按矩阵和不变量验收

使用 [批量执行工具](scripts/run_case_matrix.py) 或目标已有的等价入口执行 [全量矩阵](references/validation.md#运行全量矩阵)。按 Phase 2 的 ID 做全量对账，覆盖 smoke、功能、边界、负例和重复运行。性能 case 在此标记 SKIP，转 Phase 6 单独采集。逐 case 记录所有 rank、退出码、checker、精度统计和覆盖的不变量。任何必测项缺失、失败或延期时说明原因和受影响范围，保留原报告，修复后在新目录重跑。只有达到设计承诺的功能范围才交给 Phase 5。

首次达到约定精度要求时，立即在正确性报告中记录 `t1`、开箱时间、源码版本（含未提交差异）、构建选项和 tiling，留存可重现的首版供 Phase 6 测量。单次 smoke 不代表全量通过。优化轮的精度复测另记，不得重置 `t1`。

**交付与下一步**　逐 case、逐 rank 的 PASS/FAIL/未执行原因和证据路径；交给 code-review。

## 操作手册

- [逐 rank 验收和可执行双卡例子](references/validation.md)
- [批量验证框架的七步接入](references/dynamic-tiling.md)
