---
name: catccos-ops-testcase-gen
description: 根据 CATCCOS 算子设计生成测试矩阵、独立 golden、测试输入与 checker，覆盖 rank 分片、尾块及缓冲槽复用。
---

# Phase 2　用例与 golden 生成

**输入**　Phase 1 的数学语义、rank 切分、合法/非法 shape 和输出精度。

## 1. 先写一个独立的逐 rank 参考

从设计公式生成输入和完整期望输出。令各 rank 具有可辨别的 A、B，固定 seed，保存真正送入设备的输入。浮点参考先将输入量化成接口 dtype，再转为设计要求的累加精度。oracle 使用普通矩阵乘、求和、拼接和切片，不要复用 kernel 的 swizzle、workspace 索引或 peer 轮转算法。

```python
# A、B 是按 rank 排序的 NumPy 数组列表，示例采用 FP32 参考累加
a = [x.astype("float32") for x in A]
b = [x.astype("float32") for x in B]
agmm = [np.concatenate(a, axis=0) @ weight for weight in b]
partial = [x @ weight for x, weight in zip(a, b)]
mmrs = np.split(np.stack(partial).sum(axis=0), len(a), axis=0)
```

手算 MMRS 的双卡输入可让 A₀=[[1],[10]]、A₁=[[2],[20]]、B₀=B₁=[[1]]。局部乘积相加得到 [[3],[30]]，rank 0 和 1 各取一行。若小 shape 不满足设备对齐，将这些标记嵌入一个合法的大矩阵，CPU 上仍保留原来的手算检查。

## 2. 按错误类型设计用例（每个用例专抓一类 Bug）

不要盲目堆砌测试形状，设计用例时要确保下面 5 类典型问题至少各有对应用例能抓出来：

| 用例类别 | 专门抓什么 Bug | 怎么构造输入 / 怎么判定 |
|---|---|---|
| **来源或归属错误** | 数据串卡、来源顺序颠倒、用错另一张卡的权重 | 给不同 rank 填**明显不同**的值，再逐 rank 校验输出。只要发生串卡或错序，结果立刻对不上，并能定位到出错的 rank |
| **尾块与非法输入** | 除不尽时越界、少算/多算末尾几行 | 选不能整除 tile 的边界 shape（M/N/K），明确本轮有效行列范围；设计文档里规定“不支持”的 shape，也要写成用例验证程序是否按预期报错拒绝 |
| **流水槽复用错误** | 上一轮数据还没读完，下一轮就提前覆盖了同一个缓冲槽 | 让**分段数 > 缓冲槽数**（例如每段高 H=384、只有 2 个槽、总长 M=896，会切出 3 段，第 3 段会重新复用槽 0），专门暴露提前覆写或同步漏等的问题 |
| **归约精度与重入残留** | 浮点误差偏大、第二次运行时没清零导致叠加了上次结果 | ① 构造**有正有负、会相互抵消**的输入，测累计精度；② 连续启动算子 **2 次及以上**，检查输出是否每次都正确初始化，有没有残留上轮脏数据 |
| **规模与兼容性** | 换卡数、数据类型、内存布局或大图后跑挂 | 覆盖设计承诺的 rank 数、dtype、layout 和不同数据规模；如果某组合受硬件限制不支持，在表里写明“不适用/跳过”及原因 |

**用例表必填字段**：每条用例记录 `case_id, shape, ranks, dtype/layout, seed, expected, atol/rtol, invariant`（即用例名、形状、卡数、类型布局、随机种子、期望结果、容差、以及它验证的约束）。

**结果判定标准**：
- **纯搬运** 和 **可精确表示的整数用例**：必须**逐元素完全相等**（零误差）。
- **普通浮点用例**：根据输出 dtype、累加长度和约定的误差模型设置 `atol/rtol` 容差，同时额外检查输出中**不能出现 `NaN` / `Inf`**。

## 3. 生成测试工件并自测 checker

按下面的通用流程为**任意通算融合算子**生成输入、参考答案和校验器：

1. **生成输入与参考答案（oracle）**：
   - 根据 `design.md` 中的逐 rank 公式，编写独立的数据生成脚本（例如 `gen_data.py`），固定随机种子，并**只使用与设备实现无关的 CPU 参考逻辑**计算期望输出（如 `expected.npy`）。
   - 为每个 rank 保存实际送入设备的输入文件（如 `rank_<r>_a.bin`、`rank_<r>_b.bin`）。
   - 明确约定输出落盘格式（按分片拼成单一 `output.bin`，还是各卡独立导出 `rank_<r>_output.bin`）以及实际输出 dtype，随工件一并交给 Phase 4。
2. **编写并自测校验器（checker）**：
   - **正例自测**：先用可手算的小样例核对 oracle，再从 golden 副本导出一份“正确输出”，确认 checker 返回通过（exit 0）。
   - **负例自测**：在副本上人为制造错误（如**交换两个 rank 的分片**、**改动单个元素**、**漏掉某个来源**、**错误初值**或**注入 `NaN`/`Inf`**），确认 checker 返回失败并能指出出错的 rank 和位置。
   - **准入门槛**：只有“正确样本通过、错误样本被稳定抓住”，才允许用该 checker 验收算子实现。始终保留原始 golden，禁止覆盖。

> **仓内参考脚本**：`scripts/mmrs_case.py` 是 950 MMRS 算子的现成实现示例（用法：`python .agent/skills/catccos-ops-testcase-gen/scripts/mmrs_case.py generate <out_dir> --shape <M> <K> <N> --ranks <R> --seed <S>`），开发其他算子时可参考其目录布局、逐 rank 导出和 checker 结构编写对应脚本。

## 4. 导出可执行矩阵并完成交接

1. **导出 `cases.json`**：按 [规模、错例与精度](references/case-matrix.md#按通算规模组织矩阵) 从 `design.md` 导出用例矩阵。每条 `invariant` 都要绑定到能暴露该问题的具体输入、检查方式和 case ID，并记录各 dtype 的误差模型与判定顺序。
2. **打通批量执行入口**：为当前算子生成调用正常入口的适配脚本，接入 [批量执行协议](../catccos-ops-correctness-eval/references/validation.md#运行全量矩阵) 或已有等价 runner。先跑通“用例解析 → 输入分片 → 负例检查 → checker 校验”这条链路，再对接 Phase 3 的真实算子目标。
3. **单一真相源约束**：生成器、checker 和性能采集必须共用同一份 `cases.json` 用例定义，**禁止**从待测输出反推期望结果。

**交付与下一步**：`cases.json` 用例表、可复现输入与生成脚本、逐 rank golden、以及通过自测的 checker；将同一份工件同时提供给 `code-gen` 和 `correctness-eval`。

## 操作手册

- [用例矩阵、输入与参考结果](references/case-matrix.md)
- [MMRS 参考脚本示例（通用结构借鉴）](scripts/mmrs_case.py)
