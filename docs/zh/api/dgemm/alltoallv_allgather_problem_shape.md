# AllToAllVAllGatherProblemShape

[English](../../../en/api/dgemm/alltoallv_allgather_problem_shape.md)

> [代码位置](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp) · [Block 接口](block/README.md) · [CATCCOS API 列表](../README.md)

## 概述

统一查询专家归属、Token 数量和本地及对端数据范围。

适用算子　AllToAllV Grouped MatMul、Grouped MatMul AllToAllV　·　模型类型　MoE

用 `MoeConstraints` 约束并行规模。`AllToAllVAllGatherProblemShape` 持有本地与全局 Token 数表，先确认来源卡和本地专家的对应关系，再计算偏移。

**继承关系** `AllToAllVAllGatherProblemShape` 和 `MoeConstraints` 均无显式基类。前者是运行时形状，后者是编译期容量模板。`DefaultMoeConstraints` 是 `MoeConstraints<2, 8, 8>` 的别名。

结构声明见 [`AllToAllVAllGatherProblemShape`](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L33)。

## 接口索引

| 接口名 | 描述 |
| --- | --- |
| [`AllToAllVAllGatherProblemShape`](#alltoallvallgatherproblemshape) | 构造专家并行问题形状对象，保存本次使用的配置。 |
| [`AllToAllVAllGatherProblemShape::k`](#alltoallvallgatherproblemshapek) | 返回矩阵乘的公共维度 K。 |
| [`AllToAllVAllGatherProblemShape::n`](#alltoallvallgatherproblemshapen) | 返回输出列数 N。 |
| [`AllToAllVAllGatherProblemShape::rankSize`](#alltoallvallgatherproblemshaperanksize) | 返回总卡数。 |
| [`AllToAllVAllGatherProblemShape::rankIdx`](#alltoallvallgatherproblemshaperankidx) | 返回本卡编号。 |
| [`AllToAllVAllGatherProblemShape::epSize`](#alltoallvallgatherproblemshapeepsize) | 返回专家并行卡数。 |
| [`AllToAllVAllGatherProblemShape::tpSize`](#alltoallvallgatherproblemshapetpsize) | 返回张量并行卡数。 |
| [`AllToAllVAllGatherProblemShape::localExpertNum`](#alltoallvallgatherproblemshapelocalexpertnum) | 返回本卡专家数。 |
| [`AllToAllVAllGatherProblemShape::expertNum`](#alltoallvallgatherproblemshapeexpertnum) | 返回全局专家数。 |
| [`AllToAllVAllGatherProblemShape::localTokensPerExpert`](#alltoallvallgatherproblemshapelocaltokensperexpert) | 查询本卡发给各专家的 Token 数，按重载返回整表或单项。 |
| [`AllToAllVAllGatherProblemShape::globalTokensPerLocalExpert`](#alltoallvallgatherproblemshapeglobaltokensperlocalexpert) | 查询各来源卡发给本地专家的 Token 数。 |

## 模板参数

### [`MoeConstraints`](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L21)

```cpp
template <uint32_t TP_SIZE_LIMIT_, uint32_t EP_SIZE_LIMIT_, uint32_t LOCAL_EXPERT_NUM_LIMIT_>
struct MoeConstraints;
```

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `TP_SIZE_LIMIT_` | `uint32_t` | 分别限制张量并行卡数、专家并行卡数、本地专家数。 |
| `EP_SIZE_LIMIT_` | `uint32_t` | 分别限制张量并行卡数、专家并行卡数、本地专家数。 |
| `LOCAL_EXPERT_NUM_LIMIT_` | `uint32_t` | 分别限制张量并行卡数、专家并行卡数、本地专家数。 |

## 接口说明

### `AllToAllVAllGatherProblemShape`

**源码** [`alltoallv_allgather_problem_shape.hpp` L40](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L40)

### 功能说明

构造专家并行问题形状对象，保存本次使用的配置。

### 函数原型

```cpp
CATLASS_HOST_DEVICE AllToAllVAllGatherProblemShape(
    UnderlyingProblemShape const originProblemShape, uint32_t rankSize, uint32_t rankIdx,
    uint32_t epSize, uint32_t expertNum, GM_ADDR ptrLocalTokensPerExpert,
    GM_ADDR ptrGlobalTokensPerLocalExpert);
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `originProblemShape` | `UnderlyingProblemShape const` | 本次调度的逻辑问题形状，分布式形状还携带卡维信息。 |
| `rankSize` | `uint32_t` | 总卡数，即 RankSize。 |
| `rankIdx` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `epSize` | `uint32_t` | 专家并行卡数。 |
| `expertNum` | `uint32_t` | 全部专家总数。 |
| `ptrLocalTokensPerExpert` | `GM_ADDR` | 每个专家对应的本地 Token 数表。 |
| `ptrGlobalTokensPerLocalExpert` | `GM_ADDR` | 各来源卡发送给本地专家的 Token 数表。 |

### 约束说明

`epSize` 须为正，且能整除 `rankSize` 和 `expertNum`。两张计数表均按 `uint32_t` 读取。

### 调用示例

```cpp
// 用本卡 Token 统计和各来源的专家统计建立问题形状。
Catccos::DGemm::AllToAllVAllGatherProblemShape problem(
    originProblemShape, rankSize, rankIdx, epSize, expertNum,
    ptrLocalTokensPerExpert, ptrGlobalTokensPerLocalExpert);
```

### `AllToAllVAllGatherProblemShape::k`

**源码** [`alltoallv_allgather_problem_shape.hpp` L53](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L53)

### 功能说明

返回矩阵乘的公共维度 K。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t k() const;
```

### 参数说明

无显式参数。

### 约束说明

使用构造时传入的公共维长度，不按卡数再次切分。

### 调用示例

```cpp
// 确定每个专家矩阵乘的公共维。
auto k = problem.k();
```

### `AllToAllVAllGatherProblemShape::n`

**源码** [`alltoallv_allgather_problem_shape.hpp` L56](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L56)

### 功能说明

返回输出列数 N。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t n() const;
```

### 参数说明

无显式参数。

### 约束说明

返回原始问题的 N 维，尾块列数还需按偏移裁剪。

### 调用示例

```cpp
// 计算输出列块数。
auto n = problem.n();
```

### `AllToAllVAllGatherProblemShape::rankSize`

**源码** [`alltoallv_allgather_problem_shape.hpp` L59](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L59)

### 功能说明

返回总卡数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t rankSize() const;
```

### 参数说明

无显式参数。

### 约束说明

返回整个通信域的卡数，包含当前卡。

### 调用示例

```cpp
// 遍历所有来源卡前取循环上界。
auto rankSize = problem.rankSize();
```

### `AllToAllVAllGatherProblemShape::rankIdx`

**源码** [`alltoallv_allgather_problem_shape.hpp` L62](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L62)

### 功能说明

返回本卡编号。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t rankIdx() const;
```

### 参数说明

无显式参数。

### 约束说明

构造时须保证 `rankIdx < rankSize`。

### 调用示例

```cpp
// 选择本卡对应的通信分片。
auto rankIdx = problem.rankIdx();
```

### `AllToAllVAllGatherProblemShape::epSize`

**源码** [`alltoallv_allgather_problem_shape.hpp` L65](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L65)

### 功能说明

返回专家并行卡数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t epSize() const;
```

### 参数说明

无显式参数。

### 约束说明

构造时须传入非零的专家并行规模。

### 调用示例

```cpp
// 按专家并行分组统计发往每组的 Token。
auto epSize = problem.epSize();
```

### `AllToAllVAllGatherProblemShape::tpSize`

**源码** [`alltoallv_allgather_problem_shape.hpp` L68](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L68)

### 功能说明

返回张量并行卡数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t tpSize() const;
```

### 参数说明

无显式参数。

### 约束说明

以整数除法计算 `rankSize / epSize`，须保证整除。

### 调用示例

```cpp
// 确定每组参与张量并行的卡数。
auto tpSize = problem.tpSize();
```

### `AllToAllVAllGatherProblemShape::localExpertNum`

**源码** [`alltoallv_allgather_problem_shape.hpp` L71](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L71)

### 功能说明

返回本卡专家数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t localExpertNum() const;
```

### 参数说明

无显式参数。

### 约束说明

专家按 EP 均分，`expertNum` 须能被 `epSize` 整除。

### 调用示例

```cpp
// 遍历本卡持有的专家。
auto localExpertNum = problem.localExpertNum();
```

### `AllToAllVAllGatherProblemShape::expertNum`

**源码** [`alltoallv_allgather_problem_shape.hpp` L74](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L74)

### 功能说明

返回全局专家数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t expertNum() const;
```

### 参数说明

无显式参数。

### 约束说明

返回全局专家数量，访问本卡专家数组时应使用 `localExpertNum()`。

### 调用示例

```cpp
// 确定本地路由计数表的长度。
auto expertNum = problem.expertNum();
```

### `AllToAllVAllGatherProblemShape::localTokensPerExpert`

**源码** [`alltoallv_allgather_problem_shape.hpp` L77](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L77) · [L80](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L80)

### 功能说明

查询本卡发给各专家的 Token 数，按重载返回整表或单项。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t localTokensPerExpert(uint32_t expertIdx) const;
CATLASS_HOST_DEVICE uint32_t localTokensPerExpert(uint32_t epIdx, uint32_t localExpertIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `expertIdx` | `uint32_t` | 本地专家或指定专家的索引。 |
| `epIdx` | `uint32_t` | 来源专家并行分组内的索引。 |
| `localExpertIdx` | `uint32_t` | 本地专家或指定专家的索引。 |

### 约束说明

`epIdx < epSize()`，`localExpertIdx < localExpertNum()`。一维重载按全局专家编号寻址。

### 调用示例

```cpp
// 查询本卡发往某个专家的 Token 数。
auto tokens = problem.localTokensPerExpert(epIdx, localExpertIdx);
```

### `AllToAllVAllGatherProblemShape::globalTokensPerLocalExpert`

**源码** [`alltoallv_allgather_problem_shape.hpp` L86](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L86) · [L89](../../../../include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp#L89)

### 功能说明

查询各来源卡发给本地专家的 Token 数。

### 函数原型

```cpp
CATLASS_HOST_DEVICE uint32_t globalTokensPerLocalExpert(uint32_t tokenIdx) const;
CATLASS_HOST_DEVICE uint32_t globalTokensPerLocalExpert(
    uint32_t rankIdx, uint32_t localExpertIdx) const;
```

### 参数说明

| 参数 | 类型及默认值 | 说明 |
| --- | --- | --- |
| `tokenIdx` | `uint32_t` | 当前 Token 或来源分片的序号。 |
| `rankIdx` | `uint32_t` | 本卡在当前通信组内的编号，从 0 开始。 |
| `localExpertIdx` | `uint32_t` | 本地专家或指定专家的索引。 |

### 约束说明

`rankIdx < rankSize()`，`localExpertIdx < localExpertNum()`。一维下标为 `rankIdx × localExpertNum() + localExpertIdx`。

### 调用示例

```cpp
// 查询来自指定卡、发给本地专家的 Token 数。
auto tokens = problem.globalTokensPerLocalExpert(srcRankIdx, localExpertIdx);
```

## 样例与源码

- [`alltoallv_grouped_matmul`](../../../../examples/alltoallv_grouped_matmul/README.md) · [`alltoallv_grouped_matmul_device.h`](../../../../examples/alltoallv_grouped_matmul/alltoallv_grouped_matmul_device.h)
- [`ascend950_alltoallv_grouped_matmul`](../../../../examples/ascend950_alltoallv_grouped_matmul/README.md) · [`ascend950_alltoallv_grouped_matmul_device.h`](../../../../examples/ascend950_alltoallv_grouped_matmul/ascend950_alltoallv_grouped_matmul_device.h)
- [`ascend950_dispatch_ffn_combine`](../../../../examples/ascend950_dispatch_ffn_combine/README.md) · [`ascend950_dispatch_ffn_combine_device.h`](../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h)
- [`ascend950_fp4_mx_alltoallv_grouped_matmul`](../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/README.md) · [`ascend950_fp4_mx_alltoallv_grouped_matmul_device.h`](../../../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/ascend950_fp4_mx_alltoallv_grouped_matmul_device.h)

更多调用场景见[算子清单](../../operators.md)。
