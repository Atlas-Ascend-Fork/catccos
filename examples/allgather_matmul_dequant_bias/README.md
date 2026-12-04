# AllGather矩阵乘法反量化算子设计文档

## 1. 算子概述

### 1.1 功能描述
AllGather矩阵乘法反量化算子（AllGatherMatmulDequantBias）是一个支持INT8量化和偏置（Bias）的分布式矩阵乘法算子，它结合AllGather通信模式，用于推理场景。

算子的执行是一个流水线过程：首先，AIV核执行`AllGather`操作，将各个Rank的INT8输入矩阵`A`收集到一块共享工作空间中。接着，AIC核基于这块共享空间中的`A`矩阵和本地的`B`矩阵执行`INT8`矩阵乘法，加上偏置。最后，Fixpipe读取`INT32`累加结果并完成反量化，得到最终的`FP16`输出。

### 1.2 算子签名
Host将矩阵尺寸、Rank信息、数据地址和通信配置组装为`DeviceOp::Arguments`，通过`Initialize(args)`初始化，再调用`Run(stream, blockNum, fftsAddr)`启动算子。

```cpp
DeviceOp::Arguments args{
    problemShape,                     // 矩阵尺寸M、N、K
    static_cast<uint32_t>(rankId),    // 当前Rank编号
    static_cast<uint32_t>(rankSize),  // Rank总数
    cocTiling.commInterval,           // 每轮通信的M维分块数
    kernelParams.ptrA,                // 输入矩阵A，[M, K]，INT8
    kernelParams.ptrB,                // 输入矩阵B，[K, N]，INT8
    kernelParams.ptrC,                // 输出矩阵C，[M * rankSize, N]，FP16
    kernelParams.customPtrs[1],       // 逐列反量化缩放因子，[N]，uint64_t编码
    kernelParams.customPtrs[0],       // 逐列偏置，[N]，INT32
    gmSymmetric,                      // AllGather使用的SHMEM对称工作区
    commCoreSplit,                    // 通信核划分
    commBlockShape,                   // 通信块形状
    commTileShape};                   // 单次搬运分片的形状
```

### 1.3 输入输出规格
| 参数 | 形状 | 数据类型 | 描述 |
|------|------|----------|------|
| `ptrA` | `[M, K]` | INT8 | 本Rank的输入矩阵A |
| `ptrB` | `[K, N]` | INT8 | 本Rank的输入矩阵B |
| `ptrC` | `[M * rankSize, N]` | FP16 | 本Rank的输出矩阵 C |
| `ptrScale` | `[N]` | `uint64_t` | 编码后的逐列反量化缩放因子 |
| `ptrBias` | `[N]` | INT32 | 加到累加结果上的逐列偏置 |
| `ptrSymmetric` | - | INT8 | 用于暂存AllGather输入A分片的SHMEM对称工作区 |

## 2. 量化算法设计

### 2.1 核心计算流程
```mermaid
graph TD
    subgraph "AIV: 通信"
        A["Input A (per Rank)"] --> AG{"AllGather"}
        O["Other Ranks' A"] --> AG
    end

    subgraph "AIC: 计算"
        AG --> GA{"Gathered A (Workspace)"}
        GA --> M{"Matmul"}
        B["Input B"] --> M
        BI["Input Bias"] --> M
        M --> R["INT32 Accumulator (L0C)"]
        R --> DQ{"Fixpipe Dequantize"}
        S["Input Scale"] --> DQ
    end
    DQ --> F["FP16 Output (ptrC)"]
```

### 2.2 量化与反量化公式
```c++
    // 伪代码: AllGather (on AIV)
    // Gathers matrix A from all ranks into a shared workspace
    gathered_a_int8 = allgather(a_int8);

    // 伪代码: Matmul + Bias (on AIC)
    // Uses the gathered A to perform the matmul
    result_int32 = matmul(gathered_a_int8, b_int8) + bias;

    // 伪代码: Dequantize + Store (on Fixpipe)
    // Applies the decoded per-column scale and writes the saturated FP16 result to ptrC
    result_fp32 = result_int32 * scale;
    output_fp16 = cast_to_fp16(clamp(result_fp32, -65504.0f, 65504.0f));
```

## 3. 核心实现架构

### 3.1 计算与通信分离
算子采用计算（AIC）和通信（AIV）分离的设计。
- **AIC (AI Core)**: 负责执行高密度的`INT8 × INT8 → INT32`矩阵乘法计算并加上偏置，通过Fixpipe反量化并写回。
- **AIV (AI Vector Core)**: 负责执行`AllGather`通信。

### 3.2 主要模块
- **BlockMmad**: 基于`catlass`的矩阵乘法模块，通过`MmadAtlasA2PingpongBias`调度策略，执行分块的INT8矩阵乘法。
- **CommBlock**: `catccos`库提供的通信模块，用于执行`AllGather`操作。它将所有Rank的INT8矩阵A收集到每个Rank。
- **Fixpipe**: AIC内的硬件单元，用于在写回时，对INT32结果进行反量化，并转换为`FP16`。

## 4. 内存布局设计

### 4.1 全局内存 (Global Memory)
- **输入布局**: `ptrA`, `ptrB`, `ptrBias`, `ptrScale`指向的输入均存储在GM中。
- **中间结果布局**: 每个Rank计算出的 `INT32` 累加结果存储在片上L0C中。
- **输出布局**: 最终的`FP16`输出存储在`ptrC` 指向的GM空间中，形状为 `[M*rankSize, N]`。

### 4.2 共享内存 (Symmetric Memory)
- **用途**: `ptrSymmetric` 指向的对称内存区域被用作 `AllGather` 操作的**临时工作空间（Workspace）**。
- **工作方式**: 在 `AllGather` 过程中，每个Rank将自己的INT8矩阵A分片写入各Rank的对称工作区，然后各Rank从本地工作区读取本轮收集到的A分片。
- **布局**:
  ```cpp
  Catlass::layout::RowMajor layoutSymmetric{
      WORKSPACE_STAGES * rankSize * commSizeM,
      K,
      RoundUp<int64_t>(K, Catlass::BYTE_PER_FRACTAL / sizeof(ElementA))
  };
  ```

## 5. 通信模式适配

### 5.1 流水线计算与通信
算子的核心是一个计算与通信流水线，而不是分立的阶段。
1.  **通信 (AIV)**: AIV核启动 `AllGather` 操作，将一个分片(chunk)的 `A` 矩阵从所有Rank收集到共享内存工作区。
2.  **AIC**: 在A分片就绪后执行 `Matmul(A_chunk, B) + Bias`，将INT32累加结果保存在L0C。
3.  **Fixpipe**: 在每个分片写回时完成反量化，将FP16结果直接写入`ptrC`中的对应位置。

这个过程通过多级缓冲（`WORKSPACE_STAGES`）进行流水线处理，以重叠通信和计算，隐藏延迟。

### 5.2 流程图
```mermaid
sequenceDiagram
    participant AIV
    participant Workspace
    participant AIC
    participant C as FP16 Output (ptrC)

    loop Pipeline for each chunk
        AIV->>+Workspace: AllGather(A_chunk)
        Workspace-->>-AIV: Done
        AIV->>AIC: Signal chunk is ready
        AIC->>+Workspace: Read chunk
        Workspace-->>-AIC: Data
        AIC->>AIC: Matmul(chunk, B) + Bias
        AIC->>C: Fixpipe dequantizes and writes FP16
    end
```

## 6. 工作空间管理

### 6.1 多阶段流水线
算子使用 `WORKSPACE_STAGES = 2` 的多阶段流水线设计，通过 `commInterval = 3` 控制通信间隔，实现计算与通信的重叠。

### 6.2 内存复用策略
- **共享内存复用**: 使用共享内存作为AllGather操作的临时缓冲区，避免重复分配。
- **流水线缓冲**: 通过多阶段设计，实现计算与通信的并行执行。

## 7. 总结

该量化算子通过将高成本的通信操作（AllGather）在 `INT8` 数据上完成，避免了在 `FP16` 或 `FP32` 上进行通信，从而优化了性能。同时，通过精确的量化参数处理，确保了在多Rank环境下的计算精度。共享内存（Symmetric Memory）在此过程中扮演了关键的临时数据交换区的角色。

## 8. 使用指南

### 8.1 编译

```bash
cd examples/allgather_matmul_dequant_bias/
bash scripts/build.sh
```

### 8.2 运行

```bash
# 在2个设备上运行（设备0和1）
bash scripts/run.sh 0,1

# 在4个设备上运行（设备1, 3, 5, 7）
bash scripts/run.sh 1,3,5,7
```

### 8.3 测试形状

测试形状定义在 `scripts/test_shapes.csv` 中：

```
M,K,N
128,128,128
16384,27392,4096
131072,8192,3072
64,16384,7168
```

### 8.4 数据文件

脚本在示例目录的`out/`下为每组测试形状生成数据:

- `a_gm_rank<rank>.bin`: 保存该Rank的INT8输入矩阵A
- `b_gm_rank<rank>.bin`: 保存该Rank的INT8输入矩阵B
- `bias_gm.bin`: 保存INT32逐列偏置
- `scale_gm.bin`: 保存按`uint64_t`编码的逐列反量化缩放因子
- `golden_rank<rank>.bin`: 保存该Rank的FP32参考输出
- `output_rank<rank>.bin`: 保存该Rank的FP16实际输出
- `d_gm.bin`: 数据生成脚本写出的FP32全零占位文件

### 8.5 验证

脚本会自动验证输出结果与黄金参考的差异，使用现有的 `verify_result.py` 进行精度验证。该验证脚本支持 fp16 数据类型的精度检查。

### 8.6 调试模式

设置环境变量启用调试模式：
```bash
export debug=1
bash scripts/run.sh 0,1
```

调试模式下会使用全1矩阵和固定缩放因子，便于问题排查。

### 8.7 环境要求

- Ascend Toolkit 已正确安装
- SHMEM 环境已配置
- PyTorch 支持（用于数据生成和验证）
- 支持 fp16 数据类型的硬件环境
