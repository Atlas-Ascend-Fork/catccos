# Python CATLASS 构建与诊断

下文路径相对于 `python/tla_dist_dsl/`。

### 分层验证与诊断

在 Python CATLASS 目录及其匹配的 Python 环境，先检查可导入 `catccos.tla_dist`、`catlass._mlir.ir`；设备执行还需匹配的 torch_npu、SHMEM Python 包、运行库与设备 bitcode。构建步骤、固定版本和环境变量见该目录 README。

| 阶段 | 可复现的参考入口 | 通过说明 |
|---|---|---|
| 前端 | `python examples/fusion_ops/matmul_reduce_scatter.py --dump-tlair` | 生成目标块、通信指令与必要的同步；记录 IR。新变体提供相应入口 |
| 设备编译 | 按 README 构建编译器与 bitcode，从示例 compile 调用检查 lowering 和设备产物 | 保存实际编译诊断或产物；工具链导入失败单列 |
| 多卡执行 | `ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 examples/fusion_ops/matmul_reduce_scatter.py --force-recompile` | 设备号可替换；检查 rank 与可见设备映射、SHMEM 生命周期及每个 shard 的 CPU 参考结果 |

### 先隔离原语，再调融合

在相同设备映射上选择匹配的独立用例。它们由 torchrun 直接启动，pytest 默认收集不到这些脚本。

```bash
python -m pytest tests/frontend/ops/test_comm.py tests/test_example_ir.py tests/test_matmul_reduce_scatter_stages.py -q -ra
torchrun --standalone --nproc-per-node=2 tests/end_to_end/test_remote_copy_mte.py
```

- 先看 skipped 原因。缺原生 MLIR 时纯 Python 通过只证明参数层。dump 对照 `tla_dist.get_nbi/put_nbi`、pe、事件与 UB，MMRS 应出现两处 MTE `sync_all`。再核设备 lowering 是否把 ADD 复位、保留了目标 rank 与动态行距。
- UDMA、RDMA 分别运行同目录 `test_remote_copy_udma.py`、`test_remote_copy_rdma.py`，先查适用拓扑。RDMA 未编入时追溯构建阶段的 SHMEM 配置文件和 `TLA_DIST_DSL_SHMEM_ROOT`。切换安装目录后核对实际导入位置、设备 bitcode、链接库和缓存，重编对应层。
- 通信独测过而融合失败时，先对照相同 dtype、padding、peer 和 QP，再查 workspace 地址、跨核信号和尾轮排空。前端交付保留 IR，真机交付还需逐 rank 对拍。
