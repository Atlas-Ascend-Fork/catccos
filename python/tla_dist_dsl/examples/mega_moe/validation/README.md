# MegaMoE 验证工具

`frontend.py` / `backend.py`：tensor适配、假参数、工作区初始化与结果校验。
`dispatch_reference.py` / `combine_reference.py` / `reference.py`：CPU数值参考。
`runner.py`：解析命令行参数，执行设备回归、离线 IR 导出或仅编译，由 `mega_moe.py` 按需调用。

运行参数可用 `python -m examples.mega_moe.mega_moe --help` 查看。
精度入口通过 `reference.make_inputs()` 按 DeepEP benchmark 的规则生成测试数据。
这些工具可以依赖生产算子；生产kernel模块不在导入时加载本包，且不依赖tests。
