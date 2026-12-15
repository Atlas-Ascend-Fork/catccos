# MegaMoE 功能回归工具

本包提供命令行入口，负责构造输入、用独立的 CPU 参考计算各阶段与最终输出、校验设备结果。
编译、对称工作区、权重打包和启动在 [`../host/`](../host/)。

| 文件 | 职责 |
| --- | --- |
| `runner.py` | 实现设备功能回归、启动冒烟、性能测试和离线 IR 导出的命令行入口，由 `mega_moe.py` 的 `__main__` 块调用 |
| `reference.py` | `make_inputs` 按 DeepEP MegaMoE benchmark 的规则生成输入与权重，`reference_all` 编排完整的 CPU 参考 |
| `dispatch_reference.py` | 前半段 CPU 参考：Pack、Route、Count/Prefix、Dispatch、GMM1、SwiGLU |
| `combine_reference.py` | 后半段 CPU 参考：MX 量化、GMM2、Combine、Unpermute |
| `checks.py` | 比较设备结果与 `runner.py` 准备的预期值，检查输入、哨兵和端到端精度 |

## 校验内容

每次 launch 之后：

1. 分别将 Pack、Route、Count/Prefix、Dispatch 和 GMM1 与完整 CPU 参考比较。SwiGLU 使用设备的 `gate_up` 单独重算。
2. 共享专家的输出与用原始平面 FP8 权重独立计算的结果比较。
3. 用设备激活计算量化、GMM2 和 Combine 的参考值，先逐位检查 MXFP8 量化结果，再按容差比较 GMM2 输出。
4. Combine 输出按容差与 CPU 回传参考比较，再与设备 GMM2 输出重建的接收区逐位比较。裁剪掉的槽保持零，额外三行保留哨兵。
5. 用设备实际收到的 `expanded` 和启用时的本地共享专家结果单独重算 Unpermute，逐位检查 BF16 输出及其哨兵。
6. 最终输出对全部有效 token 使用 DeepEP MegaMoE `golden.compare` 的混合误差规则：所有值必须有限，
   混合误差大于 0.01 的元素占比最多为 5%，单元素混合误差上限为 0.1。

路由投影按专家解码权重，跳过无有效行的专家。所有投影都将 E8M0 的编码 `255` 解码为 NaN。
Combine 回传与 Unpermute 的逐位检查会区分正零和负零。多卡校验会在报错前汇总各 rank 的阶段错误。

launch 之前，就绪计数和可能被裁剪的槽会写入哨兵（`host.workspace.poison_sentinels`），用来发现 kernel 对未写区域的意外依赖。

## 运行

运行参数可用 `python -m examples.mega_moe.mega_moe --help` 查看，示例见[上级目录的 README](../README.md#使用示例)。

- 默认（功能回归）：使用 `debug_intermediates=True` 的布局导出 BF16 中间结果，每次迭代生成全部 rank 的输入并在 CPU 上计算参考。
- `--skip-golden`：只做启动冒烟，使用生产布局，只生成本卡的输入。
- `--iters N`：性能测试，计时方法在 `host/benchmark.py`。

依赖方向是 `validation` → `host` → kernel 模块。`host` 包和 kernel 模块不在导入时加载本包，也不依赖 `tests`。
