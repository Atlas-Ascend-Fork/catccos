# CATCCOS 通算融合算子开发

在 CATCCOS 仓库中调用 `$catccos-ops-dev`，或让助手读取 [开发入口](skills/catccos-ops-dev/SKILL.md)。在新算子的第一轮选择 **Ascend C/C++** 或 **Python CATLASS（tla_dist）**。选型、编译环境、case 和测试结果随算子记录。Skill 本身不依赖某台服务器的账号、路径或卡号。

| 示例请求 | 预期行为 |
|---|---|
| 帮我设计双卡 AllGather + Matmul，先对齐方案 | 先询问路线，给出逐 rank 公式、组件及同步设计，在设计阶段停下 |
| 用 Ascend C 开发 FP16 算子，做双卡正确性 | 复用仓内 kernel 或组件，从 C++ example 运行入口逐 rank 校验 |
| 用 Python CATLASS 写 Matmul + ReduceScatter，先验证 IR | 检查 Python CATLASS 能力和依赖，生成前端 IR，明确设备验证状态 |
| 对已有算子做性能优化 | 沿已有路线核对正确性证据、锁定等价基线，再做针对瓶颈的优化 |

[工作流与阶段目录](skills/README.md) 列出 Phase 1～6.5 的职责和入口。各目录中的 references/ 存放本阶段的操作手册，有工具的阶段另含 scripts/。使用多工具安装入口时可运行 `bash .agent/skills/init.sh --help`。
