# 提交前检查

[English](../en/pre-commit-guide.md)

[文档首页](../README.md) · [检查配置](../../.pre-commit-config.yaml)

在仓库根目录执行以下命令。首次运行会下载检查工具。格式化工具可能改写文件，提交前请核对差异。

```bash
python3 -m pip install pre-commit
pre-commit install
pre-commit run --all-files
git diff --check
```

| 检查项 | 用途 | 配置 |
| --- | --- | --- |
| 基础检查 | 检查行尾、文件末尾、合并冲突、密钥、大文件、JSON 和 YAML。 | [pre-commit](../../.pre-commit-config.yaml) |
| Ruff、Bandit | 检查 Python 代码规范、格式和安全问题。 | [pyproject.toml](../../pre-commit/pyproject.toml) |
| typos | 检查代码及文档的拼写。 | [typos.toml](../../pre-commit/typos.toml) |
| clang-format | 格式化 C、C++ 源文件及头文件。 | [.clang-format](../../.clang-format) |
| OAT | 检查开源合规性。 | [oat-check](../../.pre-commit-config.yaml) |

检查工具自动修改文件后，先运行 `git diff` 确认修改，再执行相同的检查命令。
