# Pre-commit Checks

[简体中文](../zh/pre-commit-guide.md)

[Documentation Home](../README_en.md) · [Check Configuration](../../.pre-commit-config.yaml)

Run these commands from the repository root. The first run downloads the check tools. Formatters may edit files, so review the changes before committing.

```bash
python3 -m pip install pre-commit
pre-commit install
pre-commit run --all-files
git diff --check
```

| Check | Purpose | Configuration |
| --- | --- | --- |
| Basic checks | Check line endings, end-of-file formatting, merge conflicts, private keys, large files, JSON, and YAML. | [pre-commit](../../.pre-commit-config.yaml) |
| Ruff and Bandit | Check Python style, formatting, and security. | [pyproject.toml](../../pre-commit/pyproject.toml) |
| typos | Check spelling in code and documentation. | [typos.toml](../../pre-commit/typos.toml) |
| clang-format | Format C and C++ source and header files. | [.clang-format](../../.clang-format) |
| OAT | Check open source compliance. | [oat-check](../../.pre-commit-config.yaml) |

If a tool edits files, inspect the changes with `git diff` and rerun the same checks.
