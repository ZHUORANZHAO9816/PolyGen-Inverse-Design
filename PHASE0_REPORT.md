# Phase 0 验收记录

验收日期：2026-09-20。结论：**Gate 0 PASS**。

依据 `DEVELOPMENT_M2.md` 第 5、27–28 节，本次只完成 Phase 0，未进入 Phase 1。原始开发文档保持不变。

## 修改与新增内容

- `pyproject.toml`：Python 3.11、项目依赖、开发依赖和 src 包配置。
- `requirements-lock.txt`：本次实际安装的完整依赖版本，包括 pip 和 setuptools。
- `.gitignore`：忽略虚拟环境、缓存、后续数据和模型产物。
- `Makefile`：setup、check-device、test、phase0；完整 smoke 未实现时明确失败。
- `README.md`：安装、运行、版本复现和当前阶段说明。
- `src/polygen/__init__.py` 与各子包初始化文件：项目包及预留模块。
- `src/polygen/training/device.py`：MPS 优先选择、CPU 原因记录、依赖导入及张量检测。
- `scripts/check_device.py`：可独立运行的设备检查和 JSON 报告。
- `tests/conftest.py`、`tests/test_device.py`、`tests/test_rdkit.py`：环境及原生运行时测试。
- `configs/`、`data/{raw,processed,toy}/`、`external/`、`artifacts/`、`checkpoints/`、`results/{tables,figures,generations,experiments}/`：目录骨架和 `.gitkeep`。
- `artifacts/environment.json`：实际设备与全部直接依赖版本。
- `PHASE0_REPORT.md`：本次验收记录。

## 实际执行的主要命令

```bash
brew install python@3.11 libomp
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pip freeze --all --exclude-editable > requirements-lock.txt
make phase0
```

`make phase0` 顺序执行：

```bash
.venv/bin/python -m pip check
.venv/bin/python scripts/check_device.py
.venv/bin/python -m pytest -q
```

系统原有 Python 为 3.9.6，因此安装了 Homebrew Python 3.11.16；项目依赖全部位于 `.venv`。Homebrew 同时安装了 libomp/mpdecimal，并更新了其所需的 ca-certificates、OpenSSL 和 SQLite。没有更改系统 Python。

## 测试结果

| 项目 | 结果 |
| --- | --- |
| Python | 3.11.16，ARM64 |
| PyTorch | 2.14.0 |
| 依赖完整性 | No broken requirements found |
| 全部 10 个直接依赖导入 | 通过 |
| MPS built / available | True / True（沙箱外） |
| 张量运算 | MPS，1000×1000，float32，结果有限 |
| 实际反向传播 | 通过 |
| RDKit polymer 解析、描述符、Morgan 指纹 | 通过 |
| XGBoost 原生运行时实际拟合 | 通过 |
| pytest，沙箱内 CPU 路径 | 10 passed in 28.86s |
| pytest，沙箱外 MPS 路径 | 10 passed in 4.81s |

沙箱内最初得到 `MPS built=True, available=False`，CPU 回退原因已明确显示。获得执行许可后，在沙箱外重新运行完整 `make phase0`，确认真实 MPS 可用；最终 `artifacts/environment.json` 保存沙箱外检测结果。未启用 `PYTORCH_ENABLE_MPS_FALLBACK`。

## 后续阶段

下一阶段为 Phase 1：生成至少 500 行 toy data 并执行 Gate 1 验收。当前尚不能运行生成模型，也未达到文档中的 MVP 或 Research Version 标准。
