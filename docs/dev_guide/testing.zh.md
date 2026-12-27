---
description: 运行 QPhase 测试
---

# 运行 QPhase 测试

测试套件按五个 pytest marker 分层，声明在 `pyproject.toml` 中并由
`--strict-markers` 强制。目标是每个用例都明确自己所属的层，使"快闸门"与"全量"
从同一棵树上选取。

## Marker

| Marker | 含义 |
| :-- | :-- |
| `unit` | 快速、隔离：单个组件，不跑 scheduler。 |
| `integration` | 跨组件 / 跨插件行为：scheduler、engine、analyser 图。 |
| `e2e` | 完整 CLI / workflow 运行，含持久化的 Session 与 Job 目录。 |
| `gpu` | 需要 CUDA 设备（CuPy）；无设备时自动跳过。 |
| `slow` | 长耗时用例；快闸门中应排除。 |

两条规则保证分层一致：

- 未显式标注层 marker 的用例会被自动标为 `unit`
  （`tests/conftest.py::pytest_collection_modifyitems`）；只有真实 marker 有效，
  目录或模块名（如 `tests/qphase_sde/e2e/`）不是层声明。因此把文件标为
  `integration`/`e2e` 就等于把它移出快闸门。
- `gpu` 与 `slow` 与层正交：integration 文件里的 GPU 用例按用例标
  `@pytest.mark.gpu`（不是按文件），spawn 子进程的用例再叠加 `slow`。

## CUDA 门控

`tests/conftest.py::cuda_available()` 是全套件唯一的设备探测：它返回 CuPy 能否
访问至少一个 CUDA 设备。它有两处用途：

- `gpu` marker 门控：无设备时跳过所有带 `gpu` marker 的用例；
- 用例级 `@pytest.mark.skipif(not cuda_available(), ...)`，用于即便漏标 marker
  也需要设备的用例。

不要在测试模块里再写私有设备探测：从 `tests.conftest` 导入 `cuda_available`。

## 本地常用命令

```bash
pytest -m "unit and not gpu and not slow"         # 快闸门
pytest -m "integration and not gpu and not slow"  # integration 层
pytest -m "e2e and not gpu and not slow"          # CLI / workflow 运行
pytest -m "slow and not gpu"                      # 长耗时回归扫描
pytest -m "not gpu"                               # 所有可在 CPU 上跑的用例
pytest                                            # 全量
```

## GPU 测试

使用可访问 CUDA 设备的环境并安装默认开发依赖。仅供 CPU 使用的 `dev-cpu` 依赖组不包含 CuPy。

```bash
uv sync --locked
uv run --no-sync python -c "import cupy; assert cupy.cuda.runtime.getDeviceCount() > 0"
uv run --no-sync pytest -m gpu -ra
```

检查 pytest 摘要中的跳过项。设备不可用时，跳过的用例无法验证 GPU 实现。
