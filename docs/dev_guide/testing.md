---
description: Running the QPhase test suite
---

# Running the QPhase test suite

The suite is partitioned by five pytest markers, declared in `pyproject.toml`
and enforced with `--strict-markers`. The goal is that every test states the
layer it belongs to, so a fast gate and a full sweep select from the same tree.

## Markers

| Marker | Meaning |
| :-- | :-- |
| `unit` | Fast, isolated tests: one component, no scheduler run. |
| `integration` | Cross-component / cross-plugin behaviour: scheduler, engines, analyser graphs. |
| `e2e` | Full CLI / workflow runs, including persisted Sessions and Job directories. |
| `gpu` | Requires a CUDA device (CuPy). Auto-skipped when no device is available. |
| `slow` | Long-running cases; deselect them for a fast gate. |

Two rules keep the grid consistent:

- Tests without any layer marker are marked `unit` automatically
  (`tests/conftest.py::pytest_collection_modifyitems`). Only real pytest
  markers count: a directory or module name such as `tests/qphase_sde/e2e/` is
  not a layer declaration. Explicitly marking a file `integration`/`e2e`
  therefore *removes* it from the fast gate.
- `gpu` and `slow` are orthogonal to the layer. A GPU case inside an
  integration file carries `@pytest.mark.gpu` per test, not per file, and a
  spawn-worker case adds `slow` on top.

## CUDA gating

`tests/conftest.py::cuda_available()` is the single device probe of the suite:
it returns whether CuPy can reach at least one CUDA device. It is used twice:

- the `gpu` marker gate skips every case carrying the `gpu` marker when no
  device exists;
- per-test `@pytest.mark.skipif(not cuda_available(), ...)` guards cases that
  need a device even when the marker is missing.

Never add a private device probe to a test module: import `cuda_available`
from `tests.conftest` instead.

## Local selection

```bash
pytest -m "unit and not gpu and not slow"         # fast gate
pytest -m "integration and not gpu and not slow"  # integration layer
pytest -m "e2e and not gpu and not slow"          # CLI / workflow runs
pytest -m "slow and not gpu"                      # long regression sweep
pytest -m "not gpu"                               # everything CPU-runnable
pytest                                            # the whole tree
```

## GPU tests

Use the default development dependencies with a CUDA-capable device.
The CPU-only `dev-cpu` dependency group omits CuPy.

```bash
uv sync --locked
uv run --no-sync python -c "import cupy; assert cupy.cuda.runtime.getDeviceCount() > 0"
uv run --no-sync pytest -m gpu -ra
```

Check the pytest summary for skipped cases. A run with no available
device cannot validate the GPU implementation.
