"""M5 on a CUDA device: the fused path resumes at the batch level.

CuPy reports ``replay_only`` for its RNG state, so the planner refuses the
``time`` level for this backend (tested in ``test_time_resume.py``). What is
left — and what this module fixes on a real device — is the batch-level replay:
the interrupted trajectory batch is re-run from its committed boundary with the
same logical group streams, including a short tail group whose device slices are
not contiguous, and the published statistics come out bit-identical.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase_sde.engine import Engine, EngineConfig

from tests.conftest import cuda_available

from ..runtime.test_time_streaming_gpu import (  # noqa: F401 - reuse helpers
    _CountingCayley,
    _graph,
    _kerr_model,
    _moment_analyser,
)
from .test_time_resume import _fail_on_commit, _InjectedFailureError, _store

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)


def _run_gpu(
    store: Any,
    *,
    level: str,
    integrator: Any,
    n_traj: int = 16,
    rng_group_size: int = 16,
    steps: int = 8,
    trajectory_batching: str = "auto",
    trajectory_batch_size: int | None = None,
) -> Any:
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=steps * 0.01,
            dt=0.01,
            n_traj=n_traj,
            seed=91,
            ic=[["1.0+0.0j", "0.2+0.0j"]],
            rng_group_size=rng_group_size,
            trajectory_output=None,
            time_streaming="required",
            trajectory_batching=trajectory_batching,
            trajectory_batch_size=trajectory_batch_size,
            checkpoint={"level": level},
        ),
        plugins={
            "backend": CuPyBackend(),
            "model": _kerr_model(),
            "integrator": integrator,
            "analyser": {"moments": _moment_analyser()},
        },
        product_graph=_graph(),
    )
    context = SimpleNamespace(
        parameter_grid=None,
        product_graph=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
        checkpoints=store,
    )
    return engine.run(context=context)


def _leaves(bundle: Any) -> dict[str, np.ndarray]:
    product = bundle.products["moments"]
    return {
        variable.name: np.asarray(product.handle(variable.name).materialize())
        for variable in product.variables
    }


def _tmpdir() -> str:
    import tempfile

    return tempfile.mkdtemp(prefix="qphase-m5-gpu-")


@requires_cuda
def test_a_cupy_job_replays_the_interrupted_batch_exactly(monkeypatch):
    """Batch-level replay of a fused device run reproduces every statistic."""
    options = dict(
        n_traj=24,
        rng_group_size=16,  # short tail group of 8: non-contiguous slices
        trajectory_batching="required",
        trajectory_batch_size=16,
        integrator=_CountingCayley(chunk_steps=4),
    )
    integrator = options["integrator"]
    baseline = _run_gpu(_store(Path(_tmpdir())), level="batch", **options)
    plan = baseline.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["trajectory_batch_count"] == 2
    # The fused chunk kernel really ran the streamed batches: two batches of
    # eight steps in chunks of four steps each.
    assert integrator.chunk_calls == 4
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run_gpu(store, level="batch", **options)
    committed = store.load_latest()
    assert committed["sde.cursor"]["completed"]["units"] == 1
    assert committed["sde.time"] == {}
    resumed = _run_gpu(store, level="batch", **options)
    left = _leaves(baseline)
    right = _leaves(resumed)
    assert sorted(left) == sorted(right)
    for name, values in left.items():
        np.testing.assert_array_equal(
            values, right[name], err_msg=f"device product variable {name!r}"
        )
    assert int(resumed.products["moments"].handle("n_traj").materialize()) == 24
