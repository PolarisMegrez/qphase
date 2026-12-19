"""M12 §7.1: runtime, recovery and cache rows of the acceptance matrix.

These cases close the runtime rows of the M12 matrix that the M9–M11 suites did
not pin down on their own, on a real CUDA device and through the real scheduler
or engine:

* a compile failure at preparation time is *refused* before the first sample —
  the plan was sized for the generated kernel, so the run does not silently
  degrade to the generic fold;
* the compiled-kernel cache holds one entry per reduction definition and none
  per parameter point, and a changed coefficient or a reordered term list is a
  different definition;
* a cancellation raised between deliveries publishes nothing and the resumed
  job publishes exactly the uninterrupted leaves;
* a failure of the first, a middle and the last work-unit commit all resume to
  the uninterrupted leaves bit for bit;
* a job without an explicit seed resumes its own recorded stream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from qphase.core.checkpoint import CheckpointTransaction
from qphase.core.execution import CancellationController, CancellationToken
from qphase.core.project import ProjectContext
from qphase.core.registry import discovery
from qphase.core.scheduler import Scheduler
from qphase.core.system_config import SystemConfig
from qphase.core.workflow import load_workflow
from qphase.data import load_products
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.streaming import TimeStreamingInputSchema
from qphase_sde.numerics import reduction_cuda
from qphase_sde.numerics.reduction_cuda import (
    prepare_fused_reduction,
    reduction_kernel_cache_info,
    reduction_launch_counts,
    reset_reduction_kernel_cache,
    reset_reduction_launch_counts,
)
from qphase_sde.runtime.streaming import (
    forced_batched_delivery,
    reset_batched_dispatch_counts,
)

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)


class _InjectedFailureError(RuntimeError):
    """Failure raised at a chosen point of a real job."""


# ---------------------------------------------------------------------------
# a streamed vdp job: two modes, two physical batches, both plugins
# ---------------------------------------------------------------------------


def _workflow(
    *,
    n_traj: int = 8,
    values: tuple[float, ...] = (0.05, 0.1),
    batch: int = 4,
    group: int = 4,
    seed: int | None = 42,
) -> dict[str, Any]:
    sde: dict[str, Any] = {
        "t0": 0.0,
        "t1": 12.0,
        "dt": 0.1,
        "n_traj": int(n_traj),
        "seed": seed,
        "ic": [["1.0+0.0j", "0.0+0.0j"]],
        "adaptive": False,
        "analysis_stride": 1,
        "trajectory_output": None,
        "time_streaming": "required",
        "trajectory_batching": "required",
        "trajectory_batch_size": int(batch),
        "rng_group_size": int(group),
        "checkpoint": {"level": "batch"},
    }
    return {
        "schema": "qphase.workflow/2",
        "id": "m12_runtime_matrix",
        "title": "M12 runtime matrix",
        "jobs": [
            {
                "name": "m12_runtime_matrix",
                "save": True,
                "scan": {
                    "axes": {
                        "omega_a": {
                            "target": "model.vdp_2mode.omega_a",
                            "values": [float(value) for value in values],
                        }
                    }
                },
                "engine": {"sde": sde},
                "backend": {"cupy": {"float_dtype": "float64"}},
                "integrator": {"srk": {"method": "heun"}},
                "model": {
                    "vdp_2mode": {
                        "omega_a": 0.05,
                        "omega_b": 0.0,
                        "gamma_a": 2.0,
                        "gamma_b": 1.0,
                        "Gamma": 0.00001,
                        "g": 0.5,
                    }
                },
                "analyser": {
                    "moment_statistics": {
                        "modes": [0, 1],
                        "time_blocks": 2,
                        "min_block_samples": 2,
                    },
                    "trajectory_statistics": {
                        "time_blocks": 2,
                        "observables": {
                            "left_0_real": [
                                {
                                    "factors": [
                                        {"mode": 0, "conjugate": True},
                                        {"mode": 1, "lag": 1},
                                    ],
                                    "scale": 1.0,
                                    "part": "real",
                                }
                            ],
                            "left_0_imag": [
                                {
                                    "factors": [
                                        {"mode": 0, "conjugate": True},
                                        {"mode": 1, "lag": 1},
                                    ],
                                    "scale": 1.0,
                                    "part": "imag",
                                }
                            ],
                        },
                    },
                },
            }
        ],
    }


def _project(root: Path, workflow: dict[str, Any]) -> tuple[ProjectContext, Any]:
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="M12 runtime matrix")
    path = project.workflow_root / "m12_runtime_matrix.yaml"
    path.write_text(yaml.safe_dump(workflow, sort_keys=False), encoding="utf-8")
    return project, load_workflow(path)


def _system_config() -> SystemConfig:
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    return config


def _run_job(
    project: ProjectContext,
    workflow: Any,
    *,
    resume_from: Path | None = None,
    controller: Any | None = None,
) -> tuple[list[Any], Path]:
    scheduler = Scheduler(
        system_config=_system_config(), project=project, cancellation=controller
    )
    with forced_batched_delivery("tile"):
        results = scheduler.run(workflow, resume_from=resume_from)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    return results, session_dir


def _store(job_dir: Path) -> Any:
    """Open a store over the job's checkpoint directory and its fingerprint."""
    from qphase.core.checkpoint import CheckpointStore
    from qphase.core.system_config import CheckpointConfig

    manifest = job_dir / ".checkpoints" / "checkpoint_manifest.json"
    if not manifest.exists():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    configuration = CheckpointConfig(
        enabled=True, keep_on_success=True, retain_generations=2
    )
    return CheckpointStore(job_dir, configuration, payload["fingerprint"])


def _generations(job_dir: Path) -> int:
    store = _store(job_dir)
    if store is None:
        return 0
    latest = store.load_latest()
    if latest is None:
        return 0
    return len(latest.manifest.generations)


def _leaves(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            variable.name: np.asarray(product.handle(variable.name).materialize())
            for variable in product.variables
        }
        for name, product in load_products(directory).items()
    }


def _assert_same_leaves(
    left: dict[str, dict[str, np.ndarray]],
    right: dict[str, dict[str, np.ndarray]],
):
    assert (
        sorted(left)
        == sorted(right)
        == [
            "moment_statistics",
            "trajectory_statistics",
        ]
    )
    compared = 0
    for product in left:
        assert sorted(left[product]) == sorted(right[product])
        for variable, values in left[product].items():
            np.testing.assert_array_equal(
                values,
                right[product][variable],
                err_msg=f"published leaf {product!r}.{variable!r}",
            )
            compared += 1
    assert compared >= 20


# ---------------------------------------------------------------------------
# a preparation-time compile failure is refused, never degraded
# ---------------------------------------------------------------------------


def _moment_analyser(modes=(0, 1)) -> MomentStatisticsAnalyser:
    return MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=list(modes), time_blocks=2, min_block_samples=2)
    )


def _schema(modes=(0, 1), samples=257, n_traj=8) -> TimeStreamingInputSchema:
    return TimeStreamingInputSchema(
        label="analyser.moments",
        modes=tuple(modes),
        channels=len(modes),
        dtype="complex128",
        n_traj=int(n_traj),
        dt=0.01,
        planned_samples=int(samples),
    )


@requires_cuda
def test_a_preparation_compile_failure_refuses_the_run_before_the_first_sample(
    tmp_path, monkeypatch
):
    from qphase.backend.cupy_backend import CuPyBackend
    from qphase_sde.analyser.reduction_execution import prepare_reduction

    analyser = _moment_analyser()
    spec = analyser.reduction_spec(_schema())
    backend = CuPyBackend()

    def failing_compile(**_: Any) -> Any:
        raise RuntimeError("injected kernel build failure")

    monkeypatch.setattr(reduction_cuda, "_compile", failing_compile)
    reset_reduction_launch_counts()
    # The failure is named with the plan that was sized for the kernel and the
    # remedy: replan, do not silently fold with the generic path.
    with pytest.raises(RuntimeError, match="replan before falling back"):
        prepare_reduction(spec, backend=backend)
    assert reduction_launch_counts() == {}

    # The same failure inside a real streamed job fails the job at preparation
    # instead of publishing a product folded by the other implementation.
    project, workflow = _project(tmp_path / "compile_failure", _workflow())
    reset_batched_dispatch_counts()
    results, session_dir = _run_job(project, workflow)
    assert not results[0].success
    assert results[0].status == "failed"
    assert reduction_launch_counts() == {}
    assert _generations(session_dir / "m12_runtime_matrix") == 0
    assert not (session_dir / "m12_runtime_matrix" / "artifact_manifest.json").exists()


@requires_cuda
def test_the_kernel_cache_holds_one_entry_per_definition_and_none_per_point():
    from qphase.backend.cupy_backend import CuPyBackend

    backend = CuPyBackend()
    reset_reduction_kernel_cache()
    assert reduction_kernel_cache_info()["entries"] == 0
    analyser = _moment_analyser()
    spec = analyser.reduction_spec(_schema(samples=257, n_traj=8))
    reduction, reason = prepare_fused_reduction(spec, backend=backend)
    assert reduction is not None, reason
    assert reduction_kernel_cache_info()["entries"] == 1
    # A second parameter point (another length and trajectory count) compiles
    # nothing: the description is the same structure, the cache key ignores it.
    other_point = analyser.reduction_spec(_schema(samples=4096, n_traj=64))
    assert other_point.execution.code_key == spec.execution.code_key
    again, reason = prepare_fused_reduction(other_point, backend=backend)
    assert again is not None, reason
    assert reduction_kernel_cache_info()["entries"] == 1

    # A changed definition is a different kernel: another mode count, another
    # ordered factor sequence and another coefficient each add their own entry.
    bigger = _moment_analyser(modes=(0, 1, 2)).reduction_spec(_schema(modes=(0, 1, 2)))
    prepare_fused_reduction(bigger, backend=backend)
    assert reduction_kernel_cache_info()["entries"] == 2

    readout = {
        "left": [
            {
                "factors": [{"mode": 0, "conjugate": True}, {"mode": 1, "lag": 1}],
                "scale": 1.0,
                "part": "real",
            }
        ]
    }
    statistics = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=readout, time_blocks=2)
    )
    base_spec = statistics.reduction_spec(_schema(modes=(0, 1), samples=257))
    prepare_fused_reduction(base_spec, backend=backend)
    assert reduction_kernel_cache_info()["entries"] == 3
    expected = 3
    for variant in (
        {
            "left": [
                {
                    "factors": [
                        {"mode": 0, "conjugate": True},
                        {"mode": 1, "lag": 1},
                    ],
                    "scale": 2.0,
                    "part": "real",
                }
            ]
        },
        {
            "left": [
                {
                    "factors": [
                        {"mode": 1, "lag": 1},
                        {"mode": 0, "conjugate": True},
                    ],
                    "scale": 1.0,
                    "part": "real",
                }
            ]
        },
    ):
        changed = TrajectoryStatisticsAnalyser(
            StatisticsConfig(observables=variant, time_blocks=2)
        ).reduction_spec(_schema(modes=(0, 1), samples=257))
        assert changed.execution.code_key != base_spec.execution.code_key
        prepare_fused_reduction(changed, backend=backend)
        expected += 1
        assert reduction_kernel_cache_info()["entries"] == expected
        prepare_fused_reduction(changed, backend=backend)
        assert reduction_kernel_cache_info()["entries"] == expected
    info = reduction_kernel_cache_info()
    assert info["entries"] <= info["limit"]
    reset_reduction_kernel_cache()


# ---------------------------------------------------------------------------
# cancellation and resume
# ---------------------------------------------------------------------------


class _CancelAfter(CancellationToken):
    """Cancel the job after ``after`` cooperative checks."""

    def __init__(self, parent: CancellationToken, after: int) -> None:
        super().__init__(parent=parent)
        self._after = int(after)
        self.checks = 0

    def raise_if_cancelled(self) -> None:
        self.checks += 1
        if self.checks >= self._after:
            self.cancel()
        super().raise_if_cancelled()


class _TimedController(CancellationController):
    """Cancellation controller whose job token cancels after N checks."""

    def __init__(self, after: int) -> None:
        super().__init__()
        self._after = int(after)
        self.token: _CancelAfter | None = None

    def token_for(self, job_name: str) -> Any:
        if self.token is None:
            self.token = _CancelAfter(
                CancellationToken(parent=self.execution), self._after
            )
        return self.token


@requires_cuda
def test_a_cancelled_job_publishes_nothing_and_resumes_to_the_same_leaves(tmp_path):
    project, workflow = _project(tmp_path / "reference", _workflow())
    reset_batched_dispatch_counts()
    reference_results, reference_session = _run_job(project, workflow)
    assert reference_results[0].success, reference_results
    reference_leaves = _leaves(reference_session / "m12_runtime_matrix")

    project, workflow = _project(tmp_path / "cancelled", _workflow())
    controller = _TimedController(after=4)
    results, session_dir = _run_job(project, workflow, controller=controller)
    assert not results[0].success
    assert controller.token is not None and controller.token.checks >= 4
    assert not (session_dir / "m12_runtime_matrix" / "artifact_manifest.json").exists()

    resumed_results, resumed_session = _run_job(
        project, workflow, resume_from=session_dir
    )
    assert resumed_results[0].success, resumed_results
    assert resumed_session == session_dir
    _assert_same_leaves(
        reference_leaves, _leaves(resumed_session / "m12_runtime_matrix")
    )


@requires_cuda
@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_a_failure_in_the_first_middle_and_last_unit_commit_resumes_exactly(
    tmp_path, monkeypatch, fail_at
):
    workflow_document = _workflow(n_traj=12, batch=4)
    project, workflow = _project(tmp_path / f"reference_{fail_at}", workflow_document)
    reference_results, reference_session = _run_job(project, workflow)
    assert reference_results[0].success, reference_results
    reference_leaves = _leaves(reference_session / "m12_runtime_matrix")

    project, workflow = _project(tmp_path / f"failed_{fail_at}", workflow_document)
    real_commit = CheckpointTransaction.commit
    calls = {"n": 0}

    def failing_commit(self: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise _InjectedFailureError(
                f"injected failure before unit commit {fail_at}"
            )
        return real_commit(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", failing_commit)
    failed_results, failed_session = _run_job(project, workflow)
    monkeypatch.setattr(CheckpointTransaction, "commit", real_commit)
    assert not failed_results[0].success
    assert calls["n"] == fail_at
    assert not (
        failed_session / "m12_runtime_matrix" / "artifact_manifest.json"
    ).exists()

    resumed_results, resumed_session = _run_job(
        project, workflow, resume_from=failed_session
    )
    assert resumed_results[0].success, resumed_results
    _assert_same_leaves(
        reference_leaves, _leaves(resumed_session / "m12_runtime_matrix")
    )


@requires_cuda
def test_a_job_without_an_explicit_seed_resumes_its_own_recorded_stream(
    tmp_path, monkeypatch
):
    """A seedless job draws a seed, records it, and resumes that very seed."""
    workflow_document = _workflow(n_traj=8, batch=4, seed=None)
    project, workflow = _project(tmp_path / "seedless_failed", workflow_document)
    real_commit = CheckpointTransaction.commit
    calls = {"n": 0}

    def failing_commit(self: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 1:
            raise _InjectedFailureError("injected failure before the second commit")
        return real_commit(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", failing_commit)
    failed_results, failed_session = _run_job(project, workflow)
    monkeypatch.setattr(CheckpointTransaction, "commit", real_commit)
    assert not failed_results[0].success

    job_dir = failed_session / "m12_runtime_matrix"
    latest = _store(job_dir).load_latest()
    assert latest is not None
    recorded = int(latest["sde.meta"]["rng"]["master_seed"])
    assert recorded > 0
    assert _generations(job_dir) >= 1

    resumed_results, resumed_session = _run_job(
        project, workflow, resume_from=failed_session
    )
    assert resumed_results[0].success, resumed_results
    resumed_leaves = _leaves(resumed_session / "m12_runtime_matrix")

    # The same job run from scratch with the recorded seed is the reference:
    # a fresh seedless launch would draw another seed and could not be compared.
    reference_document = _workflow(n_traj=8, batch=4, seed=recorded)
    reference_project, reference_workflow = _project(
        tmp_path / "seedless_reference", reference_document
    )
    reference_results, reference_session = _run_job(
        reference_project, reference_workflow
    )
    assert reference_results[0].success, reference_results
    _assert_same_leaves(
        _leaves(reference_session / "m12_runtime_matrix"), resumed_leaves
    )
