"""M10b B3: a failed CUDA synchronization is an error, not a silent return.

The CUDA API is asynchronous: a launch or a computation reports its failure at
the next synchronization. ``synchronize_current_stream`` stands at exactly that
point, at the batch boundary where the model kernels drop their cached buffers,
so swallowing its exception there let a failing batch release the buffers the
failing kernel was still reading and be reported as finished.

These cases fix the three properties of the boundary:

* the helper is a no-op only when this process has no CuPy runtime with a
  device, and a real synchronization failure propagates;
* the batch cleanup releases the consumer states whatever the provider release
  does, and the failure reaches the caller: the job fails, and no checkpoint is
  committed for the batch whose cleanup failed;
* when the run body already raised, the synchronization failure that follows
  keeps the original exception as its context instead of hiding it.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from qphase.core.project import ProjectContext
from qphase.core.registry import discovery
from qphase.core.scheduler import Scheduler
from qphase.core.system_config import SystemConfig
from qphase.core.workflow import load_workflow
from qphase_sde.runtime import streaming as streaming_module

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)


class _InjectedSyncError(RuntimeError):
    """Failure injected at the model kernels' synchronization point."""


class _InjectedBodyError(RuntimeError):
    """Failure injected into the run body itself."""


_WORKFLOW = """
schema: qphase.workflow/2
id: m10b_cleanup
title: M10b batch cleanup
jobs:
- name: m10b_cleanup
  save: true
  scan:
    axes:
      omega_a:
        target: model.vdp_2mode.omega_a
        values: [0.05, 0.1]
  engine:
    sde:
      t0: 0.0
      t1: 12.0
      dt: 0.1
      n_traj: 8
      seed: 42
      ic: [["1.0+0.0j", "0.0+0.0j"]]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      trajectory_batch_size: 4
      rng_group_size: 4
      checkpoint:
        level: batch
  backend:
    cupy:
      float_dtype: float64
  integrator:
    srk:
      method: heun
  model:
    vdp_2mode:
      omega_a: 0.05
      omega_b: 0.0
      gamma_a: 2.0
      gamma_b: 1.0
      Gamma: 0.00001
      g: 0.5
  analyser:
    moment_statistics:
      modes: [0, 1]
      time_blocks: 2
      min_block_samples: 2
"""


def _patch_kernel_sync(monkeypatch: pytest.MonkeyPatch, failure: Any) -> list[str]:
    """Replace the CUDA synchronization of every model kernel module."""
    package = importlib.import_module("models.kernels.cayley_maruyama")
    patched: list[str] = []
    for info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        if hasattr(module, "_synchronize_current_stream"):
            monkeypatch.setattr(module, "_synchronize_current_stream", failure)
            patched.append(module.__name__)
    assert patched, "no model kernel module exposes the synchronization helper"
    return patched


def _project(root: Path) -> tuple[ProjectContext, Any]:
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="M10b batch cleanup")
    path = project.workflow_root / "m10b_cleanup.yaml"
    path.write_text(_WORKFLOW, encoding="utf-8")
    return project, load_workflow(path)


@dataclass
class _JobRun:
    results: list[Any]
    session_dir: Path
    job_dir: Path

    @property
    def succeeded(self) -> bool:
        return bool(self.results and self.results[0].success)


def _run_job(project: ProjectContext, workflow: Any) -> _JobRun:
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    scheduler = Scheduler(system_config=config, project=project)
    results = scheduler.run(workflow)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    return _JobRun(
        results=results,
        session_dir=session_dir,
        job_dir=session_dir / "m10b_cleanup",
    )


# ---------------------------------------------------------------------------
# the helper itself
# ---------------------------------------------------------------------------


def test_the_synchronization_helper_skips_a_process_without_a_device(
    monkeypatch: pytest.MonkeyPatch,
):
    """Nothing was queued without a device, so nothing is synchronized."""
    cupy = pytest.importorskip("cupy")
    from models.kernels import cupy_utils

    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", lambda: 0)

    def forbidden() -> Any:
        raise AssertionError("a process without a device must not synchronize")

    monkeypatch.setattr(cupy.cuda, "get_current_stream", forbidden)
    cupy_utils.synchronize_current_stream()


def test_the_synchronization_helper_propagates_a_device_query_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """Without a fact about queued work a failed query is never a silent return.

    ``getDeviceCount`` failing cannot prove that no device work was queued, so
    swallowing it would let a failing batch release its buffers and be reported
    as finished.
    """
    cupy = pytest.importorskip("cupy")
    from models.kernels import cupy_utils

    def failing_count() -> Any:
        raise _InjectedSyncError("injected device query failure")

    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", failing_count)

    def forbidden() -> Any:
        raise AssertionError("a failed query must not synchronize")

    monkeypatch.setattr(cupy.cuda, "get_current_stream", forbidden)
    with pytest.raises(_InjectedSyncError, match="injected device query"):
        cupy_utils.synchronize_current_stream()


def test_the_synchronization_helper_trusts_a_caller_with_no_device_work(
    monkeypatch: pytest.MonkeyPatch,
):
    """A caller that proved it queued nothing neither queries nor synchronizes."""
    cupy = pytest.importorskip("cupy")
    from models.kernels import cupy_utils

    def forbidden_query() -> Any:
        raise AssertionError("a CPU-only path must not query a device")

    def forbidden_sync() -> Any:
        raise AssertionError("a CPU-only path must not synchronize")

    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", forbidden_query)
    monkeypatch.setattr(cupy.cuda, "get_current_stream", forbidden_sync)
    cupy_utils.synchronize_current_stream(device_active=False)


@requires_cuda
def test_the_synchronization_helper_propagates_a_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """A real synchronization failure is reported, never swallowed."""
    cupy = pytest.importorskip("cupy")
    from models.kernels import cupy_utils

    class _FailingStream:
        def synchronize(self) -> None:
            raise _InjectedSyncError("injected cuda synchronization failure")

    monkeypatch.setattr(cupy.cuda, "get_current_stream", lambda: _FailingStream())
    with pytest.raises(_InjectedSyncError, match="injected cuda"):
        cupy_utils.synchronize_current_stream()


@requires_cuda
def test_a_provider_cleans_up_from_its_own_device_work_fact(
    monkeypatch: pytest.MonkeyPatch,
):
    """The cleanup branch follows the provider's own queued device work.

    A provider that holds cached device buffers proved it queued work, so its
    cleanup synchronizes without consulting a device count; a provider whose
    caches are empty proved it queued nothing, so its cleanup neither queries
    nor synchronizes — a CPU-only run never touches the CUDA runtime.
    """
    cupy = pytest.importorskip("cupy")
    from models.kernels.cayley_maruyama import vdp_2mode

    def forbidden_query() -> Any:
        raise AssertionError("the cleanup branch must not query a device count")

    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", forbidden_query)

    class _FailingStream:
        def synchronize(self) -> None:
            raise _InjectedSyncError("injected cuda synchronization failure")

    vdp_2mode._BUFFER_CACHE.clear()
    vdp_2mode._BUFFER_KEYS.clear()
    vdp_2mode._CHUNK_BUFFER_CACHE.clear()
    vdp_2mode._CHUNK_BUFFER_KEYS.clear()
    # No queued work: no query and no synchronization.
    monkeypatch.setattr(cupy.cuda, "get_current_stream", forbidden_query)
    vdp_2mode.VDP2ModeCayleyCuPyKernel().release_device_buffers()
    # Queued work (its cached device buffer): the synchronization runs and a
    # real failure propagates.
    vdp_2mode._BUFFER_CACHE[(2, cupy.complex128)] = cupy.zeros(
        (2, 2), dtype=cupy.complex128
    )
    vdp_2mode._BUFFER_KEYS.append((2, cupy.complex128))
    monkeypatch.setattr(cupy.cuda, "get_current_stream", lambda: _FailingStream())
    with pytest.raises(_InjectedSyncError, match="injected cuda"):
        vdp_2mode.VDP2ModeCayleyCuPyKernel().release_device_buffers()
    # A failed synchronization keeps the buffers: a failing kernel may still be
    # reading them, and the job has failed rather than completed the batch.
    assert vdp_2mode._BUFFER_CACHE
    vdp_2mode._BUFFER_CACHE.clear()
    vdp_2mode._BUFFER_KEYS.clear()


# ---------------------------------------------------------------------------
# the batch boundary
# ---------------------------------------------------------------------------


def _generations(job_dir: Path) -> int:
    """How many checkpoint generations this job committed."""
    import json

    manifest = job_dir / ".checkpoints" / "checkpoint_manifest.json"
    if not manifest.exists():
        return 0
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["latest_generation"] == len(payload["generations"])
    return int(payload["latest_generation"])


@requires_cuda
def test_a_sync_failure_fails_the_batch_and_commits_nothing_further(
    tmp_path, monkeypatch
):
    """The second batch fails in its cleanup: it commits no checkpoint."""
    from models.kernels import cupy_utils

    control_project, control_workflow = _project(tmp_path / "control")
    control = _run_job(control_project, control_workflow)
    assert control.succeeded, control.results
    committed_batches = _generations(control.job_dir)
    assert committed_batches == 2

    project, workflow = _project(tmp_path / "injected")
    calls = {"scheduled": 0, "released": 0, "sync": 0}
    original_init = streaming_module.TimeConsumerSchedule.__init__
    original_release = streaming_module.TimeConsumerSchedule.release
    original_sync = cupy_utils.synchronize_current_stream

    def schedule_init(self: Any, *args: Any, **kwargs: Any) -> None:
        calls["scheduled"] += 1
        original_init(self, *args, **kwargs)

    def release(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["released"] += 1
        return original_release(self, *args, **kwargs)

    def failing_sync(*, device_active: Any = None) -> None:
        del device_active
        calls["sync"] += 1
        if calls["sync"] > 1:
            raise _InjectedSyncError("injected cuda synchronization failure")
        original_sync()

    monkeypatch.setattr(
        streaming_module.TimeConsumerSchedule, "__init__", schedule_init
    )
    monkeypatch.setattr(streaming_module.TimeConsumerSchedule, "release", release)
    _patch_kernel_sync(monkeypatch, failing_sync)

    failed = _run_job(project, workflow)
    assert not failed.succeeded
    assert failed.results[0].status == "failed"
    # The failing batch's cleanup released its consumer states anyway.
    assert calls["sync"] == 2
    assert calls["scheduled"] == 2
    assert calls["released"] == calls["scheduled"]
    # The batch was not reported as finished and committed no generation, and
    # the run stopped there instead of scheduling a third batch.
    assert not (failed.job_dir / "products.json").exists()
    assert _generations(failed.job_dir) == committed_batches - 1


@requires_cuda
def test_a_sync_failure_keeps_the_body_exception_as_its_context(
    tmp_path, monkeypatch
):
    """The cleanup failure chains to the exception that was already in flight.

    A run that already failed keeps its own failure: the synchronization error
    raised while it is unwinding names it as its context, so the report holds
    both the reason the batch failed and the reason its cleanup failed.
    """
    import json

    project, workflow = _project(tmp_path)

    def failing_finalize(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise _InjectedBodyError("injected failure in the run body")

    def failing_sync(*, device_active: Any = None) -> None:
        del device_active
        raise _InjectedSyncError("injected cuda synchronization failure")

    monkeypatch.setattr(
        streaming_module.TimeConsumerSchedule, "finalize", failing_finalize
    )
    _patch_kernel_sync(monkeypatch, failing_sync)
    failed = _run_job(project, workflow)
    assert not failed.succeeded
    report = json.loads(
        (failed.job_dir / "error_report.json").read_text(encoding="utf-8")
    )
    chain = [entry["message"] for entry in report["cause_chain"]]
    assert chain == [
        "injected cuda synchronization failure",
        "injected failure in the run body",
    ]
    assert "During handling of the above exception" in report["traceback"]
