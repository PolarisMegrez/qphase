"""M10a P1-5: a real streamed CuPy job resumes through the **batched** entries.

The M8 resume evidence (44 leaves) was produced before the batched tile entry
existed, and the M10 A5 case restored a *synthetic* schedule rather than a job.
These cases fix the missing combination on a CUDA device, through the real
scheduler and the real checkpoint store:

* two scan points advance together (one tile of two points),
* the trajectory count splits into two physical batches,
* both production statistics plugins are enabled,
* the integrated trace confirms that **both batched entries really ran**,
* the first committed generation is interrupted and the job is restarted from
  the same session,
* every published leaf of the resumed publication equals the uninterrupted one
  bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qphase.core.checkpoint import CheckpointTransaction
from qphase.core.project import ProjectContext
from qphase.core.registry import discovery
from qphase.core.scheduler import Scheduler
from qphase.core.system_config import SystemConfig
from qphase.core.workflow import load_workflow
from qphase.data import load_products
from qphase_sde.runtime.streaming import (
    batched_dispatch_counts,
    forced_batched_delivery,
    reset_batched_dispatch_counts,
)

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

_WORKFLOW = """
schema: qphase.workflow/2
id: m10a_tile_resume
title: M10a tile resume
jobs:
- name: m10a_tile_resume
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
    trajectory_statistics:
      time_blocks: 2
      observables:
        left_0_real:
        - factors:
          - mode: 0
            conjugate: true
          - mode: 1
            lag: 1
          scale: 1.0
          part: real
        left_0_imag:
        - factors:
          - mode: 0
            conjugate: true
          - mode: 1
            lag: 1
          scale: 1.0
          part: imag
"""


class _InjectedFailureError(RuntimeError):
    """Failure raised at a chosen point of a real job."""


@dataclass
class _JobRun:
    """One scheduler run of the workflow and where it left its files."""

    results: list[Any]
    session_dir: Path
    job_dir: Path

    @property
    def succeeded(self) -> bool:
        return bool(self.results and self.results[0].success)


def _project(root: Path) -> tuple[ProjectContext, Any]:
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="M10a tile resume")
    path = project.workflow_root / "m10a_tile_resume.yaml"
    path.write_text(_WORKFLOW, encoding="utf-8")
    return project, load_workflow(path)


def _system_config() -> SystemConfig:
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    return config


def _run_job(
    project: ProjectContext, workflow: Any, *, resume_from: Path | None = None
) -> _JobRun:
    scheduler = Scheduler(system_config=_system_config(), project=project)
    with forced_batched_delivery("tile"):
        results = scheduler.run(workflow, resume_from=resume_from)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    return _JobRun(
        results=results,
        session_dir=session_dir,
        job_dir=session_dir / "m10a_tile_resume",
    )


def _leaves(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            variable.name: np.asarray(product.handle(variable.name).materialize())
            for variable in product.variables
        }
        for name, product in load_products(directory).items()
    }


@requires_cuda
def test_a_tile_job_resumes_from_a_checkpoint_through_the_batched_entries(
    tmp_path, monkeypatch
):
    """Both batched entries run, the first commit is interrupted, all leaves match."""
    project, workflow = _project(tmp_path / "reference")
    reset_batched_dispatch_counts()
    reference = _run_job(project, workflow)
    assert reference.succeeded, reference.results
    counts = batched_dispatch_counts()
    # The integrated trace proves both batched entries really carried this run:
    # one call per tile delivery for each of the two production plugins.
    assert counts.get("moment_statistics", 0) > 0, counts
    assert counts.get("trajectory_statistics", 0) > 0, counts
    reference_leaves = _leaves(reference.job_dir)
    assert sorted(reference_leaves) == [
        "moment_statistics",
        "trajectory_statistics",
    ]

    project, workflow = _project(tmp_path / "resumed")
    real_commit = CheckpointTransaction.commit
    calls = {"n": 0}

    def failing_commit(self: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 1:
            raise _InjectedFailureError("injected failure before a unit commit")
        return real_commit(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", failing_commit)
    reset_batched_dispatch_counts()
    failed = _run_job(project, workflow)
    monkeypatch.setattr(CheckpointTransaction, "commit", real_commit)
    assert not failed.succeeded
    assert failed.results[0].status == "failed"
    # The first generation was committed before the injection.
    manifest = failed.job_dir / ".checkpoints" / "checkpoint_manifest.json"
    assert manifest.exists()
    interrupted_counts = batched_dispatch_counts()
    assert interrupted_counts.get("moment_statistics", 0) > 0
    assert interrupted_counts.get("trajectory_statistics", 0) > 0

    reset_batched_dispatch_counts()
    resumed = _run_job(project, workflow, resume_from=failed.session_dir)
    assert resumed.succeeded, resumed.results
    assert resumed.job_dir == failed.job_dir
    resumed_counts = batched_dispatch_counts()
    assert resumed_counts.get("moment_statistics", 0) > 0, resumed_counts
    assert resumed_counts.get("trajectory_statistics", 0) > 0, resumed_counts

    resumed_leaves = _leaves(resumed.job_dir)
    assert sorted(resumed_leaves) == sorted(reference_leaves)
    compared = 0
    for product in reference_leaves:
        assert sorted(resumed_leaves[product]) == sorted(reference_leaves[product])
        for variable, values in reference_leaves[product].items():
            np.testing.assert_array_equal(
                values,
                resumed_leaves[product][variable],
                err_msg=f"published leaf {product!r}.{variable!r}",
            )
            compared += 1
    assert compared >= 8
