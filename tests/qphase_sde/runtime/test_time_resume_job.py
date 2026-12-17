"""M5 end-to-end: a real Scheduler job resumes from its checkpoint.

Nothing here is a runtime stand-in: the workflow YAML is loaded through the
public loader, the job runs through :class:`~qphase.core.scheduler.Scheduler`
with a real :class:`~qphase.core.checkpoint.CheckpointStore` and a real
artifact store, and the published products are read back with
:func:`qphase.data.load_products`. A job that fails mid-run or while its final
product is written is restarted from the same session
(``resume_from=session_dir``) and its products are compared leaf by leaf with
the uninterrupted run of the same workflow.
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

pytestmark = pytest.mark.e2e

_WORKFLOW = """
schema: qphase.workflow/2
id: m5_resume
title: M5 Resume
jobs:
- name: m5_stream
  save: true
  scan:
    axes:
      omega_a:
        target: model.vdp_2mode.omega_a
        values: [0.05, 0.1]
  engine:
    sde:
      t0: 0.0
      t1: 20.0
      dt: 0.1
      n_traj: 8
      seed: 42
      ic: [["1.0+0.0j", "0.0+0.0j"]]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      rng_group_size: 4
      checkpoint:
        level: batch
  backend:
    numpy:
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


def _project(
    root: Path, *, level: str = "batch", interval: int | None = None
) -> tuple[ProjectContext, Any]:
    """Create a project with the workflow installed and its YAML loaded."""
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="M5 resume")
    checkpoint = f"level: {level}"
    if interval is not None:
        checkpoint += "\n        time_interval_steps: " + str(int(interval))
    path = project.workflow_root / "m5_resume.yaml"
    path.write_text(_WORKFLOW.replace("level: batch", checkpoint), encoding="utf-8")
    return project, load_workflow(path)


def _system_config() -> SystemConfig:
    """Return the shared checkpoint policy the SDE job relies on."""
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    return config


def _run_job(
    project: ProjectContext, workflow: Any, *, resume_from: Path | None = None
) -> _JobRun:
    scheduler = Scheduler(system_config=_system_config(), project=project)
    results = scheduler.run(workflow, resume_from=resume_from)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    return _JobRun(
        results=results,
        session_dir=session_dir,
        job_dir=session_dir / "m5_stream",
    )


def _leaves(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    """Every published product of a job directory, variable by variable."""
    return {
        name: {
            variable.name: np.asarray(product.handle(variable.name).materialize())
            for variable in product.variables
        }
        for name, product in load_products(directory).items()
    }


def _assert_same_publication(left: Path, right: Path) -> None:
    left_products = _leaves(left)
    right_products = _leaves(right)
    assert sorted(left_products) == sorted(right_products)
    for product in left_products:
        assert sorted(left_products[product]) == sorted(right_products[product])
        for variable, values in left_products[product].items():
            np.testing.assert_array_equal(
                values,
                right_products[product][variable],
                err_msg=f"published product {product!r} variable {variable!r}",
            )


def test_a_real_job_resumes_mid_run_and_publishes_the_same_products(
    tmp_path, monkeypatch
):
    """A job stopped between work units is restarted from its session."""
    reference_project, workflow = _project(tmp_path / "reference")
    reference = _run_job(reference_project, workflow)
    assert reference.succeeded, reference.results
    assert (reference.job_dir / "artifact_manifest.json").exists()

    project, workflow = _project(tmp_path / "resumed")
    real_commit = CheckpointTransaction.commit
    calls = {"n": 0}

    def failing_commit(self: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 1:
            raise _InjectedFailureError("injected failure before a unit commit")
        return real_commit(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", failing_commit)
    failed = _run_job(project, workflow)
    monkeypatch.setattr(CheckpointTransaction, "commit", real_commit)
    assert not failed.succeeded
    assert failed.results[0].status == "failed"
    # No half-published product: the artifact manifest was never written.
    assert not (failed.job_dir / "artifact_manifest.json").exists()
    # The committed generation survived the failure (keep_on_success only
    # cleans after a *successful* output).
    manifest = failed.job_dir / ".checkpoints" / "checkpoint_manifest.json"
    assert manifest.exists()

    resumed = _run_job(project, workflow, resume_from=failed.session_dir)
    assert resumed.succeeded, resumed.results
    assert resumed.job_dir == failed.job_dir
    _assert_same_publication(reference.job_dir, resumed.job_dir)
    assert int(_leaves(resumed.job_dir)["moment_statistics"]["n_samples"][0]) == 201


def test_a_failed_final_product_write_keeps_the_checkpoint_and_republishes(
    tmp_path, monkeypatch
):
    """The last failure of §10: outputs not handled, checkpoint complete."""
    reference_project, workflow = _project(tmp_path / "reference")
    reference = _run_job(reference_project, workflow)
    assert reference.succeeded

    project, workflow = _project(tmp_path / "republish")
    from qphase.core.artifacts import ArtifactStore

    real_save = ArtifactStore.save_products

    def failing_save(self: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise _InjectedFailureError("injected failure while writing the job product")

    monkeypatch.setattr(ArtifactStore, "save_products", failing_save)
    failed = _run_job(project, workflow)
    monkeypatch.setattr(ArtifactStore, "save_products", real_save)
    assert not failed.succeeded
    assert not (failed.job_dir / "artifact_manifest.json").exists()
    # Every work unit was committed before the write failed: the cursor is at
    # the end and the staged products are intact.
    assert (failed.job_dir / ".checkpoints" / "checkpoint_manifest.json").exists()

    resumed = _run_job(project, workflow, resume_from=failed.session_dir)
    assert resumed.succeeded, resumed.results
    _assert_same_publication(reference.job_dir, resumed.job_dir)
    assert (resumed.job_dir / "artifact_manifest.json").exists()


def test_the_checkpoint_service_is_the_shared_switch(tmp_path):
    """Without the shared checkpoint service the job refuses the level."""
    project, workflow = _project(tmp_path / "plain")
    scheduler = Scheduler(system_config=SystemConfig(), project=project)
    results = scheduler.run(workflow)
    assert len(results) == 1
    assert not results[0].success
    report = Path(results[0].error_report_path)
    text = report.read_text(encoding="utf-8")
    assert "system.scan_runtime.checkpoint.enabled" in text


def _committed_state(job_dir: Path, key: str) -> Any:
    """Read one committed key of the newest generation straight from disk.

    The manifest names every entry and its blob, so a test can inspect what a
    real job committed without rebuilding the store's job fingerprint.
    """
    import json
    import pickle

    root = job_dir / ".checkpoints"
    manifest = json.loads((root / "checkpoint_manifest.json").read_text("utf-8"))
    generation = manifest["generations"][-1]
    for entry in generation["entries"]:
        if entry["key"] == key:
            blob = root / "blobs" / entry["sha256"][:2] / entry["sha256"]
            return pickle.loads(blob.read_bytes())
    raise AssertionError(f"generation {generation['generation']} holds no {key!r}")


def test_a_real_job_resumes_a_time_level_snapshot_mid_batch(tmp_path, monkeypatch):
    """A mid-batch time snapshot is restored by a restarted real job."""
    reference_project, workflow = _project(
        tmp_path / "reference", level="time", interval=50
    )
    reference = _run_job(reference_project, workflow)
    assert reference.succeeded, reference.results

    project, workflow = _project(tmp_path / "resumed", level="time", interval=50)
    real_commit = CheckpointTransaction.commit
    calls = {"n": 0}

    def failing_commit(self: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 2:
            raise _InjectedFailureError("injected failure after two time snapshots")
        return real_commit(self)

    monkeypatch.setattr(CheckpointTransaction, "commit", failing_commit)
    failed = _run_job(project, workflow)
    monkeypatch.setattr(CheckpointTransaction, "commit", real_commit)
    assert not failed.succeeded
    assert not (failed.job_dir / "artifact_manifest.json").exists()

    cursor = _committed_state(failed.job_dir, "sde.cursor")
    assert cursor["level"] == "time"
    assert cursor["time"]["step"] == 100
    assert cursor["completed"]["units"] == 0
    time_record = _committed_state(failed.job_dir, "sde.time")
    assert time_record["integration"]["step"] == 100
    assert time_record["integration"]["y"].shape == (8, 2)
    assert time_record["integration"]["analysis_cursor"] == 101
    assert len(time_record["integration"]["rng"]["handles"]) == 2
    consumer = time_record["consumers"]["nodes"][0]
    assert consumer["label"] == "moment_statistics"
    assert consumer["points"]["0"]["next_sample"] == 101

    resumed = _run_job(project, workflow, resume_from=failed.session_dir)
    assert resumed.succeeded, resumed.results
    _assert_same_publication(reference.job_dir, resumed.job_dir)
