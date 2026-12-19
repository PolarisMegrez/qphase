"""V1.2: recovery identity and isolation of the Schur Cayley path.

Three facts are checked on a real CUDA device through the public scheduler:

* both production models resume **leaf for leaf** from a committed batch
  checkpoint — an interrupted run of the new implementation and an
  uninterrupted one publish bit-identical products,
* the committed snapshot really records the model module digest that carries
  ``numerical_implementation_version``, so a changed implementation version is
  refused by the existing strict comparison instead of resuming into another
  numerical path,
* a singular Cayley matrix is *not* clipped: the kernel divides by zero the
  way it always did, the state guard aborts the batch, and no product is
  published.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qphase.core.checkpoint import CheckpointStore
from qphase.core.project import ProjectContext
from qphase.core.registry import discovery
from qphase.core.scheduler import Scheduler
from qphase.core.system_config import SystemConfig
from qphase.core.workflow import load_workflow
from qphase.data import load_products
from qphase_sde.runtime.resume import KEY_META

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

_WORKFLOW = """
schema: qphase.workflow/2
id: v12_schur_{tag}
title: V1.2 Schur resume
jobs:
- name: v12_schur_{tag}
  save: true
  scan:
    axes:
      {axis}:
        target: model.{model}.{axis}
        values: {values}
  engine:
    sde:
      t0: 0.0
      t1: 0.64
      dt: 0.02
      n_traj: 8
      seed: 26122001
      ic: [{ic}]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      trajectory_batch_size: 4
      rng_group_size: 4
      max_state_norm: {norm}
      state_check_interval_steps: 8
      checkpoint:
        level: batch
  backend:
    cupy:
      float_dtype: float64
  integrator:
    cayley_maruyama:
      fused: required
      chunk_steps: 8
      max_modes: 16
  model:
    {model}:
{params}
  analyser:
    moment_statistics:
      modes: [0, 1, 2]
      time_blocks: 4
      min_block_samples: 2
    trajectory_statistics:
      time_blocks: 4
      observables:
        left_0_real:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 0
            lag: 1
          scale: 1.0
          part: real
        delta_0_imag:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 1
          scale: 1.0
          part: imag
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 0
          scale: -1.0
          part: imag
"""

_KERR_PARAMS = """      omega_a: 0.0
      omega_b: 0.5
      omega_c: -0.5
      chi: 0.001
      gamma_a: 3.0
      gamma_b: 0.7993197086840077
      gamma_c: 0.9572027428720037
      g_ab: 4.0
      g_ac: 0.1
      g_bc: 2.0"""

_CLK3_PARAMS = """      omega_a: 0.0
      omega_b: 0.5
      omega_c: 1.0967468284070492
      chi: 0.001
      g_ab: 0.4
      g_ac: 0.1
      g_bc: 0.2
      pump_a: 0.6
      kappa_bright: 0.8
      kappa_dark: 0.3"""

_MODELS = {
    "kerr_full_3mode": {
        "axis": "omega_a",
        "values": "[0.0, 0.05]",
        "ic": '["1.0+0.0j", "0.5+0.0j", "0.2+0.0j"]',
        "params": _KERR_PARAMS,
    },
    "collective_loss_kerr_3mode": {
        "axis": "omega_c",
        "values": "[1.0967468284070492, 1.0972468284070491]",
        "ic": (
            '["32.5964406+0.0j", "7.82417847-3.70743770j", '
            '"-14.27722901-2.01412483j"]'
        ),
        "params": _CLK3_PARAMS,
    },
}


class _InjectedFailureError(RuntimeError):
    """Failure raised at a chosen point of a real job."""


@dataclass
class _JobRun:
    results: list[Any]
    session_dir: Path
    job_dir: Path

    @property
    def succeeded(self) -> bool:
        return bool(self.results and self.results[0].success)


def _document(
    model: str,
    *,
    params: str | None = None,
    norm: float = 600.0,
    values: str | None = None,
    ic: str | None = None,
) -> str:
    spec = _MODELS[model]
    return _WORKFLOW.format(
        tag=model,
        model=model,
        axis=spec["axis"],
        values=values or spec["values"],
        ic=ic or spec["ic"],
        params=params or spec["params"],
        norm=norm,
    )


def _project(root: Path, document: str):
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="V1.2 Schur resume")
    path = project.workflow_root / "v12_schur.yaml"
    path.write_text(document, encoding="utf-8")
    return project, load_workflow(path)


def _system_config() -> SystemConfig:
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    return config


def _run_job(
    project: ProjectContext, workflow: Any, *, resume_from: Path | None = None
):
    scheduler = Scheduler(system_config=_system_config(), project=project)
    results = scheduler.run(workflow, resume_from=resume_from)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    job_dir = session_dir / workflow.jobs[0].name
    return _JobRun(results=results, session_dir=session_dir, job_dir=job_dir)


def _leaves(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            variable.name: np.asarray(product.handle(variable.name).materialize())
            for variable in product.variables
        }
        for name, product in load_products(directory).items()
    }


@requires_cuda
@pytest.mark.parametrize("model", sorted(_MODELS))
def test_an_interrupted_run_resumes_leaf_for_leaf(tmp_path, monkeypatch, model):
    """Interrupted + resumed equals uninterrupted, every published leaf."""
    from qphase.core.checkpoint import CheckpointTransaction

    project, workflow = _project(tmp_path / "reference", _document(model))
    reference = _run_job(project, workflow)
    assert reference.succeeded, reference.results
    reference_leaves = _leaves(reference.job_dir)
    assert sorted(reference_leaves) == ["moment_statistics", "trajectory_statistics"]

    project, workflow = _project(tmp_path / "resumed", _document(model))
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
    assert (failed.job_dir / ".checkpoints" / "checkpoint_manifest.json").exists()

    resumed = _run_job(project, workflow, resume_from=failed.session_dir)
    assert resumed.succeeded, resumed.results
    assert resumed.job_dir == failed.job_dir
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


@requires_cuda
@pytest.mark.parametrize("model", sorted(_MODELS))
def test_the_committed_snapshot_records_the_model_module_digest(tmp_path, model):
    """The identity that carries the implementation version is really saved."""
    project, workflow = _project(tmp_path / "identity", _document(model))
    run = _run_job(project, workflow)
    assert run.succeeded, run.results
    manifest = json.loads(
        (run.job_dir / ".checkpoints" / "checkpoint_manifest.json").read_text("utf-8")
    )
    store = CheckpointStore(
        run.job_dir,
        SimpleNamespace(
            enabled=True,
            interval_chunks=1,
            keep_on_success=True,
            retain_generations=2,
        ),
        manifest["fingerprint"],
    )
    snapshot = store.load_latest()
    assert snapshot is not None
    meta = snapshot.get(KEY_META)
    assert isinstance(meta, dict)
    saved = meta["fingerprints"]["model"]
    module = __import__(
        "models.kerr_full_3mode"
        if model == "kerr_full_3mode"
        else "models.collective_loss_kerr_3mode",
        fromlist=["_"],
    )
    digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    assert saved["source_sha256"] == digest
    assert saved["identity"]
    assert saved["config"]


@requires_cuda
def test_a_singular_cayley_matrix_aborts_the_batch_without_products(
    tmp_path,
):
    """The Schur path never clips: a singular system fails the job instead.

    ``ell = rho`` of the Schur complement makes ``L`` singular while the
    diffusion factor stays real (the gain is positive); the pivoted fallback
    then divides by a vanishing pivot, the state escapes the guard, and the
    run stops before any product exists.
    """
    from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel

    # rho of the model's constant blocks at the workflow's dt and |a| = 1,
    # then ell = rho so the Schur complement vanishes exactly while the gain
    # (and with it the diffusion factor) stays real and positive.
    h = 0.02
    state = np.zeros((1, 3), dtype=np.complex128)
    state[0, 0] = 1.0
    base = dict(
        omega_a=0.0, omega_b=0.3, omega_c=0.2, chi=0.012, g_ab=4.0, g_ac=4.0,
        g_bc=0.2, pump_a=0.7, kappa_bright=0.9, kappa_dark=0.35,
    )
    model = CollectiveLossKerr3ModeModel(**base)
    matrix = np.asarray(model.drift_matrix(state, 0.0, model.params))
    lhs = np.eye(3, dtype=np.complex128) - 0.5 * h * matrix
    block = lhs[0]
    rho = complex(block[0, 1:3] @ np.linalg.solve(block[1:3, 1:3], block[1:3, 0]))
    omega_a = 2.0 * rho.imag / h
    pump_a = 4.0 * (1.0 - rho.real) / h
    assert pump_a > 0.0
    params = (
        f"      omega_a: {omega_a!r}\n"
        "      omega_b: 0.3\n"
        "      omega_c: 0.2\n"
        "      chi: 0.012\n"
        "      g_ab: 4.0\n"
        "      g_ac: 4.0\n"
        "      g_bc: 0.2\n"
        f"      pump_a: {pump_a!r}\n"
        "      kappa_bright: 0.9\n"
        "      kappa_dark: 0.35"
    )
    document = _document(
        "collective_loss_kerr_3mode",
        params=params,
        values="[0.2]",
        norm=1.0e6,
        ic='["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]',
    )
    project, workflow = _project(tmp_path / "singular", document)
    run = _run_job(project, workflow)
    assert not run.succeeded
    assert run.results[0].status == "failed"
    assert not (run.job_dir / "products.json").exists()
    assert not (run.job_dir / "artifact_manifest.json").exists()
    summary = str(run.results[0].error_summary)
    assert "escaped the configured state bound" in summary
