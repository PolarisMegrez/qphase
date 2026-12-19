"""V1.2 P0-2: a non-finite solve state fails the batch, bound or not.

The audit showed that ``max_state_norm`` was the only thing standing between a
singular Cayley solve and a published product: with the bound unset, a state
that divided by a vanishing pivot produced ``NaN`` statistics that were
published together with an artifact manifest and a checkpoint.  These cases run
the real scheduler on a CUDA device with a deliberately singular solve and
require, for both configurations of the bound (unset and ``600``):

* the job fails and publishes no product,
* the failing batch is not committed — the committed cursor still names the
  batch that failed and counts only the units that really finished,
* a failure in a later batch leaves the previous complete checkpoint exactly as
  it was: its cursor and its accumulated reducer state are those of the
  reference run's checkpoint at the same unit.

The solve is made singular by the model's own arithmetic.  With one decoupled
mode and step length ``h``:

* ``collective_loss_kerr_3mode``: ``pump_a = 4 / h`` zeroes the real part of
  ``L[0,0]``, and ``omega_a = -3`` with ``chi = 0.5`` zeroes
  ``omega_a + 2 chi (|a|^2 - 1)`` at ``|a|^2 = 4`` exactly, so a trajectory
  started there divides by exactly zero while one started at ``|a|^2 = 1``
  stays finite and far inside the bound;
* ``kerr_full_3mode``: ``gamma_c = 4 / h`` with ``omega_c = g_ac = g_bc = 0``
  zeroes the decoupled ``c`` diagonal ``L[2,2] = 1 - h gamma_c / 4``.

No scan axis is used: the trajectory rows then carry their own initial states,
which is how one batch is made singular and the other healthy.
"""

from __future__ import annotations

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
from qphase_sde.runtime.resume import KEY_CURSOR, KEY_REDUCERS, KEY_TIME

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

_WORKFLOW = """
schema: qphase.workflow/2
id: v12_guard_{tag}
title: V1.2 Schur state guard
jobs:
- name: v12_guard_{tag}
  save: true
  engine:
    sde:
      t0: 0.0
      t1: 4.0
      dt: 0.125
      n_traj: {n_traj}
      seed: 26122001
      ic:
{ic}
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      trajectory_batch_size: {batch}
      rng_group_size: {batch}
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
"""

#: ``|a|^2 = 1`` (healthy) and ``|a|^2 = 4`` (the singular row).
_GOOD = '["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]'
_BAD = '["2.0+0.0j", "0.0+0.0j", "0.0+0.0j"]'

#: CLK3 with ``pump_a = 4/h`` (h = 0.125), ``chi = 0.5``, ``omega_a = -3`` and
#: the two cross couplings off: ``L[0,0] = i (h/2) (|a|^2 - 4)``.
_CLK3_SINGULAR = """      omega_a: -3.0
      omega_b: 0.3
      omega_c: 1.0967468284070492
      chi: 0.5
      g_ab: 0.0
      g_ac: 0.0
      g_bc: 0.2
      pump_a: 32.0
      kappa_bright: 0.9
      kappa_dark: 0.35"""

#: Kerr with ``gamma_c = 4/h`` and ``omega_c = g_ac = g_bc = 0``: the decoupled
#: ``c`` diagonal ``L[2,2] = 1 - h gamma_c / 4`` vanishes identically.
_KERR_SINGULAR = """      omega_a: 0.0
      omega_b: 0.3
      omega_c: 0.0
      chi: 0.012
      gamma_a: 1.0
      gamma_b: 0.5
      gamma_c: 32.0
      g_ab: 0.1
      g_ac: 0.0
      g_bc: 0.0"""

_MODELS: dict[str, dict[str, str]] = {
    "collective_loss_kerr_3mode": {
        "params": _CLK3_SINGULAR,
        "good": _GOOD,
        "bad": _BAD,
        "axis": "omega_c",
        "value": 1.0967468284070492,
    },
    "kerr_full_3mode": {
        "params": _KERR_SINGULAR,
        "good": _GOOD,
        "bad": _BAD,
        "axis": "omega_a",
        "value": 0.0,
    },
}

#: A one-point scan with a broadcast initial state: the shape a job publishes a
#: product from, so a healthy run can be followed all the way to its products.
_SCAN_WORKFLOW = """
schema: qphase.workflow/2
id: v12_guard_scan_{tag}
title: V1.2 Schur state guard (publishing)
jobs:
- name: v12_guard_scan_{tag}
  save: true
  scan:
    axes:
      {axis}:
        target: model.{model}.{axis}
        values: [{value}]
  engine:
    sde:
      t0: 0.0
      t1: {t1}
      dt: 0.125
      n_traj: {n_traj}
      seed: 26122001
      ic: [["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: {streaming}
      trajectory_batching: {batching}
      trajectory_batch_size: {batch}
      rng_group_size: {group}
      max_state_norm: {norm}
      state_check_interval_steps: 8
      checkpoint:
        level: {level}
  backend:
    cupy:
      float_dtype: float64
  integrator:
    cayley_maruyama:
      fused: {fused}
      chunk_steps: 8
      max_modes: 16
  model:
    {model}:
{params}
{observer}  analyser:
    moment_statistics:
      modes: [0, 1, 2]
      time_blocks: 4
      min_block_samples: 2
"""

#: A mixed batch with an observer that ends it before the configured state
#: check: the rows carry their own initial states (no scan axis), so one batch
#: holds healthy and singular trajectories, and the stopping observer checks
#: every 8 steps while ``state_check_interval_steps`` is 1024.
_MIXED_WORKFLOW = """
schema: qphase.workflow/2
id: v12_guard_mixed_{tag}
title: V1.2 Schur state guard (early stop before the check cadence)
jobs:
- name: v12_guard_mixed_{tag}
  save: true
  engine:
    sde:
      t0: 0.0
      t1: 4.0
      dt: 0.125
      n_traj: {n_traj}
      seed: 26122001
      ic:
{ic}
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: {streaming}
      trajectory_batching: "off"
      rng_group_size: {group}
      max_state_norm: null
      state_check_interval_steps: 1024
      checkpoint:
        level: off
  backend:
    cupy:
      float_dtype: float64
  integrator:
    cayley_maruyama:
      fused: {fused}
      chunk_steps: {chunk}
      max_modes: 16
  model:
    collective_loss_kerr_3mode:
{params}
  observer:
    first_passage:
      rule: state_norm
      threshold: 3.0
      direction: above
      action: stop_batch
      check_interval_steps: 8
{analyser}"""

_MIXED_ANALYSER = """  analyser:
    moment_statistics:
      modes: [0, 1, 2]
      time_blocks: 1
      min_block_samples: 2
"""

#: The healthy collective-loss setting of the short reference cases.
_CLK3_HEALTHY = """      omega_a: 0.5
      omega_b: 0.3
      omega_c: 0.2
      chi: 0.012
      g_ab: 0.11
      g_ac: 0.05
      g_bc: 0.2
      pump_a: 0.7
      kappa_bright: 0.9
      kappa_dark: 0.35"""

#: A stopping observer: the batch ends as soon as the state bound is passed.
_STOP_OBSERVER = """  observer:
    first_passage:
      rule: state_norm
      threshold: 1.0
      direction: above
      action: stop_batch
      check_interval_steps: 8
"""


@dataclass
class _JobRun:
    results: list[Any]
    session_dir: Path
    job_dir: Path

    @property
    def succeeded(self) -> bool:
        return bool(self.results and self.results[0].success)

    @property
    def summary(self) -> str:
        return str(self.results[0].error_summary)


def _document(model: str, *, rows: list[str], batch: int, norm: float | None) -> str:
    spec = _MODELS[model]
    return _WORKFLOW.format(
        tag=f"{model}_{'bound' if norm else 'unbounded'}",
        model=model,
        n_traj=len(rows),
        ic="\n".join(f"        - {row}" for row in rows),
        batch=batch,
        params=spec["params"],
        norm="null" if norm is None else repr(float(norm)),
    )


def _scan_document(
    model: str,
    *,
    norm: float | None,
    t1: str = "4.0",
    streaming: str = "required",
    fused: str = "required",
    level: str = "batch",
    observer: str = "",
    params: str | None = None,
    n_traj: int = 8,
    batch: int = 4,
    group: int | None = None,
    batching: str = "required",
) -> str:
    spec = _MODELS[model]
    return _SCAN_WORKFLOW.format(
        tag=f"{model}_{'bound' if norm else 'unbounded'}",
        axis=spec["axis"],
        value=repr(float(spec["value"])),
        model=model,
        params=spec["params"] if params is None else params,
        norm="null" if norm is None else repr(float(norm)),
        t1=t1,
        streaming=streaming,
        fused=fused,
        level=level,
        observer=observer,
        n_traj=n_traj,
        batch=batch,
        group=batch if group is None else group,
        batching=batching,
    )


def _mixed_document(
    rows: list[str],
    *,
    fused: str,
    chunk: int,
    streaming: str = "off",
    analyser: bool = True,
) -> str:
    return _MIXED_WORKFLOW.format(
        tag="mixed",
        n_traj=len(rows),
        ic="\n".join(f"        - {row}" for row in rows),
        streaming=streaming,
        group=len(rows),
        fused=fused,
        chunk=chunk,
        params=_CLK3_SINGULAR,
        analyser=_MIXED_ANALYSER if analyser else "",
    )


def _project(root: Path, document: str):
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="V1.2 Schur guard")
    path = project.workflow_root / "v12_guard.yaml"
    path.write_text(document, encoding="utf-8")
    return project, load_workflow(path)


def _system_config() -> SystemConfig:
    config = SystemConfig()
    config.scan_runtime.checkpoint.enabled = True
    config.scan_runtime.checkpoint.keep_on_success = True
    config.scan_runtime.checkpoint.retain_generations = 32
    return config


def _run_job(project: ProjectContext, workflow: Any) -> _JobRun:
    scheduler = Scheduler(system_config=_system_config(), project=project)
    results = scheduler.run(workflow)
    session_dir = scheduler.session_dir
    assert session_dir is not None
    job_dir = session_dir / workflow.jobs[0].name
    return _JobRun(results=results, session_dir=session_dir, job_dir=job_dir)


def _snapshots(run: _JobRun) -> list[Any]:
    """Return every committed generation of the job's checkpoint store."""
    manifest_path = run.job_dir / ".checkpoints" / "checkpoint_manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text("utf-8"))
    store = CheckpointStore(
        run.job_dir,
        SimpleNamespace(
            enabled=True,
            interval_chunks=1,
            keep_on_success=True,
            retain_generations=32,
        ),
        manifest["fingerprint"],
    )
    held = store.manifest()
    if held is None or not held.generations:
        return []
    return [
        store.load_generation(item.generation)
        for item in sorted(held.generations, key=lambda entry: entry.generation)
    ]


def _cursor(snapshot: Any) -> dict[str, Any]:
    cursor = snapshot.require(KEY_CURSOR)
    assert cursor["level"] == "batch"
    return cursor


def _committed_units(run: _JobRun) -> list[int]:
    return [int(_cursor(item)["completed"]["units"]) for item in _snapshots(run)]


def _same(left: Any, right: Any) -> bool:
    """Whether two decoded checkpoint payloads are equal leaf for leaf."""
    if isinstance(left, dict) and isinstance(right, dict):
        return sorted(left) == sorted(right) and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(np.array_equal(np.asarray(left), np.asarray(right)))
    return bool(left == right)


def _published(run: _JobRun) -> list[str]:
    """Return the names of every product artefact a job left behind."""
    return sorted(
        path.name
        for path in run.job_dir.iterdir()
        if path.suffix == ".npz"
        or path.name in ("products.json", "artifact_manifest.json")
    )


def _assert_no_products(run: _JobRun) -> None:
    assert _published(run) == []


@requires_cuda
@pytest.mark.parametrize("norm", [None, 600.0])
@pytest.mark.parametrize("model", sorted(_MODELS))
def test_a_singular_first_batch_fails_without_publishing_products(
    tmp_path, model, norm
):
    """The first batch fails, bound or not, and nothing is allowed through."""
    spec = _MODELS[model]
    project, workflow = _project(
        tmp_path / f"{model}_{norm}",
        _document(model, rows=[spec["bad"]] * 8, batch=4, norm=norm),
    )
    run = _run_job(project, workflow)
    assert not run.succeeded
    assert run.results[0].status == "failed"
    _assert_no_products(run)
    if norm is None:
        assert "non-finite state" in run.summary
    else:
        assert "escaped the configured state bound" in run.summary
    # a store may be prepared before the first commit; it holds no finished unit
    for snapshot in _snapshots(run):
        cursor = _cursor(snapshot)
        assert cursor["completed"]["units"] == 0
        assert cursor["completed"]["trajectory_samples"] == 0
        assert snapshot.get(KEY_REDUCERS) in (None, {})
        assert snapshot.get(KEY_TIME) in (None, {})


@requires_cuda
@pytest.mark.parametrize("norm", [None, 600.0])
def test_a_singular_middle_batch_leaves_the_committed_checkpoint_untouched(
    tmp_path, norm
):
    """Batch 0 commits, batch 1 fails, and batch 0's commit is not polluted."""
    model = "collective_loss_kerr_3mode"
    spec = _MODELS[model]
    # The reference advances the very same batch 0 and a healthy batch 1.
    reference_project, reference_workflow = _project(
        tmp_path / f"reference_{norm}",
        _document(model, rows=[spec["good"]] * 8, batch=4, norm=norm),
    )
    reference = _run_job(reference_project, reference_workflow)
    assert reference.succeeded, reference.results
    assert _committed_units(reference) == [1, 2]
    first = _snapshots(reference)[0]

    project, workflow = _project(
        tmp_path / f"failing_{norm}",
        _document(
            model,
            rows=[spec["good"]] * 4 + [spec["bad"]] * 4,
            batch=4,
            norm=norm,
        ),
    )
    failed = _run_job(project, workflow)
    assert not failed.succeeded
    assert failed.results[0].status == "failed"
    _assert_no_products(failed)
    if norm is None:
        assert "non-finite state" in failed.summary
    else:
        assert "escaped the configured state bound" in failed.summary
    # exactly the first batch committed; the failing one is not in the store
    assert _committed_units(failed) == [1]
    latest = _snapshots(failed)[0]
    cursor = _cursor(latest)
    assert cursor["completed"]["batches_in_tile"] == 1
    assert cursor["next_unit"]["batch_index"] == 1
    assert cursor["next_unit"]["batch_start"] == 4
    # the initial observation sample plus one per step, for the four rows of
    # the batch that finished
    assert cursor["completed"]["trajectory_samples"] == (32 + 1) * 4
    # and that commit is the one the reference committed at its first batch
    assert cursor == _cursor(first)
    assert _same(latest.get(KEY_REDUCERS), first.get(KEY_REDUCERS))
    assert _same(latest.get(KEY_TIME), first.get(KEY_TIME))


@requires_cuda
@pytest.mark.parametrize("norm", [None, 600.0])
def test_a_non_fused_step_by_step_run_fails_on_a_non_finite_state_too(tmp_path, norm):
    """The guard is not the fused entry's: a stepwise run fails the same way."""
    project, workflow = _project(
        tmp_path / f"stepwise_{norm}",
        _scan_document("kerr_full_3mode", norm=norm, fused="off", t1="4.125"),
    )
    run = _run_job(project, workflow)
    assert not run.succeeded
    assert run.results[0].status == "failed"
    _assert_no_products(run)
    if norm is None:
        assert "non-finite state" in run.summary
    else:
        assert "escaped the configured state bound" in run.summary
    assert _committed_units(run) == []


@requires_cuda
def test_a_healthy_run_with_a_tail_chunk_and_a_stopping_observer_publishes(tmp_path):
    """A finite state, a one-step tail chunk and an early stop still publish.

    The state guard must not turn a healthy ensemble into a failure: this run
    ends on a tail chunk of one step (33 steps in chunks of 8) and an online
    observer stops the batch at its first check, so both seams the guard is
    asked to cover are exercised on a state that never leaves the bound.
    """
    project, workflow = _project(
        tmp_path / "healthy",
        _scan_document(
            "collective_loss_kerr_3mode",
            norm=None,
            t1="4.125",
            streaming="off",
            level="off",
            observer=_STOP_OBSERVER,
        ),
    )
    run = _run_job(project, workflow)
    assert run.succeeded, run.results
    assert "artifact_manifest.json" in _published(run)
    assert any(name.endswith(".npz") for name in _published(run))
    manifest = json.loads(
        (run.job_dir / "artifact_manifest.json").read_text("utf-8")
    )
    plan = manifest["provenance"]["meta"]["execution_plan"]
    assert plan["observation_steps"] == 33


@requires_cuda
def test_a_healthy_streamed_run_with_a_tail_chunk_publishes(tmp_path):
    """The streamed path also ends on a tail chunk without a false positive."""
    project, workflow = _project(
        tmp_path / "healthy_streamed",
        _scan_document("collective_loss_kerr_3mode", norm=None, t1="4.125"),
    )
    run = _run_job(project, workflow)
    assert run.succeeded, run.results
    assert any(name.endswith(".npz") for name in _published(run))
    manifest = json.loads(
        (run.job_dir / "artifact_manifest.json").read_text("utf-8")
    )
    plan = manifest["provenance"]["meta"]["execution_plan"]
    assert plan["observation_steps"] == 33
    assert _committed_units(run) == [1, 2]


#: The two configurations the freeze audit reproduced with a NaN product: a
#: stepwise chunk of 8 steps and a one-step run, both with the state check
#: configured 1024 steps apart. The stopping observer ends the batch at its
#: own check of step 8 (t = 1), 24 steps before the nominal end of 32.
_EARLY_STOP_ARMS = (("off", 8), ("required", 1))


def _early_stop_steps(run: _JobRun, observer: str = "first_passage") -> list[int]:
    """Return the observer's first-hit steps from the job's manifest."""
    manifest = json.loads(
        (run.job_dir / "artifact_manifest.json").read_text("utf-8")
    )
    payload = manifest["provenance"]["meta"]["observer_payloads"][observer]
    return [int(step) for step in np.asarray(payload["first_hit_step"]).reshape(-1)]


@requires_cuda
@pytest.mark.parametrize(("fused", "chunk"), _EARLY_STOP_ARMS)
def test_an_early_stop_before_the_state_check_cadence_is_refused(
    tmp_path, fused, chunk
):
    """A non-finite state that ends the pass early fails the batch.

    A batch of healthy and singular rows ends at the stopping observer's own
    check of step 8, long before the configured state check would be due at
    step 1024. The frozen runtime published the NaN state in that window; the
    pass now verifies the state it really ends with, before anything is
    published.
    """
    project, workflow = _project(
        tmp_path / f"mixed_{fused}_{chunk}",
        _mixed_document([_GOOD, _BAD] * 4, fused=fused, chunk=chunk),
    )
    run = _run_job(project, workflow)
    assert not run.succeeded
    assert run.results[0].status == "failed"
    _assert_no_products(run)
    assert "non-finite state at t=1." in run.summary
    assert "escaped the configured state bound" not in run.summary


@requires_cuda
@pytest.mark.parametrize(("fused", "chunk"), _EARLY_STOP_ARMS)
def test_a_healthy_early_stop_before_the_cadence_still_publishes(
    tmp_path, fused, chunk
):
    """The same early stop with finite rows publishes, and stops at step 8.

    The control of the two refusal cases: the observer ends this pass at the
    very same step 8 (eight steps after the run started, sixteen times before
    the state-check cadence), and a finite state passes the termination check
    without a false positive.
    """
    from qphase.data import load_products

    project, workflow = _project(
        tmp_path / f"healthy_{fused}_{chunk}",
        _mixed_document([_GOOD] * 8, fused=fused, chunk=chunk),
    )
    run = _run_job(project, workflow)
    assert run.succeeded, run.results
    assert "artifact_manifest.json" in _published(run)
    assert any(name.endswith(".npz") for name in _published(run))
    assert _early_stop_steps(run) == [8] * 8
    moments = load_products(run.job_dir)["moment_statistics"]
    for leaf in ("occupation", "occupation_product", "per_trajectory_occupation"):
        assert np.isfinite(np.asarray(moments.handle(leaf).materialize())).all()


@requires_cuda
@pytest.mark.parametrize(("fused", "chunk"), _EARLY_STOP_ARMS)
def test_an_early_stop_stream_verifies_the_state_that_ends_it(tmp_path, fused, chunk):
    """The streamed pass checks the state of the chunk it delivers last.

    A streamed job that stops on an observer cannot carry a length-segmented
    analyser, so its deliverable is the observer payload itself: the final
    chunk is handed to the consumers as soon as the observer confirms the stop.
    The state of that chunk is verified at the termination boundary first — a
    singular row is refused, the same stream with healthy rows publishes.
    """
    project, workflow = _project(
        tmp_path / f"stream_mixed_{fused}_{chunk}",
        _mixed_document(
            [_GOOD, _BAD] * 4,
            fused=fused,
            chunk=chunk,
            streaming="required",
            analyser=False,
        ),
    )
    run = _run_job(project, workflow)
    assert not run.succeeded
    assert run.results[0].status == "failed"
    _assert_no_products(run)
    assert "non-finite state at t=1." in run.summary

    healthy_project, healthy_workflow = _project(
        tmp_path / f"stream_healthy_{fused}_{chunk}",
        _mixed_document(
            [_GOOD] * 8,
            fused=fused,
            chunk=chunk,
            streaming="required",
            analyser=False,
        ),
    )
    healthy = _run_job(healthy_project, healthy_workflow)
    assert healthy.succeeded, healthy.results
    assert "artifact_manifest.json" in _published(healthy)
    assert _early_stop_steps(healthy) == [8] * 8


@requires_cuda
def test_a_nan_statistic_of_a_single_trajectory_does_not_fail_the_batch(tmp_path):
    """An undefined statistic may be NaN: the guard only covers the state.

    A single trajectory has no standard error, so the analyser publishes
    ``NaN`` in its SEM variables.  That is a legitimate result of a finite
    solve and must not fail the batch.
    """
    from qphase.data import load_products

    project, workflow = _project(
        tmp_path / "single",
        _scan_document(
            "collective_loss_kerr_3mode",
            norm=None,
            params=_CLK3_HEALTHY,
            n_traj=1,
            batch=1,
            batching="off",
            level="off",
        ),
    )
    run = _run_job(project, workflow)
    assert run.succeeded, run.results
    products = load_products(run.job_dir)
    moments = products["moment_statistics"]
    sem = np.asarray(moments.handle("occupation_sem").materialize())
    assert np.isnan(sem).all()
    occupation = np.asarray(moments.handle("occupation").materialize())
    assert np.isfinite(occupation).all()


def test_the_singular_setting_really_vanishes_in_the_model_arithmetic():
    """The construction is exactly singular, and the healthy row is not."""
    from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel
    from models.kerr_full_3mode import KerrFull3ModeModel

    h = 0.125
    clk3 = CollectiveLossKerr3ModeModel(
        omega_a=-3.0, omega_b=0.3, omega_c=1.0967468284070492, chi=0.5,
        g_ab=0.0, g_ac=0.0, g_bc=0.2, pump_a=32.0, kappa_bright=0.9,
        kappa_dark=0.35,
    )
    values = {}
    for label, amplitude in (("good", 1.0), ("bad", 2.0)):
        state = np.zeros((1, 3), dtype=np.complex128)
        state[0, 0] = amplitude
        matrix = np.asarray(clk3.drift_matrix(state, 0.0, clk3.params))
        lhs = np.eye(3, dtype=np.complex128) - 0.5 * h * matrix
        block = lhs[0]
        rho = complex(
            block[0, 1:3] @ np.linalg.solve(block[1:3, 1:3], block[1:3, 0])
        )
        values[label] = complex(block[0, 0] - rho)
    assert values["bad"] == 0.0
    assert abs(values["good"]) == pytest.approx(h * 3.0 / 2.0, rel=1e-15)

    state = np.zeros((1, 3), dtype=np.complex128)
    state[0, 2] = 1.0
    kerr = KerrFull3ModeModel(
        omega_a=0.0, omega_b=0.3, omega_c=0.0, chi=0.012, gamma_a=1.0,
        gamma_b=0.5, gamma_c=32.0, g_ab=0.1, g_ac=0.0, g_bc=0.0,
    )
    matrix = np.asarray(kerr.drift_matrix(state, 0.0, kerr.params))
    lhs = np.eye(3, dtype=np.complex128) - 0.5 * h * matrix
    assert lhs[0, 2, 2] == 0.0
