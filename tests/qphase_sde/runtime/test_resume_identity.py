"""M7a: the identity a resume compares — the master seed and the scan grid.

Two holes the M4–M7 audit found in the resume identity:

* a job configured with ``seed: null`` drew a fresh master seed on every launch
  and that seed enters the scientific fingerprint, so restarting an interrupted
  run produced a *different* fingerprint and its own committed snapshot was
  refused. A seedless job now continues with the seed its snapshot recorded;
  an explicitly changed seed stays refused;
* the scan grid was recorded as ``{shape, dtype}`` per axis, keyed in
  alphabetical order, so two axes of equal length declared in the other order
  — which changes the Cartesian work-point order — produced the same
  fingerprint, and an axis with other parameter *values* was invisible too.
  The record now carries the ordered axis names, each axis' target and a
  content digest of its values, next to ``combine`` and ``shape``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qphase.core.scan import ScanSpec
from qphase_sde.runtime.resume import (
    SDE_RESUME_ALGORITHM,
    SDE_SNAPSHOT_PROTOCOL,
    SdeCheckpointIncompatibleError,
    scan_grid_payload,
    scientific_config,
    verify_snapshot_meta,
)

from .test_time_resume import (
    _assert_same_products,
    _fail_on_commit,
    _InjectedFailureError,
    _run,
    _store,
    _tmpdir,
)

GRID_TARGET = "model.stream_osc."


class _TwoParamOscillator:
    """Oscillator whose model carries two scannable parameters."""

    name = "stream_osc"
    n_modes = 2
    noise_dim = 4
    noise_basis = "real"
    params: dict[str, object] = {"omega": 1.0, "drive": 0.0}

    def drift(self, y, t, params):
        del t
        omega = np.asarray(params["omega"]).reshape(-1, 1)
        return 1j * omega * y

    def diffusion(self, y, t, params):
        del t, params
        noise = np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim), dtype=y.dtype)
        noise[..., 0, 0] = 0.4
        noise[..., 1, 1] = 0.4
        return noise


def _grid(axes: dict[str, list[float]]) -> Any:
    spec = {
        "axes": {
            name: {"target": f"{GRID_TARGET}{name}", "values": values}
            for name, values in axes.items()
        }
    }
    return ScanSpec.model_validate(spec).compile()


# ---------------------------------------------------------------------------
# P0-4: the master seed of a seedless job
# ---------------------------------------------------------------------------

OPTIONS = {"n_traj": 8, "rng_group_size": 4, "trajectory_batching": "required"}


def test_a_seedless_job_continues_with_the_seed_its_snapshot_recorded(monkeypatch):
    """Interrupted, restarted without a seed: the same random stream resumes."""
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", seed=None, **OPTIONS)
    committed = store.load_latest()
    assert committed is not None
    recorded = int(committed["sde.meta"]["rng"]["master_seed"])
    assert committed["sde.meta"]["scientific"]["seed"] == recorded

    resumed = _run(store, level="batch", seed=None, **OPTIONS)
    assert resumed.metadata["rng_master_seed"] == recorded
    assert resumed.metadata["rng_master_seed_source"] == "recovered"
    # The same job run to completion from the same seed is bit-identical.
    baseline = _run(_store(Path(_tmpdir())), level="batch", seed=recorded, **OPTIONS)
    _assert_same_products(baseline, resumed)


def test_a_fresh_seedless_job_records_that_it_drew_the_seed():
    """Nothing to recover on an empty store: a new seed is drawn and recorded."""
    first = _run(_store(Path(_tmpdir())), level="batch", seed=None, **OPTIONS)
    second = _run(_store(Path(_tmpdir())), level="batch", seed=None, **OPTIONS)
    assert first.metadata["rng_master_seed_source"] == "drawn"
    assert second.metadata["rng_master_seed_source"] == "drawn"
    # Two independent launches do not share a seed (2^-64 collision chance).
    assert first.metadata["rng_master_seed"] != second.metadata["rng_master_seed"]


def test_an_explicitly_changed_seed_is_still_refused(monkeypatch):
    """A seed the user changed is a different scientific setup, not a resume."""
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", seed=17, **OPTIONS)
    with pytest.raises(SdeCheckpointIncompatibleError) as excinfo:
        _run(store, level="batch", seed=99, **OPTIONS)
    assert "scientific" in str(excinfo.value)
    assert "seed" in str(excinfo.value)


def test_a_seedless_snapshot_refuses_a_different_explicit_seed(monkeypatch):
    """Recovery only happens when no seed is configured; a pinned one is compared."""
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", seed=None, **OPTIONS)
    committed = store.load_latest()
    recorded = int(committed["sde.meta"]["rng"]["master_seed"])
    with pytest.raises(SdeCheckpointIncompatibleError):
        _run(store, level="batch", seed=recorded + 1, **OPTIONS)
    # Pinning the recorded seed explicitly is the same scientific setup.
    resumed = _run(store, level="batch", seed=recorded, **OPTIONS)
    assert resumed.metadata["rng_master_seed"] == recorded
    assert resumed.metadata["rng_master_seed_source"] == "configured"


# ---------------------------------------------------------------------------
# P0-5: the parameter identity of the scan grid
# ---------------------------------------------------------------------------


def test_the_grid_identity_records_the_order_the_targets_and_the_values():
    grid = _grid({"omega": [0.5, 1.0], "drive": [0.0, 0.25, 0.5]})
    payload = scan_grid_payload(grid)
    assert payload["combine"] == "cartesian"
    assert payload["shape"] == [2, 3]
    assert payload["size"] == 6
    assert [axis["name"] for axis in payload["axes"]] == ["omega", "drive"]
    assert [axis["target"] for axis in payload["axes"]] == [
        f"{GRID_TARGET}omega",
        f"{GRID_TARGET}drive",
    ]
    assert [axis["length"] for axis in payload["axes"]] == [2, 3]
    for axis in payload["axes"]:
        assert len(axis["values_sha256"]) == 64


def test_a_scan_grid_of_the_same_shape_with_other_values_is_another_identity():
    left = scan_grid_payload(_grid({"omega": [0.5, 1.0]}))
    right = scan_grid_payload(_grid({"omega": [0.5, 1.5]}))
    assert left["shape"] == right["shape"] == [2]
    assert left["axes"][0]["length"] == right["axes"][0]["length"] == 2
    assert left["axes"][0]["values_sha256"] != right["axes"][0]["values_sha256"]
    assert left != right


def test_swapping_two_equal_length_axes_changes_the_identity():
    """The declaration order decides the Cartesian work-point order."""
    forward = scan_grid_payload(_grid({"omega": [0.5, 1.0], "drive": [0.0, 0.25]}))
    swapped = scan_grid_payload(_grid({"drive": [0.0, 0.25], "omega": [0.5, 1.0]}))
    # Same shape, same axes, same values — only the order differs, and with it
    # which point carries which (omega, drive) pair.
    assert forward["shape"] == swapped["shape"] == [2, 2]
    assert forward["size"] == swapped["size"] == 4
    assert {axis["name"] for axis in forward["axes"]} == {
        axis["name"] for axis in swapped["axes"]
    }
    assert [axis["name"] for axis in swapped["axes"]] == ["drive", "omega"]
    assert forward != swapped


def test_changing_an_axis_target_changes_the_identity():
    grid = _grid({"omega": [0.5, 1.0]})
    payload = scan_grid_payload(grid)
    payload["axes"][0]["target"] = f"{GRID_TARGET}drive"
    assert payload != scan_grid_payload(grid)


def test_the_combine_mode_is_part_of_the_identity():
    zipped = ScanSpec.model_validate(
        {
            "combine": "zipped",
            "axes": {
                "omega": {"target": f"{GRID_TARGET}omega", "values": [0.5, 1.0]},
                "drive": {"target": f"{GRID_TARGET}drive", "values": [0.0, 0.25]},
            },
        }
    ).compile()
    cartesian = _grid({"omega": [0.5, 1.0], "drive": [0.0, 0.25]})
    assert scan_grid_payload(zipped)["combine"] == "zipped"
    assert scan_grid_payload(zipped)["shape"] == [2]
    assert scan_grid_payload(cartesian)["shape"] == [2, 2]
    assert scan_grid_payload(zipped) != scan_grid_payload(cartesian)


def _meta(grid: Any) -> dict[str, Any]:
    """Build a minimal snapshot meta for the resume comparison."""
    plan = SimpleNamespace(
        n_traj_per_point=4,
        scan_size=int(grid.size) if grid is not None else 1,
        scan_shape=tuple(int(size) for size in grid.shape) if grid is not None else (),
        rng_strategy="per_logical_group",
        steps=40,
        warmup_steps=0,
        observation_steps=40,
        saved_samples=41,
        scan_tile_size=1,
        tile_count=int(grid.size) if grid is not None else 1,
        trajectory_batch_size=4,
        trajectory_batch_count=1,
        logical_rng_group_size=4,
        chunk_steps=40,
        time_plan=None,
        planner_version="qphase_sde.planner/2",
    )
    config = SimpleNamespace(
        t0=0.0,
        t1=0.4,
        dt=0.01,
        n_traj=4,
        analysis_stride=1,
        ic=[[1.0 + 0.0j, 0.0 + 0.0j]],
        max_state_norm=None,
        state_check_interval_steps=1,
        seed=17,
    )
    science = scientific_config(
        config=config,
        plan=plan,
        model=_TwoParamOscillator(),
        record_modes=[0, 1],
        group_size=4,
        master_seed=17,
        grid_axes=scan_grid_payload(grid),
    )
    return {
        "protocol": SDE_SNAPSHOT_PROTOCOL,
        "algorithm": SDE_RESUME_ALGORITHM,
        "scientific": science,
        "layout": {},
        "fingerprints": {},
        "backend": {},
        "dtype": "complex128",
        "grid": {},
        "rng": {"master_seed": 17},
        "backend_limits": {},
    }


@pytest.mark.parametrize(
    ("stored_grid", "current_grid"),
    [
        # Same shape, one axis carries other parameter values.
        (_grid({"omega": [0.5, 1.0]}), _grid({"omega": [0.5, 1.5]})),
        # Two equal-length axes declared in the other order.
        (
            _grid({"omega": [0.5, 1.0], "drive": [0.0, 0.25]}),
            _grid({"drive": [0.0, 0.25], "omega": [0.5, 1.0]}),
        ),
        # One axis grown by a value.
        (_grid({"omega": [0.5, 1.0]}), _grid({"omega": [0.5, 1.0, 1.5]})),
    ],
)
def test_the_resume_refuses_a_different_scan_grid(stored_grid, current_grid):
    with pytest.raises(SdeCheckpointIncompatibleError) as excinfo:
        verify_snapshot_meta(_meta(stored_grid), _meta(current_grid))
    message = str(excinfo.value)
    assert "scientific" in message
    assert "grid_axes" in message


def test_an_unchanged_scan_grid_still_resumes():
    grid = _grid({"omega": [0.5, 1.0, 1.5], "drive": [0.0, 0.25]})
    verify_snapshot_meta(_meta(grid), _meta(grid))
    verify_snapshot_meta(_meta(None), _meta(None))


def test_a_model_parameter_array_is_fingerprinted_by_its_values():
    """A coupling matrix changes the numbers when its entries change."""
    from qphase_sde.runtime.resume import _jsonable

    first = _jsonable(np.array([[1.0, 0.0], [0.0, 1.0]]))
    second = _jsonable(np.array([[1.0, 0.0], [0.0, 2.0]]))
    assert first["shape"] == second["shape"] == [2, 2]
    assert first["dtype"] == second["dtype"] == "float64"
    assert first["values_sha256"] != second["values_sha256"]


def test_a_scan_resumes_across_its_tiles_when_the_grid_is_unchanged(monkeypatch):
    """The new identity still accepts the same grid on the same job."""
    grid = _grid({"omega": [0.5, 1.0], "drive": [0.0, 0.25]})
    options = dict(
        grid=grid,
        model=_TwoParamOscillator(),
        **OPTIONS,
        tile_size=1,
    )
    store = _store(Path(_tmpdir()))
    with _fail_on_commit(monkeypatch, after=1):
        with pytest.raises(_InjectedFailureError):
            _run(store, level="batch", **options)
    committed = store.load_latest()
    assert committed is not None
    axes = committed["sde.meta"]["scientific"]["grid_axes"]["axes"]
    assert [axis["name"] for axis in axes] == ["omega", "drive"]
    resumed = _run(store, level="batch", **options)
    baseline = _run(_store(Path(_tmpdir())), level="batch", **options)
    _assert_same_products(baseline, resumed)
