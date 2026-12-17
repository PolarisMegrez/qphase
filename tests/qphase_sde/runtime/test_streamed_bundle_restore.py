"""A4: a streamed scan bundle survives a save/reload round trip.

The final bundle of a time-streamed job must restore the original scan
descriptor — axes, shape, combine mode and the parameter coordinates of every
point — so a reloaded result still maps each product value onto the parameter
point it was computed for. Covered: no scan, a one-dimensional scan, a 2x3
Cartesian grid and a zipped grid, each with "save -> reload -> compare every
point".
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.artifacts import ArtifactStore
from qphase.core.registry import discovery, registry
from qphase.core.result_loader import load_result
from qphase.core.scan import ScanSpec
from qphase.data.resolver import default_artifact_resolver
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.result import SDEDataBundle

MOMENT_CONFIG = {"modes": [0], "time_blocks": 2, "min_block_samples": 2}


class _DrivenModel:
    """Drift set by the scan parameters: every point is distinguishable."""

    name = "restore_driven"
    n_modes = 2
    noise_dim = 2
    noise_basis = "real"

    def __init__(self):
        self._params: dict[str, object] = {"omega": 1.0, "gain": 1.0}

    @property
    def params(self):
        return self._params

    def drift(self, y, t, params):
        del t
        rate = np.asarray(params["gain"]).reshape(-1, 1)
        omega = np.asarray(params["omega"]).reshape(-1, 1)
        return (1j * omega + rate) * y

    def diffusion(self, y, t, params):
        del t, params
        return np.zeros(y.shape[:-1] + (2, 2), dtype=y.dtype)


def _analyser():
    discovery.discover_plugins()
    return registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", **MOMENT_CONFIG}
    )


def _graph():
    discovery.discover_plugins()
    return compile_product_graph(
        plugin_config={
            "analyser": {
                "moments": {"plugin": "moment_statistics", "config": MOMENT_CONFIG}
            }
        },
        registry=registry,
    )


def _streamed_run(grid=None, *, streaming="required"):
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.2,
            dt=0.01,
            n_traj=4,
            seed=23,
            ic=[[1.0 + 0.0j, 0.2 + 0.0j]],
            rng_group_size=4,
            trajectory_output=None,
            time_streaming=streaming,
        ),
        plugins={
            "backend": NumpyBackend(),
            "model": _DrivenModel(),
            "integrator": EulerMaruyama(),
            "analyser": {"moments": _analyser()},
        },
        product_graph=_graph(),
    )
    return engine.run(
        context=SimpleNamespace(
            parameter_grid=grid,
            progress=None,
            cancellation=None,
            metadata={},
        )
    )


def _save_and_reload(bundle: SDEDataBundle, tmp_path: Path):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    ArtifactStore(job_dir, SimpleNamespace(shard_target_mib=1)).save_result(
        bundle, "job"
    )
    default_artifact_resolver().clear()
    restored = load_result("job", job_dir)
    assert isinstance(restored, SDEDataBundle)
    return restored


def _occupation(bundle: SDEDataBundle) -> np.ndarray:
    return np.asarray(bundle.products["moments"].handle("occupation").materialize())


def test_a_scanless_streamed_bundle_restores(tmp_path: Path):
    """A4: no scan means empty axes, empty shape, no scan axis in the artifact."""
    bundle = _streamed_run()
    assert bundle.metadata["execution_plan"]["time_streaming_resolved"] == (
        "time_streamed"
    )
    assert bundle.shape == ()
    assert dict(bundle.axes) == {}

    restored = _save_and_reload(bundle, tmp_path)
    assert restored.shape == ()
    assert dict(restored.axes) == {}
    assert restored.metadata.get("scan_combine") is None
    np.testing.assert_allclose(
        _occupation(restored), _occupation(bundle), rtol=1e-12, atol=1e-14
    )
    assert restored.point_view(()) is restored


@pytest.mark.parametrize(
    ("spec", "expected_shape", "expected_combine"),
    [
        (
            {
                "axes": {
                    "omega": {
                        "target": "model.restore_driven.omega",
                        "values": [0.5, 1.5],
                    }
                }
            },
            (2,),
            "cartesian",
        ),
        (
            {
                "axes": {
                    "omega": {
                        "target": "model.restore_driven.omega",
                        "values": [0.5, 1.0, 1.5],
                    },
                    "gain": {
                        "target": "model.restore_driven.gain",
                        "values": [0.0, 0.5],
                    },
                }
            },
            (3, 2),
            "cartesian",
        ),
        (
            {
                "axes": {
                    "omega": {
                        "target": "model.restore_driven.omega",
                        "values": [0.5, 1.0, 1.5],
                    },
                    "gain": {
                        "target": "model.restore_driven.gain",
                        "values": [0.0, 0.5, 1.0],
                    },
                },
                "combine": "zipped",
            },
            (3,),
            "zipped",
        ),
    ],
)
def test_a_scan_streamed_bundle_restores_every_point(
    tmp_path: Path, spec, expected_shape, expected_combine
):
    """A4: save -> reload -> every point still maps to its own parameters."""
    grid = ScanSpec.model_validate(spec).compile()
    bundle = _streamed_run(grid)
    assert bundle.metadata["execution_plan"]["time_streaming_resolved"] == (
        "time_streamed"
    )
    assert bundle.shape == expected_shape
    assert bundle.metadata["scan_combine"] == expected_combine
    assert set(bundle.axes) == set(grid.axes)
    for name, values in grid.axes.items():
        assert np.asarray(bundle.axes[name]).tolist() == list(values)

    restored = _save_and_reload(bundle, tmp_path)
    assert restored.shape == expected_shape
    assert restored.metadata["scan_combine"] == expected_combine
    assert set(restored.axes) == set(grid.axes)

    before = _occupation(bundle)
    after = _occupation(restored)
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-14)

    # Point by point: the reloaded point view carries the same parameter
    # coordinates and the same value as the run it came from.
    for flat_index in range(int(np.prod(expected_shape))):
        index = tuple(
            int(position) for position in np.unravel_index(flat_index, expected_shape)
        )
        point = restored.point_view(index)
        original = bundle.point_view(index)
        assert point.metadata["scan_point"] == original.metadata["scan_point"]
        assert point.metadata["params"] == original.metadata["params"]
        np.testing.assert_allclose(
            np.asarray(point.products["moments"].handle("occupation").materialize()),
            np.asarray(original.products["moments"].handle("occupation").materialize()),
            rtol=1e-12,
            atol=1e-14,
        )


def test_two_scan_points_are_not_the_same_statistic(tmp_path: Path):
    """A4: the scan axis really separates points (not one value repeated)."""
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega": {
                    "target": "model.restore_driven.omega",
                    "values": [0.5, 2.5],
                }
            }
        }
    ).compile()
    bundle = _streamed_run(grid)
    restored = _save_and_reload(bundle, tmp_path)
    values = _occupation(restored).reshape(-1)
    assert values.shape == (2,)
    assert values[0] != values[1]
    assert restored.point_view((0,)).metadata["scan_point"] == {"omega": 0.5}
    assert restored.point_view((1,)).metadata["scan_point"] == {"omega": 2.5}
