"""Trajectory output is a separate decision from analysis sampling.

A requested trajectory grid is a strided, column-selected view of the
recorded buffer: ``analysis_stride`` fixes the buffer resolution, and
``trajectory_output.stride``/``modes`` choose what the published
``trajectories`` product keeps.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama

pytestmark = pytest.mark.integration


class ModeRampModel:
    """Deterministic model whose mode ``m`` grows as ``(m + 1) * t``.

    Samples are identifiable by value, so column selection and striding are
    checkable against hand-computed numbers.
    """

    name = "output_mode_ramp"
    n_modes = 3
    noise_basis = "real"
    noise_dim = 1
    params: dict[str, np.ndarray] = {}

    def drift(self, y, t, p):
        ramp = np.asarray([1.0, 2.0, 3.0], dtype=y.dtype)
        return np.broadcast_to(ramp, y.shape)

    def diffusion(self, y, t, p):
        return np.zeros(y.shape[:-1] + (3, 1), dtype=y.dtype)


def _engine(**config):
    return Engine(
        config=EngineConfig(
            t0=0.3,
            t1=1.3,
            dt=0.1,
            n_traj=2,
            seed=5,
            ic=[[0.0, 0.0, 0.0]],
            **config,
        ),
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": ModeRampModel(),
        },
    )


def test_trajectory_output_subsamples_and_selects_recorded_modes():
    """Analysis stride 2, recorded modes [2, 0, 1], output stride 6 of [1, 2].

    Observation states sit on integration steps 3..13. The recorded buffer
    keeps steps 3,5,7,9,11,13 in columns (mode 2, mode 0, mode 1); the
    published trajectory keeps recorded samples 0 and 3 (steps 3 and 9) in
    the requested physical order (mode 1, mode 2).
    """
    engine = _engine(
        analysis_stride=2,
        record_modes=[2, 0, 1],
        trajectory_output={"stride": 6, "modes": [1, 2]},
    )
    bundle = engine.run(context=SimpleNamespace(parameter_grid=None, progress=None))
    trajectories = bundle.products["trajectories"]
    axis = trajectories.axis("time")

    assert axis.start == pytest.approx(0.3)
    assert axis.step == pytest.approx(0.6)
    assert axis.size == 2
    assert trajectories.attributes["mode_indices"] == [1, 2]
    np.testing.assert_allclose(
        trajectories.handle("valid_length").materialize(), [[2, 2]]
    )
    alpha = trajectories.handle("alpha").materialize()[0]
    assert alpha.shape == (2, 2, 2)
    # State at step k is [(m + 1) * k * dt] for modes 0, 1, 2.
    expected = np.asarray([[0.6, 0.9], [1.8, 2.7]])
    np.testing.assert_allclose(alpha[0], expected, atol=1e-12)
    np.testing.assert_allclose(alpha[1], expected, atol=1e-12)


def test_output_grid_matching_the_analysis_grid_keeps_every_recorded_sample():
    engine = _engine(analysis_stride=4, trajectory_output={"stride": 4})
    bundle = engine.run(context=SimpleNamespace(parameter_grid=None, progress=None))
    trajectories = bundle.products["trajectories"]
    axis = trajectories.axis("time")

    assert axis.step == pytest.approx(0.4)
    assert axis.size == 3
    assert trajectories.attributes["mode_indices"] == [0, 1, 2]
    alpha = trajectories.handle("alpha").materialize()[0]
    # Steps 3, 7, 11 -> modes 0, 1, 2 at (m + 1) * step * dt.
    np.testing.assert_allclose(
        alpha[0],
        np.asarray([[0.3, 0.6, 0.9], [0.7, 1.4, 2.1], [1.1, 2.2, 3.3]]),
        atol=1e-12,
    )
