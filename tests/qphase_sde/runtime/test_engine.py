"""Tests for SDE Engine."""

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend, NumpyConfig
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.base import ChunkStepResult
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.runtime.rng import _GroupedRNG, draw_standard_normal_into
from qphase_sde.runtime.simulation_loop import TrajectoryDivergenceError

pytestmark = pytest.mark.integration


def _trajectory_alpha(bundle):
    """(n_traj, n_time, n_channel) array of the trajectory product."""
    dataset = bundle.products["trajectories"]
    return dataset.handle("alpha").materialize()[0]


def _trajectory_times(bundle):
    """Observation-window sample times of the trajectory product."""
    axis = bundle.products["trajectories"].axis("time")
    return axis.start + axis.step * np.arange(axis.size)


class DummySDEModel:
    """Dummy SDE model for engine tests."""

    name = "dummy_sde"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params: dict[str, np.ndarray] = {}

    def drift(self, y, t, p):
        return -y

    def diffusion(self, y, t, p):
        n = y.shape[0]
        return np.ones((n, 1, 1))


class TwoModeModel:
    name = "two_mode"
    n_modes = 2
    noise_basis = "real"
    noise_dim = 2
    params = {}

    def drift(self, y, t, p):
        return np.zeros_like(y)

    def diffusion(self, y, t, p):
        return np.zeros(y.shape[:-1] + (2, 2), dtype=y.dtype)


class UnitDriftModel:
    name = "unit_drift"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params = {}

    def drift(self, y, t, p):
        return np.ones_like(y)

    def diffusion(self, y, t, p):
        return np.zeros(y.shape[:-1] + (1, 1), dtype=y.dtype)


def test_engine_initialization():
    """Test engine initialization."""
    config = EngineConfig(dt=0.01, t0=0.0, t1=0.1, n_traj=2, seed=None, ic=None)
    engine = Engine(config)
    assert engine.config is not None
    assert engine.config.dt == 0.01
    assert engine.config.n_traj == 2


def test_engine_run():
    """Test engine run execution."""
    # Provide initial condition (n_traj, n_modes) = (2, 1)
    ic = np.zeros((2, 1))
    config = EngineConfig(
        dt=0.01,
        t0=0.0,
        t1=0.05,
        n_traj=2,
        seed=None,
        ic=ic,
        trajectory_output={"stride": 1},
    )

    backend = NumpyBackend()
    integrator = EulerMaruyama()
    model = DummySDEModel()

    plugins = {"backend": backend, "integrator": integrator, "model": model}

    engine = Engine(config=config, plugins=plugins)

    # Run simulation
    bundle = engine.run()

    assert bundle is not None
    assert "trajectories" in bundle.products
    # t=0 to t=0.05 with dt=0.01 -> 0, 0.01, 0.02, 0.03, 0.04, 0.05 -> 6 points
    # Shape: (n_traj, n_steps, n_modes) or similar.
    # Check actual shape from result
    alpha = _trajectory_alpha(bundle)
    assert alpha.shape[0] == 2  # n_traj
    assert alpha.shape[1] >= 5  # n_steps


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_randn_into_preserves_legacy_seeded_stream(dtype):
    backend = NumpyBackend()
    expected = backend.randn(backend.rng(17), (7, 3), dtype=np.dtype(dtype))
    actual = np.empty((7, 3), dtype=dtype)

    returned = backend.randn_into(backend.rng(17), actual)

    assert returned is actual
    np.testing.assert_array_equal(actual, expected)


def test_engine_reuses_step_noise_buffer():
    class RecordingBackend(NumpyBackend):
        def __init__(self):
            super().__init__()
            self.noise_buffers = []

        def randn_into(self, rng, out):
            # The pool hands out views of one storage; record the buffer's
            # data pointer, which is what "reused, not reallocated" means.
            self.noise_buffers.append(out.__array_interface__["data"][0])
            return super().randn_into(rng, out)

    backend = RecordingBackend()
    engine = Engine(
        config=EngineConfig(
            dt=0.01,
            t0=0.0,
            t1=0.05,
            n_traj=2,
            seed=11,
            ic=[[0.0]],
            trajectory_output={"stride": 1},
        ),
        plugins={
            "backend": backend,
            "integrator": EulerMaruyama(),
            "model": DummySDEModel(),
        },
    )

    engine.run()

    assert len(backend.noise_buffers) == 5
    assert len(set(backend.noise_buffers)) == 1


def test_grouped_rng_fills_noncontiguous_chunk_slices():
    backend = NumpyBackend()
    actual = np.empty((3, 8, 2), dtype=np.float64)
    grouped = _GroupedRNG((backend.rng(31), backend.rng(37)), group_size=4)

    draw_standard_normal_into(backend, grouped, actual)

    expected = np.concatenate(
        (
            backend.randn(backend.rng(31), (3, 4, 2), dtype=np.float64),
            backend.randn(backend.rng(37), (3, 4, 2), dtype=np.float64),
        ),
        axis=1,
    )
    np.testing.assert_array_equal(actual, expected)


class DummyChunkIntegrator:
    class Config:
        """Minimal chunk configuration."""

        chunk_steps = 4

    config = Config()

    def supports_chunk_step(self, model, backend):
        return True

    def step_chunk(
        self,
        y,
        t,
        dt,
        model,
        noise,
        backend,
        *,
        n_steps,
        save_offsets,
        record_modes,
    ):
        del t, model, noise, backend, record_modes
        if save_offsets:
            saved = np.stack([y + offset * dt for offset in save_offsets], axis=1)
        else:
            saved = np.empty((y.shape[0], 0, y.shape[1]), dtype=y.dtype)
        return ChunkStepResult(final_state=y + n_steps * dt, saved_states=saved)


def test_engine_chunk_path_preserves_save_boundaries():
    config = EngineConfig(dt=0.1, t0=0.0, t1=1.0, n_traj=2, seed=7, ic=[[0.0]])
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(NumpyConfig(float_dtype="float32")),
            "integrator": DummyChunkIntegrator(),
            "model": DummySDEModel(),
        },
    )

    trajectory = engine.run_sde(
        model=DummySDEModel(),
        ic=[[0.0]],
        time={"t0": 0.0, "dt": 0.1, "steps": 10},
        n_traj=2,
        seed=7,
        return_stride=3,
    )

    assert trajectory.data.shape == (2, 4, 1)
    np.testing.assert_allclose(trajectory.data[0, :, 0], [0.0, 0.3, 0.6, 0.9])


def test_engine_integrates_warmup_but_only_returns_observation_window():
    config = EngineConfig(
        dt=0.1,
        t0=0.2,
        t1=1.0,
        n_traj=1,
        seed=7,
        ic=[[0.0]],
        analysis_stride=3,
        trajectory_output={"stride": 3},
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(NumpyConfig(float_dtype="float32")),
            "integrator": DummyChunkIntegrator(),
            "model": DummySDEModel(),
        },
    )

    bundle = engine.run()
    trajectory = bundle.products["trajectories"]
    axis = trajectory.axis("time")

    assert axis.start == pytest.approx(0.2)
    assert axis.step == pytest.approx(0.3)
    assert trajectory.attributes["integration_t0"] == pytest.approx(0.0)
    assert trajectory.attributes["warmup_steps"] == 2
    np.testing.assert_allclose(_trajectory_times(bundle), [0.2, 0.5, 0.8])
    np.testing.assert_allclose(_trajectory_alpha(bundle)[0, :, 0], [0.2, 0.5, 0.8])


def test_engine_non_chunk_path_samples_from_observation_start():
    config = EngineConfig(
        dt=0.1,
        t0=0.2,
        t1=1.0,
        n_traj=1,
        seed=7,
        ic=[[0.0]],
        analysis_stride=3,
        trajectory_output={"stride": 3},
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": UnitDriftModel(),
        },
    )

    bundle = engine.run()

    np.testing.assert_allclose(_trajectory_times(bundle), [0.2, 0.5, 0.8])
    np.testing.assert_allclose(_trajectory_alpha(bundle)[0, :, 0], [0.2, 0.5, 0.8])


def test_engine_state_norm_guard_rejects_escaped_chunk_trajectory():
    config = EngineConfig(
        dt=0.1,
        t0=0.0,
        t1=1.0,
        n_traj=1,
        seed=7,
        ic=[[0.0]],
        max_state_norm=0.25,
        state_check_interval_steps=1,
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(NumpyConfig(float_dtype="float32")),
            "integrator": DummyChunkIntegrator(),
            "model": DummySDEModel(),
        },
    )

    with pytest.raises(
        TrajectoryDivergenceError, match="No downstream analysis was produced"
    ):
        engine.run_sde(
            model=DummySDEModel(),
            ic=[[0.0]],
            time={"t0": 0.0, "dt": 0.1, "steps": 10},
            n_traj=1,
            seed=7,
        )


def test_the_finiteness_guard_does_not_square_a_finite_state():
    """A finite state beyond the square-root range is still finite.

    The guard used to reduce the state through its squared norm, so a finite
    ``float32([[1e20]])`` or ``float64([[1e155]])`` overflowed the square and
    was reported as a non-finite state even with no bound configured. The
    criterion is finiteness itself; the physical magnitude belongs to the
    optional bound.
    """
    from qphase_sde.runtime.simulation_loop import (
        _check_state_finite,
        _check_state_norm,
    )

    for value in (np.float32(1e20), np.float64(1e155)):
        _check_state_finite(np.array([[value]], dtype=value.dtype), 0.0)
    for non_finite in (
        np.array([[np.nan]]),
        np.array([[np.inf]], dtype=np.float64),
        np.array([[complex(0.0, np.inf)]]),
    ):
        with pytest.raises(TrajectoryDivergenceError, match="non-finite state"):
            _check_state_finite(non_finite, 0.0)
    # The physical bound keeps its own criterion: that state escapes it (its
    # norm reduction does square the state, which is a bound's own arithmetic).
    with np.errstate(over="ignore"), pytest.raises(
        TrajectoryDivergenceError, match="escaped the configured"
    ):
        _check_state_norm(np.array([[1e155]], dtype=np.float64), 0.0, 600.0)


class _NeverFiniteAdaptiveEuler(EulerMaruyama):
    """An adaptive step whose accepted state is already not finite.

    One accepted step reaches the integration end, so the accepted-step count
    stays at 1 while the nominal step count is 10: the run ends on its physical
    clock, not on its integer step grid.
    """

    def supports_adaptive_step(self):
        return True

    def step_adaptive(self, y, t, dt, tol, model, noise, be, rng=None):
        del dt, tol, model, noise, rng
        state = be.asarray(np.full(np.shape(y), np.nan), dtype=y.dtype)
        return state, float(t) + 1.0, 0.1, float("nan")


def test_an_adaptive_pass_verifies_the_state_it_really_ends_with():
    """An adaptive run ends on its physical clock, and that end is checked.

    The cadence of ``state_check_interval_steps`` is never reached by a pass
    that accepts one step, and the accepted step count is not its termination
    condition: the state the pass really ends with is verified at the
    termination boundary before the record is returned.
    """
    config = EngineConfig(
        t0=0.0,
        t1=1.0,
        dt=0.1,
        n_traj=1,
        seed=7,
        ic=[[0.0]],
        adaptive=True,
        trajectory_output=None,
        state_check_interval_steps=1024,
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(),
            "integrator": _NeverFiniteAdaptiveEuler(),
            "model": UnitDriftModel(),
        },
    )
    with pytest.raises(TrajectoryDivergenceError, match="non-finite state at t=1."):
        engine.run_sde(
            model=UnitDriftModel(),
            ic=[[0.0]],
            time={"t0": 0.0, "dt": 0.1, "steps": 10},
            n_traj=1,
            seed=7,
        )


def test_engine_records_selected_modes_in_state_dtype():
    ic = np.array([[1.0 + 2.0j, 3.0 + 4.0j]], dtype=np.complex64)
    config = EngineConfig(
        dt=0.1,
        t0=0.0,
        t1=0.2,
        n_traj=1,
        seed=8,
        ic=ic,
        record_modes=[1],
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(NumpyConfig(float_dtype="float32")),
            "integrator": EulerMaruyama(),
            "model": TwoModeModel(),
        },
    )

    trajectory = engine.run_sde(
        model=TwoModeModel(),
        ic=ic,
        time={"t0": 0.0, "dt": 0.1, "steps": 2},
        n_traj=1,
        seed=8,
    )

    assert trajectory.data.shape == (1, 3, 1)
    assert trajectory.data.dtype == np.complex64
    assert trajectory.meta["mode_indices"] == [1]
    np.testing.assert_allclose(trajectory.data[0, :, 0], 3.0 + 4.0j)


@pytest.mark.parametrize("record_modes", [[0, 0], [2], [-1]])
def test_engine_rejects_invalid_record_modes(record_modes):
    """Invalid record_modes fail before the first integration step.

    Duplicates are rejected at the configuration boundary, out-of-range
    modes against the model's mode count when the run layout is built.
    """

    def build_and_run():
        config = EngineConfig(
            dt=0.1,
            t0=0.0,
            t1=0.1,
            n_traj=1,
            ic=[[0.0, 0.0]],
            record_modes=record_modes,
        )
        engine = Engine(config=config, plugins={"backend": NumpyBackend()})
        engine.run_sde(
            model=TwoModeModel(),
            ic=[[0.0, 0.0]],
            time={"t0": 0.0, "dt": 0.1, "steps": 1},
            n_traj=1,
            solver=EulerMaruyama(),
            seed=9,
        )

    with pytest.raises(ValueError, match="record_modes"):
        build_and_run()


def test_engine_adaptive_stepping_supports_grouped_rng():
    """Adaptive stepping draws grouped noise through the Generator facade.

    Regression: with n_traj spanning two logical RNG groups the engine hands
    a grouped stream to the adaptive integrator; drawing must not depend on
    the engine-private group container reaching the backend.
    """
    from qphase_sde.integrator.srk import GenericSRK, GenericSRKConfig

    def run(**overrides):
        config = EngineConfig(
            dt=0.01,
            t0=0.0,
            t1=0.05,
            n_traj=128,
            seed=11,
            ic=np.ones((128, 1)),
            adaptive=True,
            trajectory_output={"stride": 1},
            **overrides,
        )
        engine = Engine(
            config=config,
            plugins={
                "backend": NumpyBackend(),
                "integrator": GenericSRK(GenericSRKConfig(method="heun")),
                "model": DummySDEModel(),
            },
        )
        return _trajectory_alpha(engine.run())

    first = run()
    second = run()
    assert first.shape[0] == 128
    np.testing.assert_array_equal(first, second)

    # Two groups of 64 draw from independent streams; a single group of 128
    # is a different (distribution-equivalent) realization.
    single_group = run(rng_group_size=128)
    assert single_group.shape == first.shape
    assert not np.allclose(first, single_group)
