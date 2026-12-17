"""Contract tests for the project-level observation plugins."""

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.result import trajectory_product
from qphase_sde.state import TrajectorySet

from readouts.multitime import MultitimeObservable
from readouts.statistics import TrajectoryStatistics

BE = NumpyBackend()
OBS = {
    "correlation": [
        dict(factors=[dict(mode=2, conjugate=True), dict(mode=0, lag=2)], part="imag")
    ],
    "power": [dict(factors=[dict(mode=0), dict(mode=0, conjugate=True)])],
    "gain": [
        dict(factors=[dict(mode=2, lag=1)]),
        dict(factors=[dict(mode=2)], scale=-1),
    ],
    "phase": [
        dict(factors=[dict(mode=2, lag=2), dict(mode=2, conjugate=True)], part="angle")
    ],
}


def values():
    rng = np.random.default_rng(126)
    return rng.normal(size=(7, 21, 2)) + 1j * rng.normal(size=(7, 21, 2))


def product(x):
    return trajectory_product(
        TrajectorySet(x, t0=2.0, dt=0.1, meta={"mode_indices": [2, 0]}),
        scan_size=None,
        n_traj_per_point=None,
    )


def run(a, x, source="trajectories"):
    return a.execute({source: x}, backend=BE, label="test")["test"]


def get(p, k):
    return np.asarray(p.handle(k).materialize())


def test_multitime():
    x = values()
    y = run(MultitimeObservable(observables=OBS, time_chunk_samples=3), product(x))
    expected = np.stack(
        [
            (x[:, :-2, 0].conj() * x[:, 2:, 1]).imag,
            abs(x[:, :-2, 1]) ** 2,
            np.diff(x[:, :, 0].real, axis=1)[:, :-1],
            np.angle(x[:, 2:, 0] * x[:, :-2, 0].conj()),
        ],
        axis=2,
    )
    np.testing.assert_allclose(get(y, "value"), expected)
    np.testing.assert_array_equal(get(y, "valid_length"), 19)
    for result in [
        run(
            TrajectoryStatistics(channels=list(OBS), time_blocks=4, covariance=True),
            y,
            "signal",
        ),
        run(
            TrajectoryStatistics(
                observables=OBS, time_blocks=4, covariance=True, time_chunk_samples=2
            ),
            product(x),
        ),
    ]:
        np.testing.assert_allclose(
            get(result, "per_trajectory_sum"), expected.sum(axis=1), atol=1e-12
        )
        np.testing.assert_allclose(
            get(result, "per_trajectory_integral"),
            0.1 * expected.sum(axis=1),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            get(result, "time_covariance"), [np.cov(v.T, ddof=0) for v in expected]
        )
        np.testing.assert_allclose(
            get(result, "ensemble_covariance"), np.cov(expected.mean(axis=1).T)
        )
        np.testing.assert_allclose(
            get(result, "block_mean")[:, 0], expected[:, :4].mean(axis=1)
        )


def test_batches():
    x = values()
    a = TrajectoryStatistics(observables=OBS, time_chunk_samples=5, covariance=True)
    ref = run(a, product(x))
    first = a.create_result_accumulator()
    first.consume_product(run(a, product(x[:2])))
    resumed = a.create_result_accumulator()
    resumed.restore(first.checkpoint())
    last = a.create_result_accumulator()
    last.consume_product(run(a, product(x[2:])))
    resumed.merge(last)
    out = resumed.finalize_product("test")["test"]
    for v in ref.variables:
        np.testing.assert_allclose(get(out, v.name), get(ref, v.name), atol=1e-12)


def test_invalid():
    with pytest.raises(ValueError, match="lag"):
        run(MultitimeObservable(observables=OBS), product(values()[:, :2]))
    with pytest.raises(ValueError, match="recorded"):
        run(
            TrajectoryStatistics(observables={"bad": [{"factors": [{"mode": 1}]}]}),
            product(values()),
        )


def test_scan_and_grid():
    x = values()[:6]
    series = trajectory_product(
        TrajectorySet(x, t0=2.0, dt=0.1, meta={"mode_indices": [2, 0]}),
        scan_size=2,
        n_traj_per_point=3,
    )
    y = run(MultitimeObservable(observables=OBS), series)
    np.testing.assert_array_equal(get(y, "valid_length"), np.full((2, 3), 19))
    result = run(TrajectoryStatistics(channels=list(OBS)), y, "signal")
    ref = run(TrajectoryStatistics(observables=OBS), series)
    np.testing.assert_allclose(
        get(result, "per_trajectory_sum"), get(ref, "per_trajectory_sum")
    )
    assert get(ref, "per_trajectory_sum").shape == (2, 3, 4)


def test_checkpoint_grid_mismatch():
    a = TrajectoryStatistics(observables=OBS)
    accumulator = a.create_result_accumulator()
    accumulator.consume_product(run(a, product(values())))
    with pytest.raises(ValueError, match="grid"):
        accumulator.consume_product(run(a, product(values()[:, :-1])))


@pytest.mark.gpu
def test_gpu_multitime_fused_and_graph():
    from tests.conftest import cuda_available

    if not cuda_available():
        pytest.skip("CUDA device not available")
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend

    a = MultitimeObservable(observables=OBS, time_chunk_samples=4)
    x = values()
    device = product(cp.asarray(x))
    be = CuPyBackend()
    y = a.execute({"trajectories": device}, backend=be, label="test")["test"]
    np.testing.assert_allclose(
        cp.asnumpy(y.handle("value").materialize()), get(run(a, product(x)), "value")
    )
    cfg = {"time_blocks": 3, "time_chunk_samples": 4, "covariance": True}
    ref = run(TrajectoryStatistics(observables=OBS, **cfg), product(x))
    for analyser, inputs in [
        (TrajectoryStatistics(channels=list(OBS), **cfg), {"signal": y}),
        (TrajectoryStatistics(observables=OBS, **cfg), {"trajectories": device}),
    ]:
        out = analyser.execute(inputs, backend=be, label="test")["test"]
        for var in ref.variables:
            np.testing.assert_allclose(
                get(out, var.name), get(ref, var.name), atol=1e-12
            )
