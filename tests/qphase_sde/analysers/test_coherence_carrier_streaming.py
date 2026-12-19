"""T07: the streamed short-delay correlations against an independent record.

The carrier reduces the record to one complex correlation row per trajectory,
readout and lag; every test checks the streamed *correlation* against an
explicit NumPy pair loop and then checks the published estimate against the
same estimator fed with that independent correlation.

Two conventions are guarded here because they are easy to get wrong:

* each lag is normalized by its own pair count ``S - lag`` (the shared anchor
  grid of the delayed-product observables must not be imposed on it), and
* the signal direction is the original one — the *left* sample is conjugated,
  so a pure rotation ``alpha(t) = A exp(i omega t)`` has a phase that grows as
  ``+omega`` per lag.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase_sde.analyser.coherence_carrier import (
    CoherenceCarrierAnalyser,
    estimate_coherence_carrier,
)

from .streaming_harness import chunks, stream_record

RTOL = 1e-10
ATOL = 1e-12


def _rotation(
    *,
    omega: float = 0.9,
    dt: float = 0.02,
    n_traj: int = 4,
    n_time: int = 160,
    amplitude: float = 1.0,
    noise: float = 0.05,
    seed: int = 4,
) -> np.ndarray:
    """Build a coherently rotating field, optionally with uncorrelated noise."""
    rng = np.random.default_rng(seed)
    time = np.arange(n_time) * dt
    fluctuation = rng.normal(size=(n_traj, n_time, 2)) + 1j * rng.normal(
        size=(n_traj, n_time, 2)
    )
    return amplitude * np.exp(1j * omega * time)[None, :, None] + noise * fluctuation


def _reference_correlation(
    data: np.ndarray, *, matrices: np.ndarray, max_lag: int
) -> np.ndarray:
    """Independent ``conj(alpha(t)) M alpha(t + lag)`` pair loop, per lag."""
    n_traj, n_samples, n_modes = data.shape
    n_measurements = matrices.shape[0]
    result = np.zeros((n_traj, n_measurements, max_lag + 1), dtype=complex)
    for lag in range(max_lag + 1):
        for trajectory in range(n_traj):
            accumulator = np.zeros(n_measurements, dtype=complex)
            for time in range(n_samples - lag):
                left = data[trajectory, time]
                right = data[trajectory, time + lag]
                for index in range(n_measurements):
                    total = 0.0 + 0.0j
                    for i in range(n_modes):
                        for j in range(n_modes):
                            total += (
                                np.conj(left[i]) * matrices[index, i, j] * right[j]
                            )
                    accumulator[index] += total
            result[trajectory, :, lag] = accumulator / float(n_samples - lag)
    return result


def _matrices(result: dict) -> np.ndarray:
    return np.asarray(result["measurement_matrices"])


@pytest.mark.parametrize(
    "sizes",
    [[160], [40], [7], [6, 2, 11], [3, 50]],
    ids=["one-chunk", "chunk-40", "prime-7", "mixed-with-short", "short-first"],
)
def test_every_chunking_matches_the_independent_pair_loop(sizes):
    data = _rotation()
    max_lag = 8
    analyser = CoherenceCarrierAnalyser(
        modes=[0, 1],
        include_trace=True,
        polynomial_order=2,
        minimum_lag_points=4,
        maximum_lag_points=max_lag,
        time_chunk_samples=13,
    )
    result, _ = stream_record(
        analyser,
        data,
        chunking=chunks(160, sizes),
        modes=(0, 1),
        dt=0.02,
        history=max_lag + 1,
    )
    reference = _reference_correlation(
        data, matrices=_matrices(result), max_lag=max_lag
    )
    np.testing.assert_allclose(
        np.asarray(result["per_trajectory_correlation"]),
        reference,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        np.asarray(result["correlation"]),
        reference.mean(axis=0),
        rtol=RTOL,
        atol=ATOL,
    )
    # The published estimate is the same estimator applied to the independent
    # correlation rows.
    estimate, _candidates = estimate_coherence_carrier(
        reference[:, 1, :],
        dt=0.02,
        polynomial_order=2,
        minimum_lag_points=4,
        maximum_lag_points=max_lag,
    )
    assert float(np.asarray(result["frequency"])[1]) == pytest.approx(
        estimate.frequency, rel=1e-9, abs=1e-12
    )
    assert int(np.asarray(result["selected_lag_points"])[1]) == (
        estimate.selected_lag_points
    )
    assert int(result["n_samples"]) == 160
    assert int(result["n_traj"]) == 4
    assert list(np.asarray(result["lag"])) == pytest.approx(
        np.arange(max_lag + 1) * 0.02
    )


def test_a_pure_rotation_keeps_the_original_signal_direction():
    """``conj(alpha(t)) alpha(t + lag)`` grows its phase by ``+omega * dt``."""
    omega, dt = 1.3, 0.05
    data = _rotation(
        omega=omega, dt=dt, n_traj=2, n_time=120, amplitude=1.0, noise=0.0, seed=1
    )
    max_lag = 6
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        orientation="phase_decreasing",
        polynomial_order=1,
        minimum_lag_points=3,
        maximum_lag_points=max_lag,
    )
    result, _ = stream_record(
        analyser,
        data,
        chunking=chunks(120, [9, 17]),
        modes=(0, 1),
        dt=dt,
        history=max_lag + 1,
    )
    correlation = np.asarray(result["correlation"])[0]
    # The first lag of a pure rotation has exactly the phase ``omega * dt``;
    # conjugating the wrong factor would give ``-omega * dt``.
    np.testing.assert_allclose(
        np.angle(correlation[1]), omega * dt, rtol=1e-6, atol=1e-9
    )
    assert abs(correlation[0].imag) < 1e-12
    np.testing.assert_allclose(
        np.asarray(result["first_lag_phase"])[0], omega * dt, rtol=1e-6, atol=1e-9
    )
    # ``phase_decreasing`` reads exp(-i omega t) as +omega, so the estimated
    # frequency of a field rotating as exp(+i omega t) is ``-omega``.
    assert float(np.asarray(result["frequency"])[0]) == pytest.approx(
        -omega, rel=1e-6, abs=1e-9
    )
    assert float(np.asarray(result["nyquist_fraction"])[0]) == pytest.approx(
        abs(omega * dt) / np.pi, rel=1e-6
    )


def test_each_lag_is_normalized_by_its_own_pair_count():
    """Lag ``l`` divides by ``S - l``, not by the shared anchor count ``S - L``."""
    n_traj, n_samples = 3, 60
    time = np.arange(n_samples)
    # A growing mean makes the two normalizations differ by a measurable
    # amount: the lag-0 average uses every sample, the lag-3 average three
    # fewer.
    data = np.empty((n_traj, n_samples, 1), dtype=complex)
    data[:, :, 0] = (1.0 + 0.5 * time)[None, :] * np.exp(0.3j * time)[None, :]
    max_lag = 3
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        polynomial_order=1,
        minimum_lag_points=2,
        maximum_lag_points=max_lag,
    )
    result, state = stream_record(
        analyser, data, chunking=chunks(n_samples, [11]), modes=(0,), history=4
    )
    correlation = np.asarray(result["per_trajectory_correlation"])[:, 0, :]
    matrices = _matrices(result)
    reference = _reference_correlation(data, matrices=matrices, max_lag=max_lag)
    np.testing.assert_allclose(correlation, reference[:, 0, :], rtol=RTOL, atol=ATOL)
    # The pair counts really received are S, S-1, S-2, S-3.
    np.testing.assert_array_equal(
        np.asarray(state.pair_counts), n_samples - np.arange(max_lag + 1)
    )
    # A unified anchor normalisation (S - L for every lag) would be wrong by
    # more than the tolerance, which is exactly what this consumer avoids.
    shared = np.stack(
        [
            np.einsum("rti,ij,rtj->r", data[:, : n_samples - lag, :].conj(),
                      matrices[0], data[:, lag:, :])
            / float(n_samples - max_lag)
            for lag in range(max_lag + 1)
        ],
        axis=-1,
    )
    assert np.max(np.abs(shared - reference[:, 0, :])) > 1e-2


def test_an_early_stop_shortens_every_average_instead_of_mis_normalizing():
    data = _rotation(n_traj=3, n_time=150, seed=6)
    max_lag = 5
    analyser = CoherenceCarrierAnalyser(
        modes=[0, 1],
        include_trace=True,
        polynomial_order=2,
        minimum_lag_points=3,
        maximum_lag_points=max_lag,
    )
    stopped, state = stream_record(
        analyser,
        data,
        chunking=chunks(150, [20]),
        modes=(0, 1),
        dt=0.02,
        history=max_lag + 1,
        valid_samples=100,
    )
    assert state.samples_seen == 100
    reference = _reference_correlation(
        data[:, :100, :], matrices=_matrices(stopped), max_lag=max_lag
    )
    np.testing.assert_allclose(
        np.asarray(stopped["per_trajectory_correlation"]),
        reference,
        rtol=RTOL,
        atol=ATOL,
    )
    assert int(stopped["n_samples"]) == 100


def test_a_record_shorter_than_the_maximum_lag_is_refused():
    data = _rotation(n_traj=2, n_time=12, seed=2)
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        minimum_lag_points=3,
        maximum_lag_points=12,
    )
    with pytest.raises(ValueError, match="longer than maximum_lag_points"):
        stream_record(
            analyser,
            data,
            chunking=chunks(12, [5]),
            modes=(0, 1),
            history=13,
        )


def test_a_zero_record_reports_the_intensity_floor_instead_of_dividing():
    data = np.zeros((3, 80, 2), dtype=complex)
    analyser = CoherenceCarrierAnalyser(
        modes=[0, 1],
        include_trace=True,
        orientation="phase_decreasing",
        polynomial_order=2,
        minimum_lag_points=4,
        maximum_lag_points=6,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(80, [13]), modes=(0, 1), history=7
    )
    frequency = np.asarray(result["frequency"])
    assert np.all(np.isnan(frequency))
    np.testing.assert_allclose(np.asarray(result["correlation"]), 0.0, atol=1e-14)
    meta = result
    assert "failed" in [str(status) for status in np.atleast_1d(meta.get("status"))]
    assert any(
        "non-positive intensity" in str(error)
        for error in np.atleast_1d(meta.get("error"))
    )


def test_a_censored_record_fails_the_fit_with_a_reported_status():
    data = _rotation(n_traj=3, n_time=90, seed=7)
    data[:, 30:33, :] = np.nan
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        minimum_lag_points=4,
        maximum_lag_points=6,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(90, [17]), modes=(0, 1), history=7
    )
    assert "failed" in [str(status) for status in np.atleast_1d(result["status"])]
    assert np.isnan(float(np.asarray(result["frequency"])[0]))
    assert not np.any(np.isinf(np.asarray(result["per_trajectory_correlation"])))


def test_a_vanishing_consistency_threshold_keeps_the_minimum_window():
    data = _rotation(n_traj=4, n_time=200, omega=0.4, dt=0.05, seed=8)
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        minimum_lag_points=3,
        maximum_lag_points=7,
        consistency_sigma=1.0e-12,
    )
    result, _ = stream_record(
        analyser,
        data,
        chunking=chunks(200, [23]),
        modes=(0, 1),
        dt=0.05,
        history=8,
    )
    assert int(np.asarray(result["selected_lag_points"])[0]) == 3
    assert str(np.atleast_1d(result["status"])[0]) == "minimum_window"


def test_a_constant_record_has_zero_frequency_and_zero_phase_variation():
    data = np.full((3, 60, 2), 1.0 + 0.5j, dtype=complex)
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        polynomial_order=2,
        minimum_lag_points=3,
        maximum_lag_points=5,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(60, [8]), modes=(0, 1), history=6
    )
    assert float(np.asarray(result["frequency"])[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(np.asarray(result["first_lag_phase"])[0]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert float(np.asarray(result["phase_fit_rms"])[0]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert float(np.asarray(result["first_lag_coherence"])[0]) == pytest.approx(
        1.0, rel=1e-12
    )


def test_checkpoint_roundtrip_continues_exactly_where_the_stream_stopped():
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.contracts.streaming import (
        ChunkHistory,
        TimeChunk,
        TimeChunkEnd,
        TimeConsumerContext,
        TimeConsumerSchema,
    )

    from ..conftest import product_payload

    data = _rotation(n_traj=3, n_time=100, seed=11)
    max_lag = 5
    analyser = CoherenceCarrierAnalyser(
        modes=[0, 1], include_trace=True, maximum_lag_points=max_lag
    )
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="coherence_carrier",
        modes=(0, 1),
        dtype="complex128",
        n_traj=3,
        dt=0.02,
        t0=0.0,
        planned_samples=100,
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="coherence_carrier")
    consumer.consume(
        TimeChunk(
            samples=data[:, :40, :],
            modes=(0, 1),
            sample_start=0,
            sample_stop=40,
            t0=0.0,
            dt=0.02,
            valid_length=40,
            end=TimeChunkEnd(valid_samples=40),
        ),
        state,
        context,
    )
    restored = consumer.restore(consumer.checkpoint(state), None, backend)
    np.testing.assert_array_equal(restored.sums, state.sums)
    np.testing.assert_array_equal(restored.pair_counts, state.pair_counts)
    assert restored.samples_seen == state.samples_seen == 40
    history = ChunkHistory(
        samples=data[:, 40 - max_lag - 1 : 40, :],
        modes=(0, 1),
        sample_start=40 - max_lag - 1,
        sample_stop=40,
        t0=(40 - max_lag - 1) * 0.02,
        dt=0.02,
    )
    consumer.consume(
        TimeChunk(
            samples=data[:, 40:, :],
            modes=(0, 1),
            sample_start=40,
            sample_stop=100,
            t0=40 * 0.02,
            dt=0.02,
            valid_length=60,
            end=TimeChunkEnd(final=True, valid_samples=100),
            history=history,
        ),
        restored,
        context,
    )
    rebuilt = product_payload(
        consumer.finalize(restored, TimeChunkEnd(final=True, valid_samples=100))[
            "coherence_carrier"
        ]
    )
    one_stream, _ = stream_record(
        analyser,
        data,
        chunking=chunks(100, [100]),
        modes=(0, 1),
        dt=0.02,
        history=max_lag + 1,
    )
    for name in ("per_trajectory_correlation", "correlation", "frequency"):
        np.testing.assert_allclose(
            np.asarray(rebuilt[name]),
            np.asarray(one_stream[name]),
            rtol=1e-12,
            atol=1e-14,
        )


def test_a_complex64_record_still_publishes_float64_estimates():
    """The correlation accumulator is complex128 by contract (§7.3)."""
    data = _rotation(n_traj=3, n_time=80, seed=5).astype(np.complex64)
    analyser = CoherenceCarrierAnalyser(
        modes=[0, 1],
        include_trace=True,
        polynomial_order=1,
        minimum_lag_points=3,
        maximum_lag_points=6,
    )
    result, state = stream_record(
        analyser,
        data,
        chunking=chunks(80, [11]),
        modes=(0, 1),
        dt=0.02,
        history=7,
    )
    assert state.sums.dtype == np.complex128
    assert np.asarray(result["per_trajectory_correlation"]).dtype == np.complex128
    for name in ("frequency", "frequency_sem", "conditional_std", "first_lag_phase"):
        assert np.asarray(result[name]).dtype == np.float64, name
    assert all(str(status) == "ok" for status in np.atleast_1d(result["status"]))


def test_a_missing_history_window_is_refused_rather_than_silently_shifted():
    data = _rotation(n_traj=2, n_time=60, seed=13)
    analyser = CoherenceCarrierAnalyser(
        modes=[0],
        include_trace=False,
        minimum_lag_points=3,
        maximum_lag_points=4,
    )
    with pytest.raises(ValueError, match="retains history"):
        # history=0: the runtime hands no history window, so the pairs that
        # straddle a chunk boundary cannot be completed and the consumer must
        # refuse instead of shifting the lag.
        stream_record(
            analyser,
            data,
            chunking=chunks(60, [10]),
            modes=(0, 1),
            history=0,
        )
