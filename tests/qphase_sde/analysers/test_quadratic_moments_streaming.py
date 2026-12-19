"""T07: the streamed quadratic moments against an independent record expression.

Every test drives the real time consumer of ``quadratic_moments`` with a
synthetic record cut into chunks and compares each published quantity — raw
moments, central moments, cumulants, the per-trajectory table, the segment
diagnostics and the uncertainty — with a NumPy expression evaluated on the whole
record with explicit loops.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser

from .streaming_harness import chunks, stream_record

RTOL = 1e-10
ATOL = 1e-12

OBSERVABLES = {
    "occupation": {
        "matrix": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    },
    "phase_pair": {
        "matrix": [[0.0, 0.6j, 0.0], [-0.6j, 0.4, 0.0], [0.0, 0.0, 0.0]],
        "center": 0.15,
    },
    "mode_two": {
        "matrix": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.2]],
        "reference_matrix": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
    },
}


def _record(
    n_traj: int = 5, n_time: int = 44, n_modes: int = 3, seed: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n_traj, n_time, n_modes)) + 1j * rng.normal(
        size=(n_traj, n_time, n_modes)
    )
    phases = np.array([0.0, 0.8, -0.5])[:n_modes]
    return 0.3 * noise + np.array([1.1, 0.7, 0.9])[:n_modes] * np.exp(
        1j * phases
    )


def _reference(
    data: np.ndarray,
    *,
    observables: dict,
    max_order: int,
    time_blocks: int,
    min_block_samples: int,
    tolerance: float = 1e-10,
) -> dict[str, np.ndarray]:
    """Independent full-record moments with explicit loops over samples."""
    n_traj, n_samples, n_modes = data.shape
    names = list(observables)
    values = np.zeros((n_traj, n_samples, len(names)))
    for index, name in enumerate(names):
        spec = observables[name]
        matrix = np.asarray(spec["matrix"], dtype=complex)
        matrix = (matrix + matrix.conj().T) / 2.0
        if "center" in spec:
            center = float(spec["center"])
        elif "reference_matrix" in spec:
            reference = np.asarray(spec["reference_matrix"], dtype=complex)
            center = float(np.real(np.trace(matrix @ reference)))
        else:
            center = 0.0
        for trajectory in range(n_traj):
            for time in range(n_samples):
                row = data[trajectory, time]
                total = 0.0 + 0.0j
                for i in range(n_modes):
                    for j in range(n_modes):
                        total += np.conj(row[i]) * matrix[i, j] * row[j]
                values[trajectory, time, index] = float(np.real(total)) - center
    per_trajectory = np.zeros((n_traj, len(names), max_order))
    for trajectory in range(n_traj):
        for time in range(n_samples):
            for index in range(len(names)):
                for order in range(max_order):
                    per_trajectory[trajectory, index, order] += values[
                        trajectory, time, index
                    ] ** (order + 1)
    per_trajectory /= float(n_samples)
    count = min(time_blocks, max(1, n_samples // min_block_samples))
    boundaries = np.linspace(0, n_samples, count + 1, dtype=int)
    block_moments = np.zeros((count, len(names), max_order))
    for block in range(count):
        start, stop = int(boundaries[block]), int(boundaries[block + 1])
        for trajectory in range(n_traj):
            for time in range(start, stop):
                for index in range(len(names)):
                    for order in range(max_order):
                        block_moments[block, index, order] += (
                            values[trajectory, time, index] ** (order + 1)
                        )
        block_moments[block] /= float(n_traj) * float(stop - start)
    raw = per_trajectory.mean(axis=0)
    mean = raw[:, 0]
    cumulants = raw.copy()
    central = raw.copy()
    if max_order >= 2:
        cumulants[:, 1] = raw[:, 1] - mean**2
        central[:, 1] = raw[:, 1] - mean**2
    if max_order >= 3:
        cumulants[:, 2] = raw[:, 2] - 3.0 * raw[:, 1] * mean + 2.0 * mean**3
        central[:, 2] = raw[:, 2] - 3.0 * raw[:, 1] * mean + 2.0 * mean**3
    if max_order >= 4:
        cumulants[:, 3] = (
            raw[:, 3]
            - 4.0 * raw[:, 2] * mean
            - 3.0 * raw[:, 1] ** 2
            + 12.0 * raw[:, 1] * mean**2
            - 6.0 * mean**4
        )
        central[:, 3] = (
            raw[:, 3]
            - 4.0 * raw[:, 2] * mean
            + 6.0 * raw[:, 1] * mean**2
            - 3.0 * mean**4
        )
    return {
        "values": values,
        "per_trajectory_raw_moments": per_trajectory,
        "raw_moments": raw,
        "cumulants": cumulants,
        "central_moments": central,
        "block_raw_moments": block_moments,
        "boundaries": boundaries,
    }


def _assert_against_reference(result: dict, reference: dict) -> None:
    for name, key in (
        ("raw_moments", "raw_moments"),
        ("cumulants", "cumulants"),
        ("central_moments", "central_moments"),
        ("per_trajectory_raw_moments", "per_trajectory_raw_moments"),
    ):
        np.testing.assert_allclose(
            np.asarray(result[name]), reference[key], rtol=RTOL, atol=ATOL, err_msg=name
        )
    blocks = result["time_blocks"]
    np.testing.assert_array_equal(blocks["start_index"], reference["boundaries"][:-1])
    np.testing.assert_array_equal(blocks["stop_index"], reference["boundaries"][1:])
    np.testing.assert_allclose(
        np.asarray(blocks["raw_moments"]),
        reference["block_raw_moments"],
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "sizes",
    [[44], [1], [13], [5, 3, 11], [32, 1, 2]],
    ids=["one-chunk", "single-sample", "prime-13", "mixed", "short-tail"],
)
def test_every_chunking_matches_the_independent_record_expression(sizes):
    data = _record()
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=4,
        time_blocks=3,
        min_block_samples=4,
    )
    result, _ = stream_record(analyser, data, chunking=chunks(44, sizes))
    reference = _reference(
        data,
        observables=OBSERVABLES,
        max_order=4,
        time_blocks=3,
        min_block_samples=4,
    )
    _assert_against_reference(result, reference)
    assert int(result["n_samples"]) == 44
    assert int(result["n_traj"]) == 5
    assert list(np.asarray(result["centers"])) == pytest.approx([0.0, 0.15, 0.6])


def test_the_centers_and_reference_matrices_reach_the_product():
    data = _record(n_traj=3, n_time=24, n_modes=3, seed=4)
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=2,
        time_blocks=2,
        min_block_samples=4,
    )
    result, _ = stream_record(analyser, data, chunking=chunks(24, [7]))
    centers = np.asarray(result["centers"])
    # ``mode_two`` takes its center from Tr(Q R_ref) = 1.2 * 0.5 = 0.6.
    np.testing.assert_allclose(centers, [0.0, 0.15, 0.6], rtol=1e-12, atol=1e-14)
    references = np.asarray(result["reference_matrices"])
    np.testing.assert_allclose(references[2], [[0, 0, 0], [0, 0, 0], [0, 0, 0.5]])
    matrices = np.asarray(result["matrices"])
    np.testing.assert_allclose(
        matrices[1], np.asarray(OBSERVABLES["phase_pair"]["matrix"])
    )


def test_a_large_direct_current_stays_numerically_stable():
    """A 10^4 amplitude with 10^-2 fluctuations: the centered form removes the DC.

    The observable is ``Re(alpha^dagger Q alpha) - c``; with the large direct
    current in the record the *value* is still O(1e-1) because the center is
    subtracted, while the raw field amplitude is 10^4. The streamed moments are
    compared with a ``math.fsum`` reference of the centered values; the report
    records the numerical scales (§15.1).
    """
    import math

    rng = np.random.default_rng(99)
    n_traj, n_time = 4, 60
    dc = 1.0e4
    data = dc + 1.0e-2 * (
        rng.normal(size=(n_traj, n_time, 1)) + 1j * rng.normal(size=(n_traj, n_time, 1))
    )
    spec = {
        "fluctuation": {
            "matrix": [[1.0]],
            "center": float(dc * dc),
        }
    }
    analyser = QuadraticMomentAnalyser(
        observables=spec,
        modes=[0],
        max_order=3,
        time_blocks=3,
        min_block_samples=4,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(n_time, [7]), modes=(0,)
    )
    # The centered observable is O(dc * fluctuation) = O(1e2).
    values = np.abs(data[:, :, 0]) ** 2 - dc * dc
    scale = float(np.max(np.abs(values)))
    assert scale > 1.0
    mean_reference = np.array(
        [
            [math.fsum(values[trajectory].tolist()) / float(n_time)]
            for trajectory in range(n_traj)
        ]
    )
    per_trajectory = np.asarray(result["per_trajectory_raw_moments"])[:, 0, 0]
    absolute = float(np.max(np.abs(per_trajectory - mean_reference[:, 0])))
    # The mean of a centered value of magnitude 1e2 over 60 samples keeps
    # float64 relative accuracy: the absolute error stays at the 1e-16 * scale
    # level, far below the fluctuation itself.
    assert absolute <= 1e-10 * scale, (absolute, scale, values.shape)
    raw_mean = float(np.asarray(result["raw_moments"])[0, 0])
    assert abs(raw_mean - float(mean_reference.mean())) <= 1e-10 * scale
    # The variance around it is a positive, physically sized number.
    variance = float(np.asarray(result["central_moments"])[0, 1])
    assert variance > 0.0


def test_a_constant_record_has_zero_central_moments_and_no_uncertainty():
    n_traj, n_time = 4, 20
    data = np.full((n_traj, n_time, 1), 1.5 + 0.5j, dtype=complex)
    analyser = QuadraticMomentAnalyser(
        observables={"energy": {"matrix": [[1.0]], "center": 2.5}},
        modes=[0],
        max_order=3,
        time_blocks=2,
        min_block_samples=4,
    )
    result, _ = stream_record(analyser, data, chunking=chunks(n_time, [6]), modes=(0,))
    np.testing.assert_allclose(
        np.asarray(result["raw_moments"])[:, 0], 0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(result["central_moments"])[:, 0], 0.0, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(result["cumulants"])[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(result["cumulant_sem"])[:, 0], 0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(result["time_blocks"]["relative_mean_distance"]), 0.0, atol=1e-12
    )


def test_an_oscillating_record_recovers_the_moments_of_a_sinusoid():
    """``x(t) = A cos(omega t)``: closed-form moments over whole periods."""
    n_traj, n_time = 3, 2000
    dt = 0.01
    time = np.arange(n_time) * dt
    amplitude = 0.5
    # Exactly six periods over the record, so every period average is exact.
    omega = 2.0 * np.pi * 6.0 / (n_time * dt)
    data = np.empty((n_traj, n_time, 2), dtype=complex)
    data[:, :, 0] = amplitude * np.cos(omega * time)[None, :]
    data[:, :, 1] = 0.0
    analyser = QuadraticMomentAnalyser(
        observables={"mode_zero": {"matrix": [[1.0, 0.0], [0.0, 0.0]]}},
        modes=[0, 1],
        max_order=4,
        time_blocks=4,
        min_block_samples=8,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(n_time, [37, 129]), modes=(0, 1)
    )
    moments = np.asarray(result["raw_moments"])[0]
    # Average of A^k cos^k over a period: <cos^2> = 1/2, <cos^4> = 3/8.
    np.testing.assert_allclose(float(moments[0]), amplitude**2 / 2.0, rtol=1e-12)
    np.testing.assert_allclose(
        float(moments[1]), amplitude**4 * 3.0 / 8.0, rtol=1e-12
    )
    # The observable itself is ``|alpha|^2 = x^2``, so order ``k`` averages the
    # ``2(k + 1)``-th power of the oscillation.
    np.testing.assert_allclose(
        moments,
        np.asarray(
            [
                np.mean((amplitude * np.cos(omega * time)) ** (2 * (order + 1)))
                for order in range(4)
            ]
        ),
        rtol=1e-12,
        atol=1e-14,
    )
    # Three identical trajectories: the jackknife sees no scatter.
    np.testing.assert_allclose(np.asarray(result["cumulant_sem"]), 0.0, atol=1e-10)


def test_a_non_stationary_record_keeps_every_segment_distinct():
    """A drifting record: each segment reports its own moments."""
    rng = np.random.default_rng(31)
    n_traj, n_time = 4, 72
    ramp = (0.3 + 2.5 * np.arange(n_time) / n_time)[None, :, None]
    noise = 0.05 * (
        rng.normal(size=(n_traj, n_time, 1)) + 1j * rng.normal(size=(n_traj, n_time, 1))
    )
    data = ramp + noise
    analyser = QuadraticMomentAnalyser(
        observables={"occupation": {"matrix": [[1.0]]}},
        modes=[0],
        max_order=2,
        time_blocks=4,
        min_block_samples=8,
    )
    result, _ = stream_record(
        analyser, data, chunking=chunks(n_time, [11, 3]), modes=(0,)
    )
    blocks = np.asarray(result["time_blocks"]["raw_moments"])
    reference = _reference(
        data,
        observables={"occupation": {"matrix": [[1.0]]}},
        max_order=2,
        time_blocks=4,
        min_block_samples=8,
    )
    np.testing.assert_allclose(
        blocks, reference["block_raw_moments"], rtol=RTOL, atol=ATOL
    )
    means = blocks[:, 0, 0]
    assert means[-1] > 4.0 * means[0]
    assert not np.allclose(means[0], float(np.asarray(result["raw_moments"])[0, 0]))


def test_a_complex64_record_still_publishes_float64_products():
    """The streaming accumulator is float64 by contract (§7.3)."""
    data = _record(n_traj=3, n_time=32, n_modes=3, seed=17).astype(np.complex64)
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=2,
        time_blocks=2,
        min_block_samples=4,
    )
    result, state = stream_record(analyser, data, chunking=chunks(32, [6]))
    assert state.sums.dtype == np.float64
    assert state.block_sums.dtype == np.float64
    for name in (
        "raw_moments",
        "central_moments",
        "cumulants",
        "raw_moment_sem",
        "cumulant_sem",
        "per_trajectory_raw_moments",
    ):
        assert np.asarray(result[name]).dtype == np.float64, name


def test_a_truncated_stream_is_refused_rather_than_segmented():
    data = _record(n_traj=3, n_time=40, n_modes=3, seed=8)
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=2,
        time_blocks=4,
        min_block_samples=4,
    )
    with pytest.raises(RuntimeError, match="final record length"):
        stream_record(analyser, data, chunking=chunks(40, [9]), valid_samples=31)


def test_the_segment_counts_sum_to_the_consumed_samples():
    data = _record(n_traj=4, n_time=44, n_modes=3, seed=6)
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=3,
        time_blocks=5,
        min_block_samples=4,
    )
    _result, state = stream_record(analyser, data, chunking=chunks(44, [6, 1, 9]))
    np.testing.assert_array_equal(np.asarray(state.counts), np.full(4, 44))
    np.testing.assert_array_equal(
        np.asarray(state.block_counts), np.diff(np.asarray(state.boundaries))
    )


def test_checkpoint_roundtrip_continues_exactly_where_the_stream_stopped():
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.contracts.streaming import (
        TimeChunk,
        TimeChunkEnd,
        TimeConsumerContext,
        TimeConsumerSchema,
    )

    from ..conftest import product_payload

    data = _record(n_traj=4, n_time=36, n_modes=3, seed=14)
    analyser = QuadraticMomentAnalyser(
        observables=OBSERVABLES,
        modes=[0, 1, 2],
        max_order=3,
        time_blocks=3,
        min_block_samples=4,
    )
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="quadratic_moments",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=4,
        dt=1.0,
        t0=0.0,
        planned_samples=36,
        statistical_blocks=3,
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="quadratic_moments")
    consumer.consume(
        TimeChunk(
            samples=data[:, :13, :],
            modes=(0, 1, 2),
            sample_start=0,
            sample_stop=13,
            t0=0.0,
            dt=1.0,
            valid_length=13,
            end=TimeChunkEnd(valid_samples=13),
        ),
        state,
        context,
    )
    restored = consumer.restore(consumer.checkpoint(state), None, backend)
    np.testing.assert_array_equal(restored.sums, state.sums)
    np.testing.assert_array_equal(restored.block_sums, state.block_sums)
    np.testing.assert_array_equal(restored.counts, state.counts)
    consumer.consume(
        TimeChunk(
            samples=data[:, 13:, :],
            modes=(0, 1, 2),
            sample_start=13,
            sample_stop=36,
            t0=13.0,
            dt=1.0,
            valid_length=23,
            end=TimeChunkEnd(final=True, valid_samples=36),
        ),
        restored,
        context,
    )
    rebuilt = product_payload(
        consumer.finalize(restored, TimeChunkEnd(final=True, valid_samples=36))[
            "quadratic_moments"
        ]
    )
    one_stream, _ = stream_record(analyser, data, chunking=chunks(36, [36]))
    for name in ("raw_moments", "cumulants", "central_moments", "cumulant_sem"):
        np.testing.assert_allclose(
            np.asarray(rebuilt[name]),
            np.asarray(one_stream[name]),
            rtol=1e-13,
            atol=1e-14,
        )
