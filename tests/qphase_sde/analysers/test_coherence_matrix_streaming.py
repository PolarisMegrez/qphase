"""T07: the streamed coherence matrix against an independent record expression.

Every test drives the real time consumer of ``coherence_matrix`` with a
synthetic record cut into chunks and compares each published quantity with a
NumPy expression evaluated on the whole record with explicit loops — not with
the materialized path of the analyser, which shares the post-processing.

The record carries a non-zero imaginary part on purpose: the matrix element is
``alpha_i conj(alpha_j)``, so accumulating ``conj(alpha_i) alpha_j`` instead
would transpose the matrix and *reverse the phase* of every off-diagonal
element, which a real symmetric record could not detect.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser

from .streaming_harness import chunks, stream_record

RTOL = 1e-10
ATOL = 1e-12

#: A record with a coherent amplitude and a non-zero phase difference between
#: the modes, so every off-diagonal element has a substantial imaginary part.
def _record(
    n_traj: int = 6, n_time: int = 48, n_modes: int = 3, seed: int = 5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n_traj, n_time, n_modes)) + 1j * rng.normal(
        size=(n_traj, n_time, n_modes)
    )
    phases = np.array([0.0, 0.7, -1.1])[:n_modes]
    amplitude = np.array([1.4, 0.9, 0.6])[:n_modes]
    coherent = amplitude * np.exp(1j * phases)
    return 0.25 * noise + coherent[None, None, :]


def _reference(
    data: np.ndarray, *, time_blocks: int, min_block_samples: int
) -> dict[str, np.ndarray]:
    """Independent full-record expression with explicit time and pair loops."""
    n_traj, n_samples, n_modes = data.shape
    matrix = np.zeros((n_traj, n_modes, n_modes), dtype=complex)
    amplitude = np.zeros((n_traj, n_modes), dtype=complex)
    for trajectory in range(n_traj):
        for time in range(n_samples):
            row = data[trajectory, time]
            amplitude[trajectory] += row
            for i in range(n_modes):
                for j in range(n_modes):
                    matrix[trajectory, i, j] += row[i] * np.conj(row[j])
    per_trajectory = matrix / float(n_samples)
    per_trajectory_mean = amplitude / float(n_samples)
    count = min(time_blocks, max(1, n_samples // min_block_samples))
    boundaries = np.linspace(0, n_samples, count + 1, dtype=int)
    block_matrices = np.zeros((count, n_modes, n_modes), dtype=complex)
    for block in range(count):
        start, stop = int(boundaries[block]), int(boundaries[block + 1])
        window = data[:, start:stop, :]
        for trajectory in range(n_traj):
            for time in range(window.shape[1]):
                row = window[trajectory, time]
                for i in range(n_modes):
                    for j in range(n_modes):
                        block_matrices[block, i, j] += row[i] * np.conj(row[j])
        block_matrices[block] /= float(n_traj) * float(stop - start)
    raw = per_trajectory.mean(axis=0)
    hermitian = (raw + raw.conj().T) / 2.0
    mean_amplitude = per_trajectory_mean.mean(axis=0)
    connected = hermitian - np.outer(mean_amplitude, mean_amplitude.conj())
    connected = (connected + connected.conj().T) / 2.0
    trace = float(np.real(np.trace(hermitian)))
    eigenvalues = np.linalg.eigvalsh(hermitian)
    normalized_eigenvalues = np.clip(eigenvalues / trace, 0.0, None)
    normalized_eigenvalues /= normalized_eigenvalues.sum()
    purity = float(np.sum(normalized_eigenvalues**2))
    return {
        "per_trajectory_matrix": per_trajectory,
        "per_trajectory_mean_amplitude": per_trajectory_mean,
        "matrix": hermitian,
        "mean_amplitude": mean_amplitude,
        "connected_matrix": connected,
        "trace": np.asarray(trace),
        "eigenvalues": eigenvalues,
        "normalized_eigenvalues": normalized_eigenvalues,
        "purity": np.asarray(purity),
        "effective_rank": np.asarray(1.0 / purity),
        "principal_fraction": np.asarray(np.max(normalized_eigenvalues)),
        "minimum_eigenvalue": np.asarray(np.min(eigenvalues)),
        "block_matrices": block_matrices,
        "boundaries": boundaries,
    }


def _assert_against_reference(result: dict, reference: dict) -> None:
    for name in (
        "per_trajectory_matrix",
        "per_trajectory_mean_amplitude",
        "matrix",
        "mean_amplitude",
        "connected_matrix",
        "trace",
        "eigenvalues",
        "normalized_eigenvalues",
        "purity",
        "effective_rank",
        "principal_fraction",
        "minimum_eigenvalue",
    ):
        np.testing.assert_allclose(
            np.asarray(result[name]),
            reference[name],
            rtol=RTOL,
            atol=ATOL,
            err_msg=name,
        )
    blocks = result["time_blocks"]
    np.testing.assert_array_equal(blocks["start_index"], reference["boundaries"][:-1])
    np.testing.assert_array_equal(blocks["stop_index"], reference["boundaries"][1:])
    # The published block matrix is Hermitian-projected and averages over the
    # trajectories and the samples of its segment.
    published = np.asarray(blocks["matrix"])
    for index, item in enumerate(published):
        np.testing.assert_allclose(
            item, reference["block_matrices"][index], rtol=RTOL, atol=ATOL
        )


@pytest.mark.parametrize(
    "sizes",
    [[48], [1], [7], [5, 3, 11], [16, 1, 2], [40, 8]],
    ids=["one-chunk", "single-sample", "prime-7", "mixed", "short-tail", "long"],
)
def test_every_chunking_matches_the_independent_record_expression(sizes):
    data = _record()
    analyser = CoherenceMatrixAnalyser(
        modes=[0, 1, 2], time_blocks=4, min_block_samples=4
    )
    result, _ = stream_record(analyser, data, chunking=chunks(48, sizes))
    reference = _reference(data, time_blocks=4, min_block_samples=4)
    _assert_against_reference(result, reference)
    assert int(result["n_traj"]) == 6
    assert int(result["n_samples"]) == 48


def test_the_conjugation_direction_carries_the_physical_phase():
    """``alpha_i conj(alpha_j)``: the phase of the element is ``phi_i - phi_j``."""
    n_traj, n_time = 3, 24
    phi0, phi1 = 0.4, -0.9
    data = np.empty((n_traj, n_time, 2), dtype=complex)
    data[:, :, 0] = 1.3 * np.exp(1j * phi0)
    data[:, :, 1] = 0.8 * np.exp(1j * phi1)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=1, min_block_samples=2)
    result, _ = stream_record(analyser, data, chunking=chunks(n_time, [5, 2]))
    matrix = np.asarray(result["matrix"])
    expected = 1.3 * 0.8 * np.exp(1j * (phi0 - phi1))
    np.testing.assert_allclose(matrix[0, 1], expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        matrix[1, 0], expected.conjugate(), rtol=1e-12, atol=1e-14
    )
    # The record is complex: the imaginary part is substantial and the
    # transposed accumulator would flip its sign.
    assert abs(matrix[0, 1].imag) > 0.4
    assert not np.isclose(matrix[0, 1], matrix[0, 1].conj())


def test_the_per_trajectory_matrix_and_amplitude_are_time_means():
    data = _record(n_traj=4, n_time=30, n_modes=2, seed=9)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=2, min_block_samples=4)
    result, _ = stream_record(analyser, data, chunking=chunks(30, [4]))
    per_trajectory = np.asarray(result["per_trajectory_matrix"])
    amplitude = np.asarray(result["per_trajectory_mean_amplitude"])
    # Direct definition: the time mean of the outer product, per trajectory.
    expected = np.einsum("rti,rtj->rij", data, data.conj()) / float(data.shape[1])
    np.testing.assert_allclose(per_trajectory, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        amplitude, data.sum(axis=1) / float(data.shape[1]), rtol=RTOL, atol=ATOL
    )


def test_a_single_trajectory_keeps_undefined_uncertainty_as_nan():
    data = _record(n_traj=1, n_time=32, n_modes=2, seed=3)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=2, min_block_samples=4)
    result, _ = stream_record(analyser, data, chunking=chunks(32, [9]))
    assert np.all(np.isnan(np.asarray(result["matrix_sem"])))
    assert np.all(np.isnan(np.asarray(result["matrix_sem_real"])))
    assert np.isnan(float(result["purity_sem"]))
    assert np.allclose(np.asarray(result["purity_ci"]), np.nan, equal_nan=True)
    assert result["uncertainty"]["available"] in {False, np.bool_(False)}
    assert int(result["uncertainty"]["n_independent"]) == 1
    reference = _reference(data, time_blocks=2, min_block_samples=4)
    np.testing.assert_allclose(
        np.asarray(result["matrix"]), reference["matrix"], rtol=RTOL, atol=ATOL
    )


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
def test_a_zero_record_reports_a_nonpositive_trace_instead_of_dividing():
    data = np.zeros((3, 24, 2), dtype=complex)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=2, min_block_samples=4)
    result, _ = stream_record(analyser, data, chunking=chunks(24, [7]))
    assert result["purity_status"] == "nonpositive_trace"
    assert np.isnan(float(result["purity"]))
    assert np.isnan(float(result["effective_rank"]))
    assert np.all(np.isnan(np.asarray(result["normalized_matrix"])))
    assert np.all(np.isnan(np.asarray(result["first_order_coherence"])))
    # The raw matrix is still reported and is exactly zero.
    assert np.allclose(np.asarray(result["matrix"]), 0.0)
    assert float(result["trace"]) == 0.0


def test_a_constant_record_keeps_a_unit_norm_first_order_coherence():
    n_traj, n_time = 4, 20
    data = np.empty((n_traj, n_time, 2), dtype=complex)
    data[:, :, 0] = 1.0
    data[:, :, 1] = 1.0j
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=2, min_block_samples=4)
    result, _ = stream_record(analyser, data, chunking=chunks(n_time, [3]))
    coherence = np.asarray(result["first_order_coherence"])
    np.testing.assert_allclose(
        coherence, np.asarray([[1.0, -1.0j], [1.0j, 1.0]]), rtol=1e-12, atol=1e-14
    )
    # A constant record has one non-zero eigenvalue: purity one, rank one.
    np.testing.assert_allclose(float(result["purity"]), 1.0, rtol=1e-12)
    np.testing.assert_allclose(float(result["effective_rank"]), 1.0, rtol=1e-12)
    np.testing.assert_allclose(float(result["spectral_entropy"]), 0.0, atol=1e-12)


def test_a_non_stationary_record_keeps_every_segment_distinct():
    """A drifting record: each segment carries its own matrix, none averaged."""
    rng = np.random.default_rng(23)
    n_traj, n_time = 4, 80
    time = np.arange(n_time)
    ramp = (0.2 + 2.0 * time / n_time)[None, :, None]
    phases = np.array([0.0, 0.9])[None, None, :]
    noise = 0.05 * (
        rng.normal(size=(n_traj, n_time, 2)) + 1j * rng.normal(size=(n_traj, n_time, 2))
    )
    data = ramp * np.exp(1j * phases) + noise
    analyser = CoherenceMatrixAnalyser(
        modes=[0, 1], time_blocks=4, min_block_samples=8
    )
    result, _ = stream_record(analyser, data, chunking=chunks(n_time, [13, 5]))
    reference = _reference(data, time_blocks=4, min_block_samples=8)
    _assert_against_reference(result, reference)
    published = np.asarray(result["time_blocks"]["matrix"])
    # The trace grows with the ramp, so the segments are really different and
    # the published blocks are the per-segment matrices rather than the record
    # average.
    traces = np.real(np.trace(published, axis1=1, axis2=2))
    assert traces[-1] > 4.0 * traces[0]
    assert not np.allclose(published[0], np.asarray(result["matrix"]), rtol=1e-3)
    np.testing.assert_allclose(
        np.asarray(result["time_blocks"]["trace"]), traces, rtol=1e-12
    )


def test_a_complex64_record_still_publishes_complex128_products():
    """The streaming accumulator is complex128 by contract (§7.3)."""
    data = _record(n_traj=3, n_time=32, n_modes=2, seed=19).astype(np.complex64)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=2, min_block_samples=4)
    result, state = stream_record(analyser, data, chunking=chunks(32, [7]))
    assert state.matrix_sum.dtype == np.complex128
    assert state.amplitude_sum.dtype == np.complex128
    for name in (
        "matrix",
        "mean_amplitude",
        "per_trajectory_matrix",
        "connected_matrix",
    ):
        assert np.asarray(result[name]).dtype == np.complex128, name
    for name in ("eigenvalues", "purity", "trace", "matrix_sem"):
        assert np.asarray(result[name]).dtype == np.float64, name


def test_a_truncated_stream_is_refused_rather_than_segmented():
    data = _record(n_traj=3, n_time=40, n_modes=2, seed=8)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=4, min_block_samples=4)
    with pytest.raises(RuntimeError, match="final record length"):
        stream_record(analyser, data, chunking=chunks(40, [9]), valid_samples=30)


def test_the_segment_counts_must_match_the_planned_segments():
    data = _record(n_traj=3, n_time=40, n_modes=2, seed=8)
    analyser = CoherenceMatrixAnalyser(modes=[0, 1], time_blocks=4, min_block_samples=4)
    result, state = stream_record(analyser, data, chunking=chunks(40, [9]))
    counts = np.asarray(state.block_counts)
    boundaries = np.asarray(state.boundaries)
    np.testing.assert_array_equal(counts, np.diff(boundaries))
    assert int(np.sum(counts)) == 40


def test_checkpoint_roundtrip_continues_exactly_where_the_stream_stopped():
    data = _record(n_traj=4, n_time=36, n_modes=3, seed=12)
    analyser = CoherenceMatrixAnalyser(
        modes=[0, 1, 2], time_blocks=3, min_block_samples=4
    )
    consumer = analyser.time_consumer()
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.contracts.streaming import (
        TimeChunk,
        TimeChunkEnd,
        TimeConsumerContext,
        TimeConsumerSchema,
    )

    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label="coherence_matrix",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=4,
        dt=1.0,
        t0=0.0,
        planned_samples=36,
        statistical_blocks=3,
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="coherence_matrix")
    first = TimeChunk(
        samples=data[:, :17, :],
        modes=(0, 1, 2),
        sample_start=0,
        sample_stop=17,
        t0=0.0,
        dt=1.0,
        valid_length=17,
        end=TimeChunkEnd(valid_samples=17),
    )
    consumer.consume(first, state, context)
    snapshot = consumer.checkpoint(state)
    restored = consumer.restore(snapshot, None, backend)
    for name in ("matrix_sum", "matrix_error", "amplitude_sum", "block_matrix_sum"):
        np.testing.assert_array_equal(getattr(restored, name), getattr(state, name))
    np.testing.assert_array_equal(restored.counts, state.counts)
    np.testing.assert_array_equal(restored.block_counts, state.block_counts)
    second = TimeChunk(
        samples=data[:, 17:, :],
        modes=(0, 1, 2),
        sample_start=17,
        sample_stop=36,
        t0=17.0,
        dt=1.0,
        valid_length=19,
        end=TimeChunkEnd(final=True, valid_samples=36),
    )
    consumer.consume(second, restored, context)
    resumed = consumer.finalize(restored, TimeChunkEnd(final=True, valid_samples=36))
    one_stream, _ = stream_record(analyser, data, chunking=chunks(36, [36]))
    from ..conftest import product_payload

    rebuilt = product_payload(resumed["coherence_matrix"])
    for name in ("matrix", "mean_amplitude", "purity", "purity_sem", "matrix_sem"):
        np.testing.assert_allclose(
            np.asarray(rebuilt[name]),
            np.asarray(one_stream[name]),
            rtol=1e-13,
            atol=1e-14,
        )
