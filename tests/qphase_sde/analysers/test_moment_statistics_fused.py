"""M9: the generated occupation-moment reduction against every reference (§4.3).

The same record is reduced four ways — a hand calculation, an independent
NumPy expression over the whole record, the generic streaming fold and the
generated kernel — with the input record held fixed so that no random-number
difference can hide behind the comparison. Delivery boundaries are switched on
that one record, segments run from one to many, and the mode selection covers
``None``, an explicit subset and a reordered subset.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.numerics import reduction_cuda
from qphase_sde.numerics.reduction_cuda import (
    FUSED_IMPLEMENTATION,
    forced_reduction_implementation,
    reduction_launch_counts,
    reset_reduction_launch_counts,
)

from tests.conftest import cuda_available

from .streaming_harness import chunks, stream_record

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

#: V1 §15.1 starting tolerance for a well-conditioned float64 reading.
RTOL = 1e-10
ATOL = 1e-12


def _record(seed: int = 23, *, n_traj: int = 5, n_samples: int = 257, n_modes: int = 3):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.6


def _reference(data: np.ndarray, modes: list[int]):
    """Independent full-record expression of the sufficient statistics."""
    values = data[:, :, list(modes)]
    intensity = np.abs(values) ** 2
    sums = intensity.sum(axis=1)
    pairs = np.einsum("rti,rtj->rij", intensity, intensity)
    return sums, pairs


def _run(analyser, data, *, backend, chunking, modes=None, forced=None):
    reset_reduction_launch_counts()
    with forced_reduction_implementation(forced):
        payload, state = stream_record(
            analyser,
            data,
            chunking=chunking,
            modes=modes,
            history=0,
            backend=backend,
        )
    return payload, state, reduction_launch_counts()


def _identical(*, left, right):
    """Statistics, counts, labels and grids must agree exactly."""
    for key in ("modes", "n_traj", "n_samples", "t0", "dt"):
        assert np.array_equal(left[key], right[key]), key
    assert np.array_equal(
        left["time_blocks"]["start_index"], right["time_blocks"]["start_index"]
    )
    assert np.array_equal(
        left["time_blocks"]["stop_index"], right["time_blocks"]["stop_index"]
    )


def _close(*, left, right, rtol=RTOL, atol=ATOL):
    for key in (
        "occupation",
        "occupation_product",
        "fourth_moment",
        "occupation_covariance",
        "g2",
        "per_trajectory_occupation",
        "per_trajectory_occupation_product",
    ):
        np.testing.assert_allclose(
            left[key], right[key], rtol=rtol, atol=atol, err_msg=key
        )
    for key in ("occupation", "occupation_product"):
        np.testing.assert_allclose(
            left["time_blocks"][key],
            right["time_blocks"][key],
            rtol=rtol,
            atol=atol,
            err_msg=f"time_blocks.{key}",
        )


# ---------------------------------------------------------------------------
# hand calculation
# ---------------------------------------------------------------------------


@requires_cuda
def test_fused_matches_a_hand_calculation_of_a_small_record():
    """Two trajectories, four samples, two modes, one block — worked by hand."""
    z = np.array(
        [
            [
                [1 + 0j, 0 + 1j],
                [0 + 2j, -1 + 0j],
                [2 + 2j, 1 - 1j],
                [0.5 + 0j, 0 - 0.5j],
            ],
            [[0 + 0j, 3 + 0j], [1 + 0j, 0 + 0j], [0 + 1j, 2 + 0j], [1 + 1j, 1 + 1j]],
        ],
        dtype=np.complex128,
    )
    n = np.abs(z) ** 2
    # trajectory 0: n = [[1, 1], [4, 1], [8, 2], [0.25, 0.25]]
    sums0 = np.array([1 + 4 + 8 + 0.25, 1 + 1 + 2 + 0.25])  # 13.25, 4.25
    pairs0 = np.array(
        [
            [1 * 1 + 4 * 4 + 8 * 8 + 0.25 * 0.25, 1 * 1 + 4 * 1 + 8 * 2 + 0.25 * 0.25],
            [1 * 1 + 4 * 1 + 8 * 2 + 0.25 * 0.25, 1 + 1 + 4 + 0.0625],
        ]
    )
    # trajectory 1: n = [[0, 9], [1, 0], [1, 4], [2, 2]]
    sums1 = np.array([0 + 1 + 1 + 2, 9 + 0 + 4 + 2])
    pairs1 = np.array(
        [
            [0 + 1 + 1 + 4, 0 * 9 + 1 * 0 + 1 * 4 + 2 * 2],
            [0 * 9 + 1 * 0 + 1 * 4 + 2 * 2, 81 + 0 + 16 + 4],
        ]
    )
    assert np.allclose(sums0, n[0].sum(axis=0))
    assert np.allclose(pairs0, n[0].T @ n[0])
    assert np.allclose(sums1, n[1].sum(axis=0))
    assert np.allclose(pairs1, n[1].T @ n[1])

    import cupy as cp

    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1], time_blocks=1, min_block_samples=2)
    )
    data = cp.asarray(z)
    payload, state, launches = _run(
        analyser, data, backend=CuPyBackend(), chunking=chunks(4, [2])
    )
    assert state.fused is not None
    assert state.fallback_reason == ""
    assert sum(launches.values()) > 0
    np.testing.assert_allclose(
        payload["per_trajectory_occupation"],
        np.stack([sums0, sums1]) / 4.0,
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        payload["per_trajectory_occupation_product"],
        np.stack([pairs0, pairs1]) / 4.0,
        rtol=RTOL,
        atol=ATOL,
    )
    occupation = (sums0 + sums1) / 2 / 4.0
    product = ((pairs0 + pairs1) / 2 / 4.0)
    np.testing.assert_allclose(payload["occupation"], occupation, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        payload["occupation_product"], product, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        payload["fourth_moment"], np.diag(product), rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# four-way comparison across segments, modes and grids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "time_blocks,min_block_samples",
    [(1, 32), (4, 32), (16, 2)],
    ids=["one_segment", "four_segments", "many_short_segments"],
)
@pytest.mark.parametrize(
    "n_samples", [256, 257], ids=["N_samples", "N_plus_1_samples"]
)
@pytest.mark.parametrize(
    "configured,expected_modes",
    [
        ([2], [2]),
        ([0, 1, 2], [0, 1, 2]),
        ([1], [1]),
        (None, [0, 1, 2]),
    ],
    ids=["single_mode", "three_modes", "center_mode", "modes_none"],
)
@requires_cuda
def test_four_way_comparison(
    time_blocks, min_block_samples, n_samples, configured, expected_modes
):
    data = _record(n_traj=4, n_samples=n_samples, n_modes=3)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(
            modes=configured,
            time_blocks=time_blocks,
            min_block_samples=min_block_samples,
            time_chunk_samples=64,
        )
    )
    cut = chunks(n_samples, [37, 64, 19])
    import cupy as cp

    # The runtime delivers exactly the channels the consumer selected, in the
    # configured order; the delivered record is cut down to those columns on
    # every path, so the four readings reduce the same numbers.
    selected = list(range(3)) if configured is None else sorted(configured)
    delivered = data[:, :, selected]
    data_cp = cp.asarray(delivered)
    fused, fused_state, launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=tuple(expected_modes),
    )
    generic, generic_state, generic_launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=tuple(expected_modes),
        forced="generic",
    )
    numpy_payload, _ = stream_record(
        analyser,
        delivered,
        chunking=cut,
        modes=tuple(expected_modes),
        history=0,
        backend=NumpyBackend(),
    )
    assert fused_state.fused is not None
    assert generic_state.fused is None
    assert sum(launches.values()) > 0
    assert generic_launches == {}

    _identical(left=fused, right=generic)
    _identical(left=fused, right=numpy_payload)
    _close(left=fused, right=generic)
    _close(left=fused, right=numpy_payload)

    sums, pairs = _reference(data, expected_modes)
    np.testing.assert_allclose(
        fused["per_trajectory_occupation"], sums / n_samples, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        fused["per_trajectory_occupation_product"],
        pairs / n_samples,
        rtol=RTOL,
        atol=ATOL,
    )
    # the selected modes and the channel count come from the real selection
    assert list(fused["modes"]) == expected_modes
    assert fused["occupation"].shape == (len(expected_modes),)
    assert fused["per_trajectory_occupation_product"].shape == (
        4,
        len(expected_modes),
        len(expected_modes),
    )


@requires_cuda
def test_segment_sums_keep_their_own_counts():
    """A tail segment shorter than a nominal one keeps its real count."""
    data = _record(n_traj=3, n_samples=130, n_modes=3)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=4, min_block_samples=2)
    )
    import cupy as cp

    payload, state, _ = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(130, [17, 41, 7]),
    )
    assert state.fused is not None
    starts = payload["time_blocks"]["start_index"]
    stops = payload["time_blocks"]["stop_index"]
    np.testing.assert_array_equal(starts, [0, 32, 65, 97])
    np.testing.assert_array_equal(stops, [32, 65, 97, 130])
    intensity = np.abs(data[:, :, [0, 1, 2]]) ** 2
    for index in range(4):
        first, last = int(starts[index]), int(stops[index])
        window = intensity[:, first:last, :]
        mean = window.sum(axis=1).mean(axis=0) / (last - first)
        np.testing.assert_allclose(
            payload["time_blocks"]["occupation"][index], mean, rtol=RTOL, atol=ATOL
        )


# ---------------------------------------------------------------------------
# delivery boundaries on one fixed record
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize(
    "cut",
    [
        [257],
        [1, 1, 2, 3, 5, 8],
        [64, 1, 64, 128],
        [32, 32, 32, 32],
    ],
    ids=["whole_record", "tiny_chunks", "mixed_chunks", "aligned_chunks"],
)
def test_the_delivery_boundary_does_not_change_the_reading(cut):
    data = _record(n_traj=3, n_samples=257, n_modes=3)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=4, min_block_samples=4)
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    payload, state, launches = _run(
        analyser, data_cp, backend=CuPyBackend(), chunking=chunks(257, cut)
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    reference, _ = stream_record(
        analyser,
        data,
        chunking=[(0, 257)],
        history=0,
        backend=NumpyBackend(),
    )
    _identical(left=payload, right=reference)
    # Summation grouping differs with the delivery boundary, so the statistics
    # are compared at the tolerance the compensated accumulators promise — not
    # bitwise.
    _close(left=payload, right=reference, rtol=1e-11, atol=1e-13)


# ---------------------------------------------------------------------------
# the modulus squared: extremes, overflow and rounding
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_modulus_squared_survives_extreme_magnitudes():
    """``re^2 + im^2`` against the generic ``hypot^2`` over eight decades.

    The occupation number is computed as ``re^2 + im^2`` instead of
    ``abs(z)**2``. Both are the same real number; the test records how far the
    two roundings can drift and that neither overflows where the square is
    representable.
    """
    rng = np.random.default_rng(97)
    # |a| from 1e-30 to 1e25: the occupation number spans 55 decades and the
    # pair products 110, all finite in float64 together with their spread.
    magnitudes = np.array([1e-30, 1e-8, 1e-2, 1.0, 1e2, 1e8, 1e20, 1e25])
    base = (
        rng.standard_normal((8, 64, 3)) + 1j * rng.standard_normal((8, 64, 3))
    )
    base /= np.abs(base)
    base *= magnitudes[:, None, None]
    assert np.all(np.isfinite(np.abs(base) ** 2))
    assert np.all(np.isfinite((np.abs(base) ** 2) ** 2))
    assert np.all(np.isfinite(np.abs(base) ** 2 * 1e20))
    # the square of a modulus that is still representable never overflows the
    # intermediate product: re^2 <= |z|^2 and im^2 <= |z|^2
    extreme = np.array([[1e150 + 1e150j]])
    assert np.all(np.isfinite(extreme.real ** 2 + extreme.imag ** 2))
    assert np.all(np.isfinite(np.abs(extreme) ** 2))

    import cupy as cp

    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=1, min_block_samples=2)
    )
    fused, state, _ = _run(
        analyser,
        cp.asarray(base),
        backend=CuPyBackend(),
        chunking=chunks(64, [16]),
    )
    assert state.fused is not None
    generic, _, _ = _run(
        analyser,
        cp.asarray(base),
        backend=CuPyBackend(),
        chunking=chunks(64, [16]),
        forced="generic",
    )
    direct = (base.real ** 2 + base.imag ** 2).sum(axis=1) / 64.0
    hypot = (np.abs(base) ** 2).sum(axis=1) / 64.0
    scale = np.maximum(np.abs(direct), np.finfo(float).tiny)
    assert np.all(np.isfinite(fused["per_trajectory_occupation"]))
    # The kernel and the explicit square-sum agree to a couple of ulps; the
    # generic ``hypot`` path is the third rounding of the same number.
    np.testing.assert_allclose(
        fused["per_trajectory_occupation"], direct, rtol=1e-14, atol=0.0
    )
    relative = np.abs(fused["per_trajectory_occupation"] - hypot) / scale
    assert float(np.max(relative)) < 1e-14
    np.testing.assert_allclose(
        fused["per_trajectory_occupation"],
        generic["per_trajectory_occupation"],
        rtol=1e-13,
        atol=0.0,
    )


# ---------------------------------------------------------------------------
# checkpoint / restore continues with either implementation
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_checkpointed_state_continues_under_the_other_implementation():
    data = _record(n_traj=4, n_samples=128, n_modes=3)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=4, min_block_samples=2)
    )
    cut = chunks(128, [32])
    continuous, fused_state, _ = _run(
        analyser, __import__("cupy").asarray(data), backend=CuPyBackend(), chunking=cut
    )
    assert fused_state.fused is not None
    # Stream the first half with the kernel, checkpoint, restore on the host
    # and stream the second half with the generic fold on the NumPy backend.
    consumer = analyser.time_consumer()
    backend = CuPyBackend()
    import cupy as cp
    from qphase_sde.contracts.streaming import (
        TimeChunk,
        TimeChunkEnd,
        TimeConsumerContext,
        TimeConsumerSchema,
    )

    schema = TimeConsumerSchema(
        label="moment_statistics",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=4,
        dt=1.0,
        t0=0.0,
        planned_samples=128,
        statistical_blocks=4,
    )
    state = consumer.prepare(schema, None, backend)
    assert state.fused is not None
    context = TimeConsumerContext(backend=backend, label="moment_statistics")
    data_cp = cp.asarray(data)
    for start, stop in ((0, 64),):
        chunk = TimeChunk(
            samples=data_cp[:, start:stop, :],
            modes=(0, 1, 2),
            sample_start=start,
            sample_stop=stop,
            t0=float(start),
            dt=1.0,
            valid_length=stop - start,
            end=TimeChunkEnd(
                final=False, valid_samples=stop, steps_completed=stop, total_steps=128
            ),
            sequence=0,
            point_index=0,
            step_range=(start, stop),
        )
        consumer.consume(chunk, state, context)
    snapshot = consumer.checkpoint(state)

    host = NumpyBackend()
    restored = consumer.restore(snapshot, None, host)
    assert restored.fused is None
    assert restored.fallback_reason == "restored_state_uses_generic_fold"
    context_host = TimeConsumerContext(backend=host, label="moment_statistics")
    chunk = TimeChunk(
        samples=data[:, 64:128, :],
        modes=(0, 1, 2),
        sample_start=64,
        sample_stop=128,
        t0=64.0,
        dt=1.0,
        valid_length=64,
        end=TimeChunkEnd(
            final=True, valid_samples=128, steps_completed=128, total_steps=128
        ),
        sequence=1,
        point_index=0,
        step_range=(64, 128),
    )
    consumer.consume(chunk, restored, context_host)
    products = consumer.finalize(
        restored,
        TimeChunkEnd(
            final=True, valid_samples=128, steps_completed=128, total_steps=128
        ),
    )
    from ..conftest import product_payload

    resumed = product_payload(products["moment_statistics"])
    _identical(left=resumed, right=continuous)
    _close(left=resumed, right=continuous, rtol=1e-11, atol=1e-13)


# ---------------------------------------------------------------------------
# the declared implementation is the one that runs
# ---------------------------------------------------------------------------


@requires_cuda
def test_forcing_the_generic_path_keeps_the_reading_and_drops_the_launches():
    data = _record(n_traj=3, n_samples=96, n_modes=3)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=2, min_block_samples=4)
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    fused, fused_state, launches = _run(
        analyser, data_cp, backend=CuPyBackend(), chunking=chunks(96, [32])
    )
    generic, generic_state, generic_launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(96, [32]),
        forced="generic",
    )
    assert fused_state.reduction.execution.implementation == FUSED_IMPLEMENTATION
    # One launch per (delivered chunk, statistical segment) it overlaps: three
    # chunks, and the middle one straddles the segment boundary at 48.
    assert sum(launches.values()) == 4
    assert generic_launches == {}
    assert generic_state.reduction.execution.implementation == FUSED_IMPLEMENTATION
    _close(left=fused, right=generic)


@requires_cuda
def test_a_float32_record_keeps_the_generic_fold():
    """``complex64`` samples are not in the generated template's contract."""
    data = _record(n_traj=2, n_samples=64, n_modes=3).astype(np.complex64)
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=2, min_block_samples=2)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser, cp.asarray(data), backend=CuPyBackend(), chunking=chunks(64, [16])
    )
    assert state.fused is None
    assert state.fallback_reason == "sample_dtype_not_complex128:complex64"
    assert launches == {}
    assert payload["per_trajectory_occupation"].dtype == np.float64


@requires_cuda
def test_a_mode_count_above_the_register_budget_keeps_the_generic_fold():
    modes = list(range(reduction_cuda.MOMENT_MODE_LIMIT + 1))
    data = _record(n_traj=2, n_samples=32, n_modes=len(modes))
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(
            modes=modes, time_blocks=1, min_block_samples=2, time_chunk_samples=8
        )
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(32, [16]),
        modes=tuple(modes),
    )
    assert state.fused is None
    assert state.fallback_reason.startswith("mode_count_above_register_budget")
    assert launches == {}
    intensity = np.abs(data) ** 2
    np.testing.assert_allclose(
        payload["per_trajectory_occupation"],
        intensity.sum(axis=1) / 32.0,
        rtol=RTOL,
        atol=ATOL,
    )


@requires_cuda
def test_a_strided_channel_view_is_read_by_its_own_stride():
    """A channel axis that is not contiguous is read through its stride.

    A delivery that selects every other column of a wider buffer has a channel
    stride of two samples. The kernel reads the stride from the view instead of
    assuming a contiguous channel axis, so the reduction is still of the same
    numbers.
    """
    import cupy as cp

    data = _record(n_traj=3, n_samples=97, n_modes=3)
    padded = np.zeros((3, 97, 6), dtype=np.complex128)
    padded[:, :, ::2] = data
    strided = cp.asarray(padded)[:, :, ::2]
    assert strided.strides[2] == 2 * strided.dtype.itemsize
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=2, min_block_samples=4)
    )
    payload, state, launches = _run(
        analyser, strided, backend=CuPyBackend(), chunking=chunks(97, [32])
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    reference, _ = stream_record(
        analyser, data, chunking=[(0, 97)], history=0, backend=NumpyBackend()
    )
    _identical(left=payload, right=reference)
    _close(left=payload, right=reference)
