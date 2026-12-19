"""M12 §7.1: observation / segment / precision rows of the acceptance matrix.

The cases here close the rows that the M9–M11 suites did not pin down on their
own, always on one fixed input record with only the consumer path switched:

* a channel whose term list repeats the very same term, and a product whose
  factor list repeats the very same factor — both must be evaluated once and
  counted as often as they are declared;
* explicit positive and negative coefficients that have to add to the declared
  value;
* the shared anchor grid: a lag-zero channel of an instance whose largest lag
  is two reads ``S - 2`` anchors, a lag-one channel of an instance with ``N + 1``
  samples reads exactly ``N``;
* a two-mode stream (never the paper's three modes) with a single term;
* one-sample chunks (``chunk`` length 1), which deliver exactly one new anchor
  per call once history is complete;
* a complex64 record, which must keep the generic fold and still accumulate in
  double precision;
* the published labels, units, grids and dtypes of both production plugins.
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
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)
from qphase_sde.numerics.reduction_cuda import (
    forced_reduction_implementation,
    reduction_launch_counts,
    reset_reduction_launch_counts,
)

from tests.conftest import cuda_available

from ..conftest import product_payload
from .streaming_harness import chunks, stream_record

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

RTOL = 1e-10
ATOL = 1e-12


def _record(seed: int = 73, *, n_traj: int = 3, n_samples: int = 73, n_modes: int = 2):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.45


def _magnitude_term(j: int, scale: float) -> dict:
    return dict(
        factors=[dict(mode=j, conjugate=True), dict(mode=j)],
        scale=scale,
        part="real",
    )


def _run(analyser, data, *, backend, chunking, modes, history=0, forced=None):
    reset_reduction_launch_counts()
    with forced_reduction_implementation(forced):
        payload, state = stream_record(
            analyser,
            data,
            chunking=chunking,
            modes=modes,
            history=history,
            backend=backend,
        )
    return payload, state, reduction_launch_counts()


def _consumer(analyser, data, *, modes, chunking, blocks, backend=None):
    """Drive one consumer over the whole record and return payload + product."""
    consumer = analyser.time_consumer()
    backend = NumpyBackend() if backend is None else backend
    label = str(analyser.name)
    samples = int(data.shape[1])
    schema = TimeConsumerSchema(
        label=label,
        modes=tuple(modes),
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=0.25,
        t0=1.5,
        planned_samples=samples,
        statistical_blocks=int(blocks),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label=label)
    for sequence, (start, stop) in enumerate(chunking):
        chunk = TimeChunk(
            samples=data[:, start:stop, :],
            modes=tuple(modes),
            sample_start=start,
            sample_stop=stop,
            t0=1.5 + start * 0.25,
            dt=0.25,
            valid_length=stop - start,
            end=TimeChunkEnd(
                final=stop >= samples,
                steps_completed=stop,
                total_steps=samples,
                valid_samples=stop,
            ),
            sequence=sequence,
            point_index=0,
            step_range=(start, stop),
        )
        consumer.consume(chunk, state, context)
    end = TimeChunkEnd(
        final=True,
        steps_completed=samples,
        total_steps=samples,
        valid_samples=samples,
    )
    product = consumer.finalize(state, end)[label]
    return product_payload(product), product


# ---------------------------------------------------------------------------
# repeated terms and repeated factors
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_repeated_term_and_a_repeated_factor_are_each_counted():
    """Two identical term entries add twice; ``z1 * z1`` is one squared product."""
    import cupy as cp

    data = _record(n_traj=3, n_samples=73, n_modes=2)
    single = _magnitude_term(0, 0.75)
    observables = {
        "once": [single],
        "twice": [dict(single), dict(single)],
        "negative": [_magnitude_term(0, -0.75)],
        "square": [dict(factors=[dict(mode=1), dict(mode=1)], scale=0.5, part="real")],
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    data_cp = cp.asarray(data)
    cut = chunks(73, [16, 9])
    fused, state, launches = _run(
        analyser, data_cp, backend=CuPyBackend(), chunking=cut, modes=(0, 1)
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    generic, _, generic_launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1),
        forced="generic",
    )
    assert generic_launches == {}
    numpy_payload, _ = stream_record(
        analyser, data, chunking=cut, modes=(0, 1), backend=NumpyBackend()
    )

    intensity = np.abs(data[:, :, 0]) ** 2
    reference = np.stack(
        [
            0.75 * intensity.sum(axis=1),
            1.5 * intensity.sum(axis=1),
            -0.75 * intensity.sum(axis=1),
            0.5 * (data[:, :, 1] ** 2).real.sum(axis=1),
        ],
        axis=-1,
    )
    for payload in (fused, generic, numpy_payload):
        np.testing.assert_allclose(
            payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
        )
    np.testing.assert_allclose(
        fused["per_trajectory_sum"],
        generic["per_trajectory_sum"],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_array_equal(
        np.asarray(fused["block_count"]), np.asarray(generic["block_count"])
    )
    # A repeated term is a second summand, never a collapsed one.
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 1],
        2.0 * fused["per_trajectory_sum"][:, 0],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 2],
        -fused["per_trajectory_sum"][:, 0],
        rtol=RTOL,
        atol=ATOL,
    )


@requires_cuda
def test_coefficients_that_partly_cancel_keep_their_declared_sum():
    """``+0.5 - 0.5 + 0.25`` of one product is a quarter of it, on both paths."""
    import cupy as cp

    data = _record(seed=11, n_traj=2, n_samples=97, n_modes=3)
    base = _magnitude_term(2, 1.0)
    observables = {
        "mixed": [
            {**base, "scale": 0.5},
            {**base, "scale": -0.5},
            {**base, "scale": 0.25},
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    data_cp = cp.asarray(data)
    cut = chunks(97, [32])
    fused, state, _ = _run(
        analyser, data_cp, backend=CuPyBackend(), chunking=cut, modes=(0, 1, 2)
    )
    assert state.fused is not None
    generic, _, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1, 2),
        forced="generic",
    )
    reference = 0.25 * (np.abs(data[:, :, 2]) ** 2).sum(axis=1)
    for payload in (fused, generic):
        np.testing.assert_allclose(
            payload["per_trajectory_sum"][:, 0], reference, rtol=RTOL, atol=ATOL
        )


# ---------------------------------------------------------------------------
# the shared anchor grid
# ---------------------------------------------------------------------------


@requires_cuda
def test_every_channel_of_one_instance_reads_the_shared_anchor_grid():
    """A lag-zero channel reads ``S - L`` anchors; a lag-one one reads ``N``."""
    import cupy as cp

    n_samples = 65
    data = _record(seed=5, n_traj=2, n_samples=n_samples, n_modes=2)
    observables = {
        "now": [_magnitude_term(0, 1.0)],
        "lag2": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=2)],
                scale=1.0,
                part="real",
            )
        ],
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    data_cp = cp.asarray(data)
    cut = chunks(n_samples, [11, 20])
    fused, state, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1),
        history=3,
    )
    assert state.fused is not None
    generic, _, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1),
        history=3,
        forced="generic",
    )
    # The instance's largest lag is two: both channels read the same S - L anchors.
    anchors = n_samples - 2
    intensity = np.abs(data[:, :, 0]) ** 2
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 0],
        intensity[:, :anchors].sum(axis=1),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 0],
        generic["per_trajectory_sum"][:, 0],
        rtol=RTOL,
        atol=ATOL,
    )
    assert float(fused["n_samples"]) == anchors

    # A lag-one readout over N + 1 samples keeps exactly N anchors.
    lag_one = {
        "delta": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            ),
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=-1.0,
                part="real",
            ),
        ]
    }
    one = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=lag_one, time_blocks=1)
    )
    n = 64
    samples = _record(seed=5, n_traj=2, n_samples=n + 1, n_modes=2)
    payload, state, _ = _run(
        one,
        cp.asarray(samples),
        backend=CuPyBackend(),
        chunking=chunks(n + 1, [16]),
        modes=(0, 1),
        history=2,
    )
    assert state.fused is not None
    assert float(payload["n_samples"]) == n
    left = np.conj(samples[:, :-1, 0]) * samples[:, :-1, 1]
    right = np.conj(samples[:, :-1, 0]) * samples[:, 1:, 1]
    np.testing.assert_allclose(
        payload["per_trajectory_sum"][:, 0],
        (right - left).real.sum(axis=1),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# a two-mode stream and one-sample chunks
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_two_mode_stream_reduces_a_single_term_on_both_paths():
    """Two recorded modes, one channel, no lag: the fused template reads them."""
    import cupy as cp

    data = _record(seed=19, n_traj=4, n_samples=48, n_modes=2)
    observables = {
        "cross": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=1.0,
                part="imag",
            )
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=3)
    )
    data_cp = cp.asarray(data)
    cut = chunks(48, [10, 14])
    fused, state, launches = _run(
        analyser, data_cp, backend=CuPyBackend(), chunking=cut, modes=(0, 1)
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    generic, _, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1),
        forced="generic",
    )
    reference = (np.conj(data[:, :, 0]) * data[:, :, 1]).imag.sum(axis=1)
    for payload in (fused, generic):
        np.testing.assert_allclose(
            payload["per_trajectory_sum"][:, 0], reference, rtol=RTOL, atol=ATOL
        )
    np.testing.assert_array_equal(
        np.asarray(fused["block_count"]), np.asarray(generic["block_count"])
    )


@requires_cuda
def test_one_sample_chunks_reduce_every_anchor_of_both_analysers():
    """Chunk length one: one new anchor per call once the history is complete."""
    import cupy as cp

    n_samples = 41
    data = _record(seed=29, n_traj=2, n_samples=n_samples, n_modes=3)
    data_cp = cp.asarray(data)
    cut = chunks(n_samples, [1])
    assert len(cut) == n_samples
    readout = {
        "left": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=1.0,
                part="real",
            )
        ],
        "delta": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            ),
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=-1.0,
                part="real",
            ),
        ],
    }
    statistics = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=readout, time_blocks=4, time_chunk_samples=4)
    )
    fused, state, _ = _run(
        statistics,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    generic, _, _ = _run(
        statistics,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1, 2),
        history=2,
        forced="generic",
    )
    left = (np.conj(data[:, :-1, 0]) * data[:, :-1, 1]).real.sum(axis=1)
    right = (np.conj(data[:, :-1, 0]) * data[:, 1:, 1]).real.sum(axis=1)
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 0], left, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 1], right - left, rtol=RTOL, atol=ATOL
    )
    for key in ("per_trajectory_sum", "block_mean", "ensemble_mean"):
        np.testing.assert_allclose(
            fused[key], generic[key], rtol=RTOL, atol=ATOL, err_msg=key
        )
    np.testing.assert_array_equal(
        np.asarray(fused["block_count"]), np.asarray(generic["block_count"])
    )
    assert int(np.sum(np.asarray(fused["block_count"]))) == n_samples - 1

    moments = MomentStatisticsAnalyser(
        MomentStatisticsConfig(
            modes=[0, 1, 2],
            time_blocks=4,
            min_block_samples=2,
            time_chunk_samples=4,
        )
    )
    fused_moment, moment_state, _ = _run(
        moments, data_cp, backend=CuPyBackend(), chunking=cut, modes=(0, 1, 2)
    )
    assert moment_state.fused is not None
    generic_moment, _, _ = _run(
        moments,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=(0, 1, 2),
        forced="generic",
    )
    intensity = np.abs(data) ** 2
    np.testing.assert_allclose(
        fused_moment["per_trajectory_occupation"],
        intensity.mean(axis=1),
        rtol=RTOL,
        atol=ATOL,
    )
    for key in ("occupation", "occupation_product", "g2", "occupation_covariance"):
        np.testing.assert_allclose(
            fused_moment[key], generic_moment[key], rtol=RTOL, atol=ATOL, err_msg=key
        )
    assert int(fused_moment["time_blocks"]["count"]) == 4
    np.testing.assert_array_equal(
        np.asarray(fused_moment["time_blocks"]["start_index"]),
        np.asarray(generic_moment["time_blocks"]["start_index"]),
    )


# ---------------------------------------------------------------------------
# single precision input, double precision accumulation
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_complex64_record_keeps_the_generic_fold_and_double_accumulation():
    """The generated complex template is float64-only; the fold still is not."""
    import cupy as cp

    data = _record(seed=31, n_traj=2, n_samples=49, n_modes=2)
    single = data.astype(np.complex64)
    observables = {"q": [_magnitude_term(0, 1.0)]}
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    payload, state, launches = _run(
        analyser,
        cp.asarray(single),
        backend=CuPyBackend(),
        chunking=chunks(49, [16]),
        modes=(0, 1),
    )
    assert state.fused is None
    assert launches == {}
    assert payload["per_trajectory_sum"].dtype == np.float64
    assert payload["block_mean"].dtype == np.float64
    assert np.asarray(payload["block_count"]).dtype == np.int64
    reference = (np.abs(single[:, :, 0]) ** 2).sum(axis=1, dtype=np.float64)
    np.testing.assert_allclose(
        payload["per_trajectory_sum"][:, 0],
        reference,
        rtol=1e-6,
        atol=1e-6,
    )
    assert float(payload["n_samples"]) == 49

    moments = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1], time_blocks=2, min_block_samples=2)
    )
    moment_payload, moment_state, moment_launches = _run(
        moments,
        cp.asarray(single),
        backend=CuPyBackend(),
        chunking=chunks(49, [16]),
        modes=(0, 1),
    )
    assert moment_state.fused is None
    assert moment_launches == {}
    assert moment_payload["occupation"].dtype == np.float64
    assert moment_payload["per_trajectory_occupation"].dtype == np.float64


# ---------------------------------------------------------------------------
# labels, units, grids and dtypes of the published leaves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_the_published_leaves_keep_their_labels_units_grids_and_dtypes(backend):
    """Both plugins publish the same metadata whatever backend folds the chunks."""
    import cupy as cp

    if backend == "cupy" and not cuda_available():
        pytest.skip("CUDA device not available")
    data = _record(seed=37, n_traj=2, n_samples=25, n_modes=3)
    if backend == "cupy":
        data = cp.asarray(data)
        array_backend = CuPyBackend()
    else:
        array_backend = NumpyBackend()
    readout = {
        "left_0_real": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=1.0,
                part="real",
            )
        ]
    }
    statistics = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=readout, time_blocks=3, units="rad/s")
    )
    payload, product = _consumer(
        statistics,
        data,
        modes=(0, 1, 2),
        chunking=chunks(25, [8]),
        blocks=3,
        backend=array_backend,
    )
    attributes = product.attributes
    assert list(attributes["channel_names"]) == ["left_0_real"]
    assert list(attributes["channel_units"]) == ["rad/s"]
    assert attributes["accumulation_dtype"] == "float64"
    assert attributes["sample_count_dtype"] == "int64"
    assert attributes["units"] == "rad/s"
    assert attributes["segment_boundaries"] == "floor(k * n_samples / time_blocks)"
    assert payload["per_trajectory_sum"].dtype == np.float64
    assert payload["block_mean"].dtype == np.float64
    assert payload["block_count"].dtype == np.int64
    assert payload["per_trajectory_sum"].shape == (2, 1)
    assert payload["block_mean"].shape == (2, 3, 1)
    assert payload["block_count"].shape == (3,)
    assert list(payload["block_count"]) == [8, 8, 9]
    assert float(payload["dt"]) == 0.25
    assert float(payload["t0"]) == 1.5
    assert int(payload["n_traj"]) == 2
    assert float(payload["n_samples"]) == 25

    moments = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[1, 2], time_blocks=3, min_block_samples=2)
    )
    moment_payload, _ = _consumer(
        moments,
        data[:, :, 1:],
        modes=(1, 2),
        chunking=chunks(25, [8]),
        blocks=3,
        backend=array_backend,
    )
    assert list(moment_payload["modes"]) == [1, 2]
    assert moment_payload["occupation"].shape == (2,)
    assert moment_payload["occupation_product"].shape == (2, 2)
    assert moment_payload["per_trajectory_occupation"].shape == (2, 2)
    assert moment_payload["per_trajectory_occupation_product"].shape == (2, 2, 2)
    assert moment_payload["per_trajectory_occupation"].dtype == np.float64
    assert moment_payload["time_blocks"]["count"] == 3
    np.testing.assert_array_equal(
        np.asarray(moment_payload["time_blocks"]["start_index"]), [0, 8, 16]
    )
    np.testing.assert_array_equal(
        np.asarray(moment_payload["time_blocks"]["stop_index"]), [8, 16, 25]
    )
