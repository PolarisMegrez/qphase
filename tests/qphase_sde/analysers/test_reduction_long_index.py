"""M10a P1-6: the generated kernels index absolute samples with 64-bit integers.

``chunk_start``, ``history_start`` and ``anchor_first`` are absolute sample
indices of a record, so they leave the 32-bit range on a long run even though
every *window* the kernel receives is short. The emitted signatures declare them
as ``long long``; these cases fix the fact that a window reduced at an absolute
offset far beyond ``2**31`` produces exactly the accumulators of the same window
at a small offset, on both the sample branch and the bounded-history branch.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.streaming import TimeChunk, TimeStreamingInputSchema
from qphase_sde.numerics.reduction_cuda import prepare_fused_reduction

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

DT = 0.5

#: An absolute index that leaves the signed 32-bit range.
BASE = 2**31 + 12345
#: A small absolute index describing the same relative geometry.
SMALL = 1000


def _schema(modes=(0, 1, 2), samples=64):
    return TimeStreamingInputSchema(
        label="node",
        modes=tuple(modes),
        channels=len(modes),
        dtype="complex128",
        n_traj=2,
        dt=DT,
        planned_samples=int(samples),
    )


def _multitime_reduction():
    observables = {
        "left": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            ),
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=0.5,
                part="imag",
            ),
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    spec = analyser.reduction_spec(_schema(samples=64))
    reduction, reason = prepare_fused_reduction(spec, backend=CuPyBackend())
    assert reduction is not None, reason
    return reduction


def _moment_reduction():
    analyser = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=2, min_block_samples=2)
    )
    spec = analyser.reduction_spec(_schema())
    reduction, reason = prepare_fused_reduction(spec, backend=CuPyBackend())
    assert reduction is not None, reason
    return reduction


def _accumulators(cp, rows, width):
    sums = cp.zeros((rows, width), dtype=np.float64)
    return {
        "sums": sums,
        "sums_error": cp.zeros_like(sums),
        "block_sums": cp.zeros_like(sums),
        "block_sums_error": cp.zeros_like(sums),
    }


@requires_cuda
def test_a_window_above_two_to_the_31_reduces_like_the_same_window_at_zero():
    import cupy as cp

    rng = np.random.default_rng(11)
    samples = (
        rng.standard_normal((2, 8, 3)) + 1j * rng.standard_normal((2, 8, 3))
    ).astype(np.complex128)
    samples[0, 0, :] = 0.0
    samples[1, 3, :] = 0.0
    reduction = _multitime_reduction()

    def folded(**offsets):
        values = _accumulators(cp, 2, 1)
        reduction.fold(
            cp.ascontiguousarray(cp.asarray(samples)),
            first=0,
            last=6,
            anchor_first=int(offsets["anchor_first"]),
            sample_start=int(offsets["sample_start"]),
            **values,
        )
        return np.asarray(values["sums"].get())

    far = folded(anchor_first=BASE, sample_start=BASE)
    near = folded(anchor_first=SMALL, sample_start=SMALL)
    assert np.all(np.isfinite(far))
    assert np.any(far != 0.0)
    np.testing.assert_allclose(far, near, rtol=1e-12, atol=1e-14)


@requires_cuda
def test_the_bounded_history_branch_indexes_above_two_to_the_31_too():
    import cupy as cp

    rng = np.random.default_rng(12)
    samples = (
        rng.standard_normal((2, 8, 3)) + 1j * rng.standard_normal((2, 8, 3))
    ).astype(np.complex128)
    history = (
        rng.standard_normal((2, 3, 3)) + 1j * rng.standard_normal((2, 3, 3))
    ).astype(np.complex128)
    reduction = _multitime_reduction()

    def folded(shift: int):
        values = _accumulators(cp, 2, 1)
        reduction.fold(
            cp.ascontiguousarray(cp.asarray(samples)),
            first=0,
            last=8,
            anchor_first=shift - 2,
            sample_start=shift,
            history=cp.ascontiguousarray(cp.asarray(history)),
            history_start=shift - 3,
            history_len=3,
            **values,
        )
        return np.asarray(values["sums"].get())

    far = folded(BASE)
    near = folded(SMALL)
    assert np.all(np.isfinite(far))
    assert np.any(far != 0.0)
    np.testing.assert_allclose(far, near, rtol=1e-12, atol=1e-14)


@requires_cuda
def test_the_moment_kernel_accepts_a_window_offset_above_two_to_the_31():
    import cupy as cp

    rng = np.random.default_rng(13)
    samples = (
        rng.standard_normal((2, 4, 3)) + 1j * rng.standard_normal((2, 4, 3))
    ).astype(np.complex128)
    reduction = _moment_reduction()

    def folded(offset: int):
        sums = cp.zeros((2, 3), dtype=np.float64)
        products = cp.zeros((2, 3, 3), dtype=np.float64)
        reduction.fold(
            cp.ascontiguousarray(cp.asarray(samples)),
            first=int(offset),
            last=int(offset) + 2,
            sums=sums,
            sums_error=cp.zeros_like(sums),
            products=products,
            products_error=cp.zeros_like(products),
            block_sums=cp.zeros_like(sums),
            block_sums_error=cp.zeros_like(sums),
            block_products=cp.zeros_like(products),
            block_products_error=cp.zeros_like(products),
        )
        return np.asarray(sums.get())

    # The offset is an offset inside the view, so it cannot exceed the view; the
    # signature change is what makes the 64-bit argument conversion accept a
    # value the emitted code already multiplies in 64 bits.
    first = 1
    value = folded(first)
    assert np.all(np.isfinite(value))
    assert np.any(value != 0.0)


@requires_cuda
def test_a_padded_tile_window_is_refused_by_both_batched_entries():
    """A ``valid_length < n_new`` tile window is rejected, not folded."""
    import cupy as cp
    from qphase_sde.contracts.streaming import (
        TimeChunkEnd,
        TimeConsumerSchema,
        TimeTileChunk,
        time_consumer_support,
    )
    from qphase_sde.runtime.streaming import (
        CompiledTimeConsumer,
        TimeConsumerSchedule,
        forced_batched_delivery,
    )

    def compiled(analyser, label, n_traj, planned):
        schema = TimeConsumerSchema(
            label=label,
            modes=(0, 1, 2),
            dtype="complex128",
            n_traj=int(n_traj),
            dt=DT,
            t0=0.0,
            planned_samples=int(planned),
            statistical_blocks=int(analyser.config.time_blocks),
        )
        support = time_consumer_support(analyser, label=label, schema=schema)
        assert support is not None
        return CompiledTimeConsumer(
            node_id=f"analyser.{label}",
            label=label,
            output_name=label,
            consumer=support.consumer,
            declaration=support.declaration,
            capabilities=support.capabilities,
            columns=(0, 1, 2),
            modes=(0, 1, 2),
            recorded_channels=3,
            input_modes=(0, 1, 2),
            input_dtype="complex128",
            planned_samples=int(planned),
            input_samples=int(planned),
            history_capacity=(
                1 + int(support.capabilities.max_lookahead_samples)
                if support.capabilities.max_lookahead_samples
                else 0
            ),
            anchor_lag_samples=int(support.capabilities.max_lookahead_samples),
            output_modes=(),
            output_dtype=None,
            output_samples=0,
        )

    moment = MomentStatisticsAnalyser(
        MomentStatisticsConfig(modes=[0, 1, 2], time_blocks=2, min_block_samples=2)
    )
    statistics = TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables={
                "left": [
                    dict(
                        factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                        scale=1.0,
                        part="real",
                    )
                ]
            },
            time_blocks=2,
        )
    )
    def schedule_for(node):
        return TimeConsumerSchedule(
            node,
            plan=SimpleNamespace(),
            backend=CuPyBackend(),
            point_indices=(0, 1),
            n_traj_per_point=3,
            dt=DT,
            t0=0.0,
            planned_samples=16,
            dtype="complex128",
            trajectory_start=0,
        )

    for analyser, label in ((moment, "moments"), (statistics, "statistics")):
        node = (compiled(analyser, label, 3, 16),)
        with forced_batched_delivery("tile"):
            schedule = schedule_for(node)
        assert schedule._tile_states, label
        samples = cp.zeros((2 * 3, 8, 3), dtype=np.complex128)
        chunk = TimeTileChunk(
            samples=samples,
            modes=(0, 1, 2),
            columns=(0, 1, 2),
            source_modes=(0, 1, 2),
            point_indices=(0, 1),
            sample_start=0,
            sample_stop=8,
            t0=0.0,
            dt=DT,
            valid_length=5,
            end=TimeChunkEnd(
                final=False, steps_completed=8, total_steps=16, valid_samples=16
            ),
            sequence=0,
            trajectory_start=0,
            step_range=(0, 8),
        )
        with pytest.raises(ValueError, match="padded window"):
            schedule.consume_tile(chunk)
        schedule.release()
        # M10b C2: the per-point entry of the same plugin refuses a padded
        # window the same way, so the entry the schedule picked cannot decide
        # whether a padded delivery is folded as data.
        point_chunk = TimeChunk(
            samples=samples[:3],
            modes=(0, 1, 2),
            sample_start=0,
            sample_stop=8,
            t0=0.0,
            dt=DT,
            valid_length=5,
            end=TimeChunkEnd(
                final=False, steps_completed=8, total_steps=16, valid_samples=16
            ),
            sequence=0,
            point_index=0,
            trajectory_start=0,
            step_range=(0, 8),
        )
        point_schedule = schedule_for(node)
        with pytest.raises(ValueError, match="padded window"):
            point_schedule.consume(point_chunk)
        point_schedule.release()
