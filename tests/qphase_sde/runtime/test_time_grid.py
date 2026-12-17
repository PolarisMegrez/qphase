"""T03: integer time grid, sampling schedule and chunk ownership.

The grid is pure integer bookkeeping: ``x[j]`` is the state after
``W + j`` integration steps, so every sample index, chunk boundary and
timestamp follows from integers. The hand-computed case of the V1 plan
(W=3, N=10, fused limit 4, analysis stride 2, output stride 3, max lag 2)
is asserted sample by sample, and every chunking of the run must deliver
the same samples as one whole-interval execution.
"""

from __future__ import annotations

import pytest
from qphase_sde.planning.time_grid import (
    SamplingSchedule,
    mode_columns,
    recorded_modes,
    resolve_time_grid,
    schedule_chunks,
)

#: W=3, N=10 at dt=0.1.
GRID = resolve_time_grid(t0=0.3, t1=1.3, dt=0.1)

#: Prime and degenerate chunk sizes to sweep the partition of one run.
CHUNKINGS = (1, 2, 3, 4, 5, 7, 11, 13, 14, 64)


def _collected(schedule, chunk_steps):
    """Sample indices each consumer sees, initial state first, then chunks."""
    analysis: list[int] = list(schedule.initial_samples(schedule.analysis_stride))
    output: list[int] = []
    if schedule.output_stride is not None:
        output.extend(schedule.initial_samples(schedule.output_stride))
    for k0, k1 in schedule_chunks(schedule.grid.total_steps, chunk_steps):
        start, stop = schedule.analysis_range(k0, k1)
        analysis.extend(range(start, stop))
        produced = schedule.output_range(k0, k1)
        if produced is not None:
            output.extend(range(*produced))
    return analysis, output


def test_grid_step_counts_and_timestamps():
    assert GRID.warmup_steps == 3
    assert GRID.observation_steps == 10
    assert GRID.total_steps == 13
    assert GRID.observation_t0_step == 3
    assert GRID.step_time(0) == pytest.approx(0.0)
    assert GRID.step_time(13) == pytest.approx(1.3)
    assert GRID.sample_time(0, 1) == pytest.approx(0.3)
    assert GRID.sample_time(10, 1) == pytest.approx(1.3)


def test_hand_computed_observation_grid():
    """W=3, N=10: observation states sit on integration steps 3..13."""
    assert [GRID.sample_step(j, 1) for j in range(GRID.sample_count(1))] == list(
        range(3, 14)
    )
    assert GRID.sample_count(1) == 11


def test_hand_computed_strides():
    """Analysis stride 2 and trajectory stride 3 over the same grid."""
    analysis = [GRID.sample_step(j, 2) for j in range(GRID.sample_count(2))]
    output = [GRID.sample_step(j, 3) for j in range(GRID.sample_count(3))]
    assert analysis == [3, 5, 7, 9, 11, 13]
    assert output == [3, 6, 9, 12]


def test_hand_computed_anchor_positions():
    """A max lag of 2 leaves four legal anchors: 3, 5, 7, 9."""
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2)
    assert schedule.analysis_count == 6
    assert schedule.anchor_steps(2) == (3, 5, 7, 9)


def test_timestamps_come_from_indices_not_from_a_clock():
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2)
    assert [schedule.analysis_time(j) for j in range(6)] == pytest.approx(
        [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
    )
    # Timestamps are exact derivations of the index, so long runs do not
    # accumulate a floating-point clock.
    long_grid = resolve_time_grid(t0=0.0, t1=50_000_000.0, dt=1.0)
    assert long_grid.sample_time(50_000_000, 1) == 50_000_000.0


@pytest.mark.parametrize("stride", [1, 2, 3, 4, 7, 10, 11, 13])
def test_non_divisible_stride_adds_no_tail_sample(stride):
    count = GRID.sample_count(stride)
    assert count == 10 // stride + 1
    last = GRID.sample_step(count - 1, stride)
    assert last == 3 + (count - 1) * stride
    # No extra sample is appended when the stride does not divide N.
    assert GRID.observation_steps % stride == 0 or last < 13


@pytest.mark.parametrize(
    ("t0", "t1", "dt", "warmup", "observation"),
    [
        (0.0, 1.0, 0.1, 0, 10),
        (0.1, 1.1, 0.1, 1, 10),
        (0.3, 1.3, 0.1, 3, 10),
        (0.0, 0.3, 0.1, 0, 3),
    ],
)
@pytest.mark.parametrize("analysis_stride", [1, 2, 3])
@pytest.mark.parametrize("output_stride", [None, 2, 3, 6])
def test_chunked_and_whole_execution_agree(
    t0, t1, dt, warmup, observation, analysis_stride, output_stride
):
    if output_stride is not None and output_stride < analysis_stride:
        return
    grid = resolve_time_grid(t0=t0, t1=t1, dt=dt)
    assert (grid.warmup_steps, grid.observation_steps) == (warmup, observation)
    schedule = SamplingSchedule(
        grid=grid,
        analysis_stride=analysis_stride,
        output_stride=output_stride,
    )
    whole = (
        list(range(schedule.analysis_count)),
        None if output_stride is None else list(range(schedule.output_count)),
    )
    for chunk_steps in CHUNKINGS:
        analysis, output = _collected(schedule, chunk_steps)
        context = (
            f"chunk_steps={chunk_steps} analysis={analysis_stride} "
            f"output={output_stride}"
        )
        assert analysis == whole[0], context
        if output_stride is None:
            assert output == []
        else:
            assert output == whole[1], context


@pytest.mark.parametrize("chunk_steps", CHUNKINGS)
def test_each_sample_is_delivered_exactly_once(chunk_steps):
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2, output_stride=3)
    analysis, output = _collected(schedule, chunk_steps)
    assert sorted(analysis) == list(range(schedule.analysis_count))
    assert sorted(output) == list(range(schedule.output_count))
    assert len(analysis) == len(set(analysis))
    assert len(output) == len(set(output))


def test_chunks_return_the_steps_each_consumer_needs():
    """Fused chunks carry the union of the analysis and output save steps."""
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2, output_stride=3)
    assert [(k0, k1) for k0, k1 in schedule_chunks(GRID.total_steps, 4)] == [
        (0, 4),
        (4, 8),
        (8, 12),
        (12, 13),
    ]
    assert schedule.save_steps(0, 4) == (3,)
    assert schedule.save_steps(4, 8) == (5, 6, 7)
    assert schedule.save_steps(8, 12) == (9, 11, 12)
    assert schedule.save_steps(12, 13) == (13,)
    assert schedule.save_offsets(0, 4) == (3,)
    assert schedule.save_offsets(4, 8) == (1, 2, 3)
    assert schedule.save_offsets(8, 12) == (1, 3, 4)
    assert schedule.save_offsets(12, 13) == (1,)


def test_nested_output_grid_only_asks_for_analysis_steps():
    """A coarser trajectory grid is a subset of the analysis grid."""
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2, output_stride=6)
    assert schedule.save_steps(4, 8) == (5, 7)
    assert schedule.save_offsets(4, 8) == (1, 3)


def test_output_range_is_none_without_trajectory_output():
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2)
    assert schedule.output_stride is None
    assert schedule.output_count is None
    assert schedule.output_range(0, 4) is None
    assert schedule.save_steps(0, 4) == (3,)


@pytest.mark.parametrize("chunk_steps", [1, 2, 4, 8, 64])
def test_warmup_boundary_is_never_resent(chunk_steps):
    """The first observation sample is delivered once, in the chunk that
    reaches step W, and no chunk starting at W repeats it.
    """
    schedule = SamplingSchedule(grid=GRID, analysis_stride=1)
    delivered: list[int] = []
    for k0, k1 in schedule_chunks(GRID.total_steps, chunk_steps):
        start, stop = schedule.analysis_range(k0, k1)
        if start < stop:
            assert GRID.sample_step(start, 1) > k0
            assert GRID.sample_step(stop - 1, 1) <= k1
        delivered.extend(range(start, stop))
    assert delivered == list(range(GRID.sample_count(1)))
    assert schedule.initial_samples(1) == ()
    # W falls on a chunk boundary at chunk_steps=3 or 1: still one delivery.
    exact = SamplingSchedule(grid=resolve_time_grid(t0=0.4, t1=1.0, dt=0.1))
    assert exact.grid.warmup_steps == 4
    boundary = schedule_chunks(exact.grid.total_steps, 4)
    assert next(boundary) == (0, 4)
    assert exact.analysis_range(0, 4) == (0, 1)
    assert exact.analysis_range(4, 8) == (1, 5)
    assert exact.analysis_range(8, 10) == (5, 7)


def test_zero_warmup_delivers_the_initial_state_once():
    grid = resolve_time_grid(t0=0.0, t1=1.0, dt=0.1)
    assert grid.warmup_steps == 0
    schedule = SamplingSchedule(grid=grid, analysis_stride=1)
    assert schedule.initial_samples(1) == (0,)
    assert grid.sample_step(0, 1) == 0
    # Chunk one starts after the initial state, so x[0] is not repeated.
    assert schedule.analysis_range(0, 5) == (1, 6)
    assert schedule.save_steps(0, 5) == (1, 2, 3, 4, 5)


def test_single_step_warmup_grid():
    grid = resolve_time_grid(t0=0.1, t1=1.1, dt=0.1)
    assert (grid.warmup_steps, grid.observation_steps) == (1, 10)
    assert grid.sample_step(0, 1) == 1
    schedule = SamplingSchedule(grid=grid, analysis_stride=2)
    assert [grid.sample_step(j, 2) for j in range(schedule.analysis_count)] == [
        1,
        3,
        5,
        7,
        9,
        11,
    ]


def test_chunk_boundaries_are_integers_and_cover_the_run():
    for chunk_steps in CHUNKINGS:
        chunks = list(schedule_chunks(GRID.total_steps, chunk_steps))
        assert chunks[0][0] == 0
        assert chunks[-1][1] == GRID.total_steps
        for (_, stop), (start, _) in zip(chunks, chunks[1:], strict=False):
            assert stop == start
        assert all(k1 > k0 for k0, k1 in chunks)


def test_empty_chunk_has_no_samples():
    schedule = SamplingSchedule(grid=GRID, analysis_stride=2, output_stride=3)
    assert schedule.analysis_range(5, 5) == (0, 0)
    assert schedule.save_steps(5, 5) == ()
    # A chunk inside the warm-up delivers nothing at all.
    assert schedule.analysis_range(0, 2) == (0, 0)
    assert schedule.save_steps(0, 2) == ()


def test_recorded_modes_and_column_mapping():
    assert recorded_modes(None, 3) == (0, 1, 2)
    assert recorded_modes([2, 0, 1], 3) == (2, 0, 1)
    with pytest.raises(ValueError, match="empty"):
        recorded_modes([], 3)
    with pytest.raises(ValueError, match="duplicates"):
        recorded_modes([1, 1], 3)
    with pytest.raises(ValueError, match=r"within 0\.\.2"):
        recorded_modes([3], 3)

    # Non-trivial stored order: physical modes are not column numbers.
    assert mode_columns((2, 0, 1), None) == (0, 1, 2)
    assert mode_columns((2, 0, 1), [1, 2]) == (2, 0)
    assert mode_columns((2, 0, 1), [0]) == (1,)
    with pytest.raises(ValueError, match="were not recorded"):
        mode_columns((0, 1), [2])
