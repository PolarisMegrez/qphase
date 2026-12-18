"""M7a: the checkpoint plan is constant-size in the number of integration steps.

The ``time`` level used to expand one entry per safe snapshot boundary, so a
fifty-million-step job with one-step chunks built a ~1.8 GB list of Python
integers during *planning* — before any array, any random number or any
checkpoint exists. The plan now stores the boundaries as an arithmetic grid
(first, stride, count, last) and walks it lazily.

These tests are pure planning: they allocate no state, draw no random number
and run no integrator. The memory bound is measured with ``tracemalloc`` and
the JSON bound is measured on the serialized plan, both against the record
length so a regression to an expanded list fails here.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from qphase_sde.planning import CheckpointRequest, SnapshotGrid, resolve_checkpoint_plan

STEPS = 50_000_000
KIB = 1024


def _rng() -> Any:
    return SimpleNamespace(recoverability="exact", algorithm="numpy.pcg64")


def _plan(*, steps: int, chunk_steps: int, interval: int | None):
    return resolve_checkpoint_plan(
        request=CheckpointRequest(
            level="time",
            time_interval_steps=interval,
            store_enabled=True,
            job="m7a-grid",
        ),
        time_plan=SimpleNamespace(streaming=True, strategy="time_streamed"),
        chunk_steps=chunk_steps,
        total_steps=steps,
        rng_capabilities=_rng(),
    )


def _reference_boundaries(
    *, steps: int, chunk_steps: int, interval: int | None
) -> list[int]:
    """Write out the alignment the plan documents, boundary by boundary."""
    ends = list(range(min(chunk_steps, steps), steps + 1, chunk_steps))
    if not ends:
        return []
    stream = ends[:-1] if ends[-1] >= steps else ends
    if interval is None:
        return stream
    chosen: list[int] = []
    last = 0
    for end in stream:
        if end - last >= int(interval):
            chosen.append(end)
            last = end
    return chosen


@pytest.mark.parametrize("interval", [None, 1, 7, 1000])
def test_the_grid_of_a_fifty_million_step_job_is_planned_in_constant_memory(interval):
    """Fifty million one-step chunks: planning allocates a fixed small amount."""
    import tracemalloc

    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        plan = _plan(steps=STEPS, chunk_steps=1, interval=interval)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    grid = plan.snapshot_grid
    assert isinstance(grid, SnapshotGrid)
    # The boundaries really are there, summarized — never expanded: one-step
    # chunks give ~50 million boundaries, a thousand-step interval 49999.
    stride = 1 if interval is None else int(interval)
    assert grid.stride == stride
    assert grid.count == (STEPS - 1) // stride
    assert grid.last == grid.first + (grid.count - 1) * grid.stride
    assert grid.last <= STEPS
    assert peak < 256 * KIB
    # The serialized plan is a fixed number of bytes: four numbers instead of
    # one entry per boundary.
    payload = json.dumps(plan.to_dict())
    assert len(payload) < 512
    assert "snapshot_grid" in payload


def test_the_json_size_does_not_follow_the_record_length():
    """A thousand steps and fifty million steps serialize to the same size."""
    short = json.dumps(_plan(steps=1_000, chunk_steps=1, interval=1000).to_dict())
    long = json.dumps(_plan(steps=STEPS, chunk_steps=1, interval=1000).to_dict())
    huge = json.dumps(_plan(steps=10**12, chunk_steps=1, interval=1000).to_dict())
    # Only the digit count of the counters differs, never the number of entries.
    assert abs(len(long) - len(short)) < 32
    assert abs(len(huge) - len(long)) < 32
    assert len(huge) < 512


@pytest.mark.parametrize(
    ("steps", "chunk", "interval"),
    [
        (40, 10, None),
        (40, 10, 10),
        (40, 8, 12),
        (40, 7, 9),
        (40, 1, 3),
        (97, 5, 13),
        (1, 1, None),
        (1, 1, 1),
        (3, 10, 5),
        (10, 10, 10),
        (2048, 512, 100),
    ],
)
def test_the_summary_grid_expands_to_the_boundary_by_boundary_alignment(
    steps, chunk, interval
):
    """The four numbers describe exactly the boundaries the alignment chooses."""
    grid = _plan(steps=steps, chunk_steps=chunk, interval=interval).snapshot_grid
    expected = _reference_boundaries(
        steps=steps, chunk_steps=chunk, interval=interval
    )
    assert list(grid) == expected
    assert len(grid) == len(expected)
    assert grid.to_dict() == {
        "first": expected[0] if expected else 0,
        "stride": (expected[1] - expected[0]) if len(expected) > 1 else (
            expected[0] if expected else 0
        ),
        "count": len(expected),
        "last": expected[-1] if expected else 0,
    }


def test_the_redo_bound_covers_a_check_interval_that_does_not_divide_the_chunk():
    """A state-norm check every nine steps snapshots later than the nominal grid.

    Chunks are ten steps long and the interval is ten, but the guard closes a
    chunk every nine steps, so the executed safe boundaries are 9, 18, 27, …
    The first snapshot after the start is therefore at 18, not at 10: the
    nominal gap of the *planned* grid is not the bound of the executed one.
    """
    steps, chunk, interval = 40, 10, 10
    executed = list(range(9, steps + 1, 9))
    snapshots: list[int] = []
    last = 0
    for boundary in executed:
        if boundary >= steps:
            break  # the final chunk end is the batch commit
        if boundary - last >= interval:
            snapshots.append(boundary)
            last = boundary
    assert snapshots == [18, 36]
    bound = _plan(steps=steps, chunk_steps=chunk, interval=interval).max_redo_steps
    assert bound == min(steps, interval + chunk - 1) == 19
    gaps = [
        snapshots[0],
        *[b - a for a, b in zip(snapshots, snapshots[1:], strict=False)],
    ]
    assert max(gaps) <= bound
    # The nominal grid of the planned run has a ten-step gap, which the bound
    # published before M7a reported as the redo: nineteen is strictly larger.
    nominal = _plan(steps=steps, chunk_steps=chunk, interval=interval).snapshot_grid
    assert list(nominal) == [10, 20, 30]
    assert bound > 10


@pytest.mark.parametrize(
    ("steps", "chunk", "interval"),
    [(40, 10, None), (40, 8, 12), (40, 7, 9), (2048, 512, 100), (96, 32, 1)],
)
def test_every_executed_grid_stays_inside_the_declared_redo_bound(
    steps, chunk, interval
):
    """No chunk-shortening check interval pushes a snapshot past the bound."""
    bound = _plan(steps=steps, chunk_steps=chunk, interval=interval).max_redo_steps
    for check in range(1, chunk + 1):
        executed = [end for end in range(check, steps + 1, check) if end < steps]
        snapshots: list[int] = []
        last = 0
        for boundary in executed:
            if interval is None or boundary - last >= interval:
                snapshots.append(boundary)
                last = boundary
        gaps = [
            snapshots[0] if snapshots else steps,
            *[b - a for a, b in zip(snapshots, snapshots[1:], strict=False)],
            steps - snapshots[-1] if snapshots else 0,
        ]
        assert max(gaps) <= bound


def test_the_bound_is_never_larger_than_the_record():
    small = _plan(steps=5, chunk_steps=10, interval=100)
    assert small.max_redo_steps == 5
    assert small.snapshot_grid.to_dict() == {
        "first": 0,
        "stride": 0,
        "count": 0,
        "last": 0,
    }
