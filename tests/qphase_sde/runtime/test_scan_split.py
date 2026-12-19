"""M11 §6.2: one balanced scan split drives planning, cursor and resume.

The planner used to take the largest tile its budget allowed and leave a tail
of ``scan_size - k * tile_size`` points; a scan of 31 points whose capacity was
30 became ``30 + 1``. The split is now balanced — ``T = ceil(S / P)`` contiguous
ranges whose lengths differ by at most one, the extra points last — and one
description of it drives the planner, the executor, the report, the cursor and
the resume check. These cases pin that description and the layout fingerprint
built from it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from qphase.backend.rng_state import RngHandleFootprint
from qphase.core.scan import ScanSpec
from qphase_sde.engine import EngineConfig
from qphase_sde.planning import build_execution_plan, build_plan_report
from qphase_sde.planning.plans import (
    ScanInterval,
    balanced_intervals,
    batch_intervals,
)
from qphase_sde.runtime.resume import (
    SDE_RESUME_ALGORITHM,
    SDE_SNAPSHOT_PROTOCOL,
    SdeCheckpointIncompatibleError,
    layout_payload,
    verify_snapshot_meta,
)


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self) -> str:
        return "cupy"

    def rng_handle_footprint(self, rng: Any = None) -> RngHandleFootprint:
        del rng
        return RngHandleFootprint(device_bytes=64 * 1024, note="planner double")


class _Model:
    name = "fake"
    n_modes = 2
    noise_dim = 4


class _Integrator:
    config = SimpleNamespace(chunk_steps=128)


class _GridAnalyser:
    """A trajectory analyser whose per-point workspace is a fixed number."""

    def __init__(self, device_bytes: int = 0) -> None:
        self.device_bytes = device_bytes

    def execution_capabilities(self) -> Any:
        from qphase_sde.contracts.analyser import AnalyserExecutionCapabilities

        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True, supports_scan_tiling=True
        )

    def workspace(self, request: Any) -> Any:
        del request
        from qphase_sde.contracts.analyser import AnalyserWorkspaceEstimate

        return AnalyserWorkspaceEstimate(device_bytes=self.device_bytes)

    def create_result_accumulator(self) -> Any:
        """Declare an incremental reducer, so trajectory batching applies."""
        return None


def _grid(size: int) -> Any:
    return ScanSpec.model_validate(
        {
            "axes": {
                "omega": {"target": "model.fake.omega", "values": list(range(size))}
            }
        }
    ).compile()


def _plan(
    *,
    points: int = 31,
    device_gib: float = 4.0,
    device_mib: int | None = None,
    analysers: dict[str, Any] | None = None,
    analyser_bytes: int = 0,
    **config: Any,
) -> Any:
    base: dict[str, Any] = dict(
        t0=0.0,
        t1=0.5,
        dt=0.01,
        n_traj=64,
        rng_group_size=16,
        analysis_stride=1,
        record_modes=[0],
        trajectory_output=None,
    )
    base.update(config)
    device = (
        int(device_mib) * 1024**2
        if device_mib is not None
        else int(device_gib * 1024**3)
    )
    return build_execution_plan(
        config=EngineConfig(**base),
        grid=_grid(points),
        model=_Model(),
        backend=_Backend(),
        integrator=_Integrator(),
        analysers=(
            {"stats": _GridAnalyser(analyser_bytes)}
            if analysers is None
            else analysers
        ),
        resources=SimpleNamespace(),
        device_memory=(device, device),
    )


@pytest.mark.parametrize(
    ("total", "count", "expected"),
    [
        (31, 3, (10, 10, 11)),
        (31, 5, (6, 6, 6, 6, 7)),
        (21, 3, (7, 7, 7)),
        (31, 1, (31,)),
        (31, 31, tuple([1] * 31)),
        (7, 2, (3, 4)),
        (2, 2, (1, 1)),
    ],
)
def test_the_balanced_split_puts_the_extra_points_last(total, count, expected):
    intervals = balanced_intervals(total, count)
    assert len(intervals) == count
    assert tuple(stop - start for start, stop in intervals) == expected
    assert intervals[0][0] == 0 and intervals[-1][1] == total
    for (start, stop), (next_start, _) in zip(intervals, intervals[1:], strict=False):
        assert stop == next_start
        assert stop > start
    lengths = [stop - start for start, stop in intervals]
    assert max(lengths) - min(lengths) <= 1


def test_a_split_that_cannot_fill_its_tiles_is_refused():
    with pytest.raises(ValueError, match="non-empty"):
        balanced_intervals(4, 5)
    with pytest.raises(ValueError, match="at least one"):
        balanced_intervals(4, 0)
    with pytest.raises(ValueError, match="batch size"):
        batch_intervals(4, 0)


def test_the_batch_split_carries_the_real_tail_length():
    assert batch_intervals(64, 16) == ((0, 16), (16, 32), (32, 48), (48, 64))
    assert batch_intervals(50, 16) == ((0, 16), (16, 32), (32, 48), (48, 50))
    assert batch_intervals(5, 8) == ((0, 5),)


def test_the_plan_publishes_the_scan_split_it_decided_with():
    plan = _plan(points=31, trajectory_batching="required", trajectory_batch_size=16)
    intervals = plan.tile_intervals
    lengths = [stop - start for start, stop in intervals]
    assert plan.tile_count == len(intervals)
    # Every stage was checked at the largest real range, and the ranges are
    # balanced: no plan can carry a one-point tail tile here.
    assert plan.scan_tile_size == max(lengths)
    assert max(lengths) - min(lengths) <= 1
    assert sum(lengths) == 31
    assert plan.to_dict()["tile_intervals"] == [list(item) for item in intervals]
    assert plan.tiles()[0] == ScanInterval(
        index=0, start=intervals[0][0], stop=intervals[0][1]
    )
    assert [tile.length for tile in plan.tiles()] == lengths
    report = build_plan_report(
        config=EngineConfig(
            t0=0.0,
            t1=0.5,
            dt=0.01,
            n_traj=64,
            rng_group_size=16,
            analysis_stride=1,
            record_modes=[0],
            trajectory_output=None,
            trajectory_batching="required",
            trajectory_batch_size=16,
        ),
        grid=_grid(31),
        model=_Model(),
        backend=_Backend(),
        integrator=_Integrator(),
        analysers={"stats": _GridAnalyser()},
        resources=SimpleNamespace(),
        device_memory=(4 * 1024**3, 4 * 1024**3),
    )
    scan = report["dimensions"]["scan"]
    assert scan["tile_lengths"] == lengths
    assert scan["tile_intervals"] == [list(item) for item in intervals]
    assert scan["tail_tile_size"] == lengths[-1]
    assert scan["tile_size"] == plan.scan_tile_size


def test_a_scan_that_needs_tiling_is_split_balancing_not_in_a_fixed_stride():
    """A capacity that does not divide the scan leaves no one-point tail tile."""
    plan = _plan(
        points=31,
        n_traj=32,
        trajectory_batching="required",
        trajectory_batch_size=16,
        device_mib=300,
        analyser_bytes=8 * 1024**2,
    )
    intervals = plan.tile_intervals
    lengths = [stop - start for start, stop in intervals]
    assert plan.tile_count > 1, "this budget must force scan tiling"
    assert max(lengths) - min(lengths) <= 1
    assert lengths[-1] == max(lengths)
    assert plan.scan_tile_size == max(lengths)
    # A fixed stride of the largest tile would have left a short tail; the
    # balanced split never has one longer than the extra-point difference.
    assert min(lengths) >= max(lengths) - 1
    assert sum(lengths) == 31


def test_the_batch_split_is_published_as_intervals_not_a_stride():
    plan = _plan(n_traj=50, trajectory_batching="required", trajectory_batch_size=16)
    intervals = plan.trajectory_batch_intervals
    assert intervals == batch_intervals(50, 16)
    assert plan.trajectory_batch_count == len(intervals)
    assert [item.length for item in plan.batches()] == [16, 16, 16, 2]
    assert plan.to_dict()["trajectory_batch_intervals"] == [
        list(item) for item in intervals
    ]


def test_the_candidate_table_lists_every_batch_with_its_scan_split():
    """The automatic search reports the alternatives and the rule it chose by."""
    plan = _plan(points=31, n_traj=64, device_mib=3400, trajectory_batching="auto")
    table = plan.to_dict()["candidate_table"]
    assert table, "the automatic search must record its candidates"
    assert plan.candidate_selection
    feasible = [row for row in table if row["feasible"]]
    assert feasible
    selected = [row for row in table if row["selected"]]
    assert len(selected) == 1
    chosen = selected[0]
    assert chosen["batch"] == plan.trajectory_batch_size
    assert chosen["tile_count"] == plan.tile_count
    assert chosen["max_tile_points"] == plan.scan_tile_size
    assert chosen["parallel_trajectories"] == (
        plan.trajectory_batch_size * plan.scan_tile_size
    )
    assert chosen["work_units"] == plan.tile_count * plan.trajectory_batch_count
    assert chosen["worst_replay_trajectory_steps"] == (
        chosen["parallel_trajectories"] * plan.steps
    )
    # The rule is a maximum of the parallel trajectory count, then the fewest
    # work units: no feasible candidate is better on both terms.
    for row in feasible:
        if row is chosen:
            continue
        assert (
            row["parallel_trajectories"] < chosen["parallel_trajectories"]
            or (
                row["parallel_trajectories"] == chosen["parallel_trajectories"]
                and row["work_units"] >= chosen["work_units"]
            )
        ), (row, chosen)
    # Each row's scan split is balanced over its own tile count.
    for row in table:
        lengths = [
            stop - start
            for start, stop in balanced_intervals(31, min(31, row["tile_count"]))
        ]
        assert max(lengths) == row["max_tile_points"]


def test_an_explicit_batch_size_respects_the_configuration():
    plan = _plan(points=31, n_traj=64, trajectory_batching="auto",
                 trajectory_batch_size=32)
    table = plan.to_dict()["candidate_table"]
    assert len(table) == 1
    assert table[0]["batch"] == 32 and table[0]["selected"]
    assert "explicit" in plan.candidate_selection


def test_the_layout_fingerprint_carries_the_boundaries_themselves():
    plan = _plan(points=7, n_traj=32, trajectory_batching="required",
                 trajectory_batch_size=16)
    layout = layout_payload(plan)
    assert layout["tile_intervals"] == [list(item) for item in plan.tile_intervals]
    assert layout["trajectory_batch_intervals"] == [
        list(item) for item in plan.trajectory_batch_intervals
    ]
    # A plan of the same size whose split is *not* the plan's own is another
    # layout even when the largest tile, the tile count and the batch count
    # agree: the committed cursor names absolute scan points of the committed
    # boundaries.
    sha = "layout-sha"
    meta = {
        "protocol": SDE_SNAPSHOT_PROTOCOL,
        "algorithm": SDE_RESUME_ALGORITHM,
        "layout": layout,
        "layout_sha256": sha,
    }
    verify_snapshot_meta(meta, dict(meta))
    other = dict(meta)
    other["layout"] = {
        **layout,
        "tile_intervals": [[0, 4], [4, 7]],
    }
    same_shape = (
        other["layout"]["tile_size"] == layout["tile_size"]
        and other["layout"]["tile_count"] == layout["tile_count"]
        and other["layout"]["trajectory_batch_count"]
        == layout["trajectory_batch_count"]
    )
    assert same_shape or other["layout"]["tile_size"] != layout["tile_size"]
    if same_shape:
        with pytest.raises(SdeCheckpointIncompatibleError, match="layout"):
            verify_snapshot_meta(meta, other)
    # A batch boundary change is refused the same way.
    rebatched = dict(meta)
    rebatched["layout"] = {
        **layout,
        "trajectory_batch_intervals": [[0, 8], [8, 16], [16, 32]],
    }
    with pytest.raises(SdeCheckpointIncompatibleError, match="layout"):
        verify_snapshot_meta(meta, rebatched)


def test_the_plan_protocol_version_moved_with_the_split():
    assert SDE_SNAPSHOT_PROTOCOL.endswith("/2")
    assert SDE_RESUME_ALGORITHM.endswith("/2")


def _resume(unit: dict[str, Any]) -> Any:
    """Build a resume record carrying one next work unit."""
    return SimpleNamespace(
        cursor={"next_unit": unit},
        next_tile_index=int(unit["tile_index"]),
    )


def test_the_cursor_is_checked_against_the_plans_own_intervals():
    """A unit of another scan range or batch range is refused, not re-sliced."""
    from qphase_sde.runtime.resume import SdeCheckpointCorruptError
    from qphase_sde.runtime.streaming import _check_next_unit

    tiles = balanced_intervals(31, 3)
    batches = batch_intervals(64, 16)
    unit = {
        "tile_index": 1,
        "tile_start": 10,
        "tile_stop": 20,
        "tile_points": 10,
        "batch_index": 2,
        "batch_start": 32,
        "batch_stop": 48,
        "batch_count": 16,
    }
    _check_next_unit(
        _resume(unit), tiles, batches, 4, batch_index=2
    )
    # The same tile count and the same largest tile, but another boundary.
    shifted = {**unit, "tile_stop": 21}
    with pytest.raises(SdeCheckpointIncompatibleError, match="tile geometry"):
        _check_next_unit(_resume(shifted), tiles, batches, 4, batch_index=2)
    # A trajectory range that ends elsewhere is refused with its own reason.
    short = {**unit, "batch_stop": 40}
    with pytest.raises(SdeCheckpointIncompatibleError, match="batch geometry"):
        _check_next_unit(_resume(short), tiles, batches, 4, batch_index=2)
    # A unit naming a tile or a batch this plan does not have is corrupt.
    missing_tile = {**unit, "tile_index": 3}
    with pytest.raises(SdeCheckpointCorruptError, match="splits the scan into"):
        _check_next_unit(_resume(missing_tile), tiles, batches, 4, batch_index=2)
    with pytest.raises(SdeCheckpointCorruptError, match="batch"):
        _check_next_unit(_resume(unit), tiles, batches, 4, batch_index=9)
    # A unit without a record is corrupt, not silently accepted.
    with pytest.raises(SdeCheckpointCorruptError, match="work-unit record"):
        _check_next_unit(
            SimpleNamespace(cursor={}, next_tile_index=0), tiles, batches, 4,
            batch_index=0,
        )


class _NonIncrementalAnalyser(_GridAnalyser):
    """A trajectory analyser with no incremental reducer across batches."""

    create_result_accumulator = None  # type: ignore[assignment]


@pytest.mark.parametrize("requested", [None, 128, 127])
def test_batching_off_keeps_the_whole_ensemble_whatever_batch_is_asked(requested):
    """M12a B1: ``off`` is the whole ensemble; an explicit batch is ignored.

    The three independent reproductions — no batch, a legal batch and an
    illegal one — all plan one physical point of ``n_traj`` trajectories.
    """
    extra: dict[str, Any] = {"trajectory_batching": "off"}
    if requested is not None:
        extra["trajectory_batch_size"] = requested
    plan = _plan(points=31, n_traj=640, rng_group_size=128, **extra)
    assert plan.trajectory_batch_size == 640
    assert plan.trajectory_batch_count == 1
    assert plan.trajectory_batch_intervals == ((0, 640),)
    assert plan.candidate_selection == "trajectory_batching off"
    table = plan.to_dict()["candidate_table"]
    assert [row["batch"] for row in table] == [640]
    assert table[0]["selected"]


def test_batching_off_keeps_the_ensemble_with_retained_trajectories():
    """``off`` plus a published trajectory is one unbatched point, not an error."""
    plan = _plan(
        points=31,
        n_traj=640,
        rng_group_size=128,
        trajectory_batching="off",
        trajectory_batch_size=128,
        trajectory_output={"stride": 1},
    )
    assert plan.trajectory_batch_size == 640
    assert plan.trajectory_batch_count == 1


def test_batching_off_keeps_the_ensemble_without_an_incremental_reducer():
    """``off`` plus a non-reducible analyser needs no batching, so it plans."""
    plan = _plan(
        points=31,
        n_traj=640,
        rng_group_size=128,
        trajectory_batching="off",
        trajectory_batch_size=128,
        analysers={"stats": _NonIncrementalAnalyser()},
    )
    assert plan.trajectory_batch_size == 640
    assert plan.trajectory_batch_count == 1
