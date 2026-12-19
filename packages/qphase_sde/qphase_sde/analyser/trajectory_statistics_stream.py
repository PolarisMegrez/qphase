"""Time-streaming reduction of the per-trajectory channel statistics.

The materialized reference of
:mod:`~qphase_sde.analyser.trajectory_statistics` reads a complete record and
folds it in bounded windows. This module performs the same reduction while the
record is produced: every chunk is folded into the bounded sufficient
statistics of one trajectory batch, and the trailing post-processing
(per-segment means, ensemble mean, SEM, covariances) runs once on the complete
ensemble.

The state per trajectory is exactly what §7.1 asks for: the sample count, the
channel sum with its compensation term, the per-segment sums with their counts
and, when ``covariance`` is on, the running mean and scatter matrix whose merge
preserves the between-chunk mean difference (§7.3). No sample of the record
survives a chunk.

Two equivalent sources share this one consumer: ``channels`` reads named real
channels of an incoming sampled-observable stream (already materialized by a
producer), ``observables`` evaluates the delayed field products of the shared
multitime core on the field record itself, so the anchor grid (the shared
maximum lag), the tail of the record, the channel labels and the units are
handled identically on both paths.

Segmentation needs the final record length: the boundaries are
``floor(k * S_valid / K)`` of the planned valid sequence (§5.2), so the
consumer declares ``requires_known_length`` and refuses an early stop instead
of publishing a record cut by segments that never matched it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from qphase.backend.xputil import convert_to_numpy

from ..contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
    TimeTileChunk,
    require_unpadded_window,
)
from ..numerics.multitime import (
    CompiledMultitime,
    anchor_window,
    evaluate_multitime,
    max_multitime_lag,
)
from .reduction_execution import prepare_reduction
from .trajectory_statistics import (
    COUNT_DTYPE,
    StatisticsAccumulatorCore,
    _declaration,
    block_boundaries,
    block_means,
    build_statistics_product,
    statistics_units,
)

__all__ = [
    "TrajectoryStatisticsTileState",
    "TrajectoryStatisticsTimeConsumer",
    "TrajectoryStatisticsTimeState",
]


class TrajectoryStatisticsTimeState:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    ``core`` carries the accumulators, ``boundaries`` the planned segment
    boundaries of the whole valid sequence, ``next_anchor`` the next anchor
    index (zero on the ``channels`` path, where every delivered sample is one
    anchor) and ``columns`` the incoming stream columns of the configured
    channels.
    """

    __slots__ = (
        "label",
        "names",
        "units",
        "t0",
        "dt",
        "compiled",
        "input_modes",
        "columns",
        "boundaries",
        "core",
        "next_anchor",
        "samples_seen",
        "fused",
        "reduction",
        "fallback_reason",
    )

    def __init__(
        self,
        *,
        label: str,
        names: tuple[str, ...],
        units: str,
        t0: float,
        dt: float,
        compiled: CompiledMultitime | None,
        input_modes: tuple[int, ...],
        columns: tuple[int, ...],
        boundaries: np.ndarray,
        core: StatisticsAccumulatorCore,
        fused: Any = None,
        reduction: Any = None,
        fallback_reason: str = "",
    ) -> None:
        self.label = label
        self.names = names
        self.units = units
        self.t0 = float(t0)
        self.dt = float(dt)
        self.compiled = compiled
        self.input_modes = tuple(int(mode) for mode in input_modes)
        self.columns = columns
        self.boundaries = boundaries
        self.core = core
        self.next_anchor = 0
        self.samples_seen = 0
        self.fused = fused
        self.reduction = reduction
        self.fallback_reason = fallback_reason

    @property
    def max_lag(self) -> int:
        """Shared anchor lag: zero, or the largest lag of the observables."""
        return 0 if self.compiled is None else int(self.compiled.max_lag)

    @property
    def n_blocks(self) -> int:
        """Number of statistical segments."""
        return int(self.boundaries.shape[0] - 1)


class TrajectoryStatisticsTileState:
    """Point-major batched accumulators of one tile of scan points.

    The per-point states hold views of one contiguous tile buffer whose row
    ``p * B + b`` belongs to trajectory ``b`` of point ``p``; one generated
    launch therefore reduces every scan point of a delivery while each point
    keeps its own independent state, counts and history.
    """

    __slots__ = (
        "states",
        "backing",
        "fused",
        "reduction",
        "columns",
        "boundaries",
        "n_points",
        "n_traj",
        "n_channels",
        "blocks",
        "max_lag",
    )

    def __init__(
        self,
        *,
        states: tuple[TrajectoryStatisticsTimeState, ...],
        backing: dict[str, Any],
        fused: Any,
        reduction: Any,
        columns: tuple[int, ...],
        boundaries: np.ndarray,
        n_traj: int,
        max_lag: int,
    ) -> None:
        self.states = states
        self.backing = backing
        self.fused = fused
        self.reduction = reduction
        self.columns = columns
        self.boundaries = boundaries
        self.n_points = len(states)
        self.n_traj = int(n_traj)
        self.n_channels = len(states[0].names)
        self.blocks = int(states[0].core.blocks)
        self.max_lag = int(max_lag)


class TrajectoryStatisticsTimeConsumer:
    """Fold ordered chunks of real sampled channels into sufficient statistics."""

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser
        self.last_batch_fallback_reason = ""

    # -- contract ---------------------------------------------------------

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation half of the time-streaming contract."""
        return _capabilities(self.analyser)

    def prepare(
        self, schema: TimeConsumerSchema, plan: Any, backend: Any
    ) -> TrajectoryStatisticsTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan
        analyser = self.analyser
        config = cast(Any, analyser.config)
        names = tuple(analyser.channel_names())
        planned = int(schema.planned_samples)
        if planned < 1:
            raise ValueError(
                "trajectory_statistics needs a known, positive number of "
                f"samples to segment the record, got {planned}"
            )
        columns: tuple[int, ...]
        compiled: CompiledMultitime | None
        if config.observables:
            compiled = analyser.compile_for(schema.modes)
            columns = tuple(range(len(schema.modes)))
            units = statistics_units(config)
        else:
            compiled = None
            labels = tuple(str(name) for name in schema.channel_names)
            if labels:
                position = {name: index for index, name in enumerate(labels)}
                missing = [name for name in names if name not in position]
                if missing:
                    raise ValueError(
                        f"trajectory_statistics reduces channel(s) {missing} "
                        f"that the incoming stream {list(labels)} does not carry"
                    )
                columns = tuple(position[name] for name in names)
            elif len(names) == len(schema.modes):
                columns = tuple(range(len(names)))
            else:
                raise ValueError(
                    f"trajectory_statistics reduces {len(names)} named "
                    f"channel(s) {list(names)} but the incoming stream carries "
                    f"{len(schema.modes)} unnamed channel(s); a channel cannot "
                    "be identified by name"
                )
            if len(set(schema.units)) > 1:
                raise ValueError(
                    "trajectory_statistics reduces channels of one physical "
                    f"unit, but the incoming stream carries {list(schema.units)}"
                )
            incoming_units = str(schema.units[0]) if schema.units else ""
            units = statistics_units(config, incoming_units)
        lag = 0 if compiled is None else int(compiled.max_lag)
        anchors = planned - lag
        if anchors < 1:
            raise ValueError(
                f"trajectory_statistics needs at least one anchor but the "
                f"stream carries {planned} sample(s) with a maximum lag of {lag}"
            )

        boundaries = _shared_boundaries(
            block_boundaries(anchors, int(config.time_blocks))
        )
        core = StatisticsAccumulatorCore(
            n_traj=int(schema.n_traj),
            n_channels=len(names),
            blocks=int(config.time_blocks),
            boundaries=boundaries,
            covariance=bool(config.covariance),
            backend=backend,
        )
        provider = getattr(analyser, "reduction_spec", None)
        reduction = provider(schema) if callable(provider) else None
        fused, reason = prepare_reduction(
            reduction, backend=backend, delivered_columns=len(schema.modes)
        )
        if (
            fused is not None
            and reduction is not None
            and reduction.facts.get("template") == "channels"
            and tuple(int(column) for column in reduction.input.columns)
            != tuple(columns)
        ):
            fused, reason = None, "resolved_columns_disagree_with_state"
        return TrajectoryStatisticsTimeState(
            label=str(schema.label),
            names=names,
            units=units,
            t0=float(schema.t0),
            dt=float(schema.dt),
            compiled=compiled,
            input_modes=tuple(int(mode) for mode in schema.modes),
            columns=columns,
            boundaries=boundaries,
            core=core,
            fused=fused,
            reduction=reduction,
            fallback_reason=reason,
        )

    def prepare_tile(
        self,
        schemas: Any,
        plan: Any,
        backend: Any,
        *,
        columns: Any = None,
    ) -> TrajectoryStatisticsTileState | None:
        """Prepare one point-major state of a whole scan tile (§5.1).

        The first version batches the direct ``observables`` reduction: it
        consumes the raw complex record and declares a bounded history window.
        A channel configuration, a structure the generated template does not
        cover, a non-CuPy backend or a restored state returns ``None`` and the
        schedule keeps the per-point path for every point.
        """
        del plan
        self.last_batch_fallback_reason = ""
        schema_list = tuple(schemas)
        if not schema_list:
            return None
        analyser = self.analyser
        config = cast(Any, analyser.config)
        if not config.observables:
            self.last_batch_fallback_reason = "channels_path_keeps_point_schedule"
            return None
        if bool(config.covariance):
            self.last_batch_fallback_reason = "covariance_pairwise_merge_not_generated"
            return None
        ref = schema_list[0]
        modes = tuple(int(mode) for mode in ref.modes)
        for schema in schema_list[1:]:
            if (
                tuple(int(mode) for mode in schema.modes) != modes
                or int(schema.n_traj) != int(ref.n_traj)
                or int(schema.planned_samples) != int(ref.planned_samples)
                or float(schema.dt) != float(ref.dt)
                or float(schema.t0) != float(ref.t0)
                or int(schema.statistical_blocks) != int(ref.statistical_blocks)
            ):
                self.last_batch_fallback_reason = "incompatible_point_schemas"
                return None
        planned = int(ref.planned_samples)
        if planned < 1:
            return None
        compiled = analyser.compile_for(modes)
        lag = int(compiled.max_lag)
        anchors = planned - lag
        if anchors < 1:
            return None
        names = tuple(analyser.channel_names())
        units = statistics_units(config)

        boundaries = _shared_boundaries(
            block_boundaries(anchors, int(config.time_blocks))
        )
        provider = getattr(analyser, "reduction_spec", None)
        reduction = provider(ref) if callable(provider) else None
        mapped = (
            tuple(int(column) for column in columns)
            if columns is not None
            else tuple(range(len(modes)))
        )
        if len(mapped) != len(modes):
            self.last_batch_fallback_reason = "column_mapping_mismatch"
            return None
        fused, reason = prepare_reduction(
            reduction,
            backend=backend,
            delivered_columns=len(modes),
            columns=mapped,
        )
        if fused is None:
            self.last_batch_fallback_reason = reason or "generic_streaming"
            return None
        if getattr(fused, "kind", "") != "multitime":
            self.last_batch_fallback_reason = f"template_not_batched:{fused.kind}"
            return None
        n_traj = int(ref.n_traj)
        n_points = len(schema_list)
        n_channels = len(names)
        blocks = int(boundaries.shape[0] - 1)
        rows = n_points * n_traj
        backing: dict[str, Any] = {
            "counts": np.zeros((n_points, n_traj), dtype=COUNT_DTYPE),
            "block_counts": np.zeros((n_points, blocks), dtype=COUNT_DTYPE),
            "sums": backend.zeros(
                (rows, n_channels), dtype=np.float64
            ),
            "sums_error": backend.zeros(
                (rows, n_channels), dtype=np.float64
            ),
            "block_sums": backend.zeros(
                (blocks, rows, n_channels), dtype=np.float64
            ),
            "block_sums_error": backend.zeros(
                (blocks, rows, n_channels), dtype=np.float64
            ),
        }
        states: list[TrajectoryStatisticsTimeState] = []
        for index, schema in enumerate(schema_list):
            first = index * n_traj
            stop = first + n_traj
            arrays = {
                "counts": backing["counts"][index],
                "block_counts": backing["block_counts"][index],
                "sums": backing["sums"][first:stop],
                "sums_error": backing["sums_error"][first:stop],
                "block_sums": backing["block_sums"][:, first:stop, :],
                "block_sums_error": backing["block_sums_error"][:, first:stop, :],
                "cov_mean": None,
                "cov_scatter": None,
            }
            core = StatisticsAccumulatorCore(
                n_traj=n_traj,
                n_channels=n_channels,
                blocks=blocks,
                boundaries=boundaries,
                covariance=False,
                backend=backend,
                arrays=arrays,
            )
            states.append(
                TrajectoryStatisticsTimeState(
                    label=str(schema.label),
                    names=names,
                    units=units,
                    t0=float(schema.t0),
                    dt=float(schema.dt),
                    compiled=compiled,
                    input_modes=modes,
                    columns=tuple(range(len(modes))),
                    boundaries=boundaries,
                    core=core,
                    fused=fused,
                    reduction=reduction,
                )
            )
        self.last_batch_fallback_reason = ""
        return TrajectoryStatisticsTileState(
            states=tuple(states),
            backing=backing,
            fused=fused,
            reduction=reduction,
            columns=mapped,
            boundaries=boundaries,
            n_traj=n_traj,
            max_lag=lag,
        )

    def consume_tile(
        self,
        chunk: TimeTileChunk,
        state: TrajectoryStatisticsTileState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one point-major tile delivery into every point's state."""
        context.raise_if_cancelled()
        if not isinstance(chunk, TimeTileChunk):
            raise TypeError(
                "trajectory-statistics batched delivery needs a TimeTileChunk, "
                f"got {type(chunk).__name__}"
            )
        # The batched entry reduces every delivered sample of the tile; a
        # padded window (valid_length < n_new) is a different stream and is
        # refused instead of folded as if it were valid data.
        require_unpadded_window(
            chunk, label="trajectory-statistics", entry="batched delivery"
        )
        if int(chunk.n_points) != state.n_points:
            raise ValueError(
                f"trajectory-statistics tile holds {state.n_points} point "
                f"state(s) but received {chunk.n_points} point(s)"
            )
        if int(chunk.n_traj) != state.n_traj:
            raise ValueError(
                f"trajectory-statistics tile state expects {state.n_traj} "
                f"trajectories per point but received {chunk.n_traj}"
            )
        if tuple(chunk.columns) != state.columns:
            raise ValueError(
                f"trajectory-statistics kernel was prepared for columns "
                f"{list(state.columns)} but the tile delivers "
                f"{list(chunk.columns)}"
            )
        if max(state.columns, default=0) >= int(chunk.samples.shape[2]):
            raise ValueError(
                "trajectory-statistics column selection exceeds the delivered "
                "source columns"
            )
        for point_state in state.states:
            if tuple(point_state.input_modes) != tuple(chunk.modes):
                raise ValueError(
                    "trajectory-statistics tile state modes disagree with the "
                    "batched chunk"
                )
            if float(point_state.dt) != float(chunk.dt):
                raise ValueError(
                    "trajectory-statistics tile state sample dt disagrees "
                    "with the batched chunk"
                )
        if int(chunk.n_new) <= 0:
            return
        values = chunk.samples
        n_points = state.n_points
        n_traj = state.n_traj
        n_rows = n_points * n_traj
        if values.shape[0] != n_rows:
            raise ValueError(
                f"trajectory-statistics tile carries {int(values.shape[0])} "
                f"rows but the state holds {n_points} x {n_traj}"
            )
        next_anchor = int(state.states[0].next_anchor)
        for point_state in state.states[1:]:
            if int(point_state.next_anchor) != next_anchor:
                raise ValueError(
                    "the scan points of one tile disagree on the next anchor "
                    f"({next_anchor} vs {int(point_state.next_anchor)}); "
                    "the streams are not aligned"
                )
        lag = int(state.max_lag)
        expected_anchor = max(0, int(chunk.sample_start) - lag)
        if next_anchor != expected_anchor:
            raise ValueError(
                f"trajectory_statistics {state.states[0].label!r} expects the "
                f"next anchor of sample {int(chunk.sample_start)} to be "
                f"{expected_anchor} but its state carries {next_anchor}; an "
                "anchor would be skipped or reduced twice"
            )
        anchor_start = next_anchor
        anchor_stop = max(anchor_start, int(chunk.sample_stop) - lag)
        n_anchors = anchor_stop - anchor_start
        if n_anchors <= 0:
            for point_state in state.states:
                point_state.samples_seen += int(chunk.n_new)
            return
        history = chunk.history
        need_history = anchor_start < int(chunk.sample_start)
        if need_history:
            take = int(chunk.sample_start) - anchor_start
            if history is None:
                raise ValueError(
                    f"trajectory_statistics {state.states[0].label!r} needs "
                    f"{take} history sample(s) before sample "
                    f"{int(chunk.sample_start)} but the tile delivered none"
                )
            if int(history.sample_stop) != int(chunk.sample_start) or int(
                history.n_samples
            ) < take:
                raise ValueError(
                    f"trajectory_statistics {state.states[0].label!r} needs the "
                    f"contiguous history [{int(chunk.sample_start) - take}, "
                    f"{int(chunk.sample_start)}) but the tile window covers "
                    f"[{history.sample_start}, {history.sample_stop})"
                )
        history_samples = None if history is None else history.samples
        history_start = 0 if history is None else int(history.sample_start)
        history_len = 0 if history is None else int(history.n_samples)
        # ``time_chunk_samples`` bounds how many anchors one backend operation
        # reduces, exactly as in the per-point entry; the statistical segment
        # boundaries stay this plugin's own grid, so a window and a segment
        # overlap in their own right and neither defines the other.
        step = max(1, int(cast(Any, self.analyser.config).time_chunk_samples))
        for window_start in range(anchor_start, anchor_stop, step):
            window_stop = min(anchor_stop, window_start + step)
            for block in range(state.blocks):
                segment_start = int(state.boundaries[block])
                segment_stop = int(state.boundaries[block + 1])
                overlap = min(window_stop, segment_stop) - max(
                    window_start, segment_start
                )
                if overlap <= 0:
                    continue
                first = max(window_start, segment_start) - window_start
                last = min(window_stop, segment_stop) - window_start
                state.fused.fold(
                    values,
                    first=first,
                    last=last,
                    sums=state.backing["sums"],
                    sums_error=state.backing["sums_error"],
                    block_sums=state.backing["block_sums"][block],
                    block_sums_error=state.backing["block_sums_error"][block],
                    anchor_first=window_start,
                    sample_start=int(chunk.sample_start),
                    history=history_samples,
                    history_start=history_start,
                    history_len=history_len,
                )
                state.backing["block_counts"][:, block] += int(overlap)
        state.backing["counts"] += int(n_anchors)
        for point_state in state.states:
            point_state.next_anchor = anchor_stop
            point_state.samples_seen += int(chunk.n_new)

    def consume(
        self,
        chunk: TimeChunk,
        state: TrajectoryStatisticsTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        del context
        # The per-point entry reduces every delivered sample exactly as the
        # batched one does, so it refuses a padded window the same way.
        require_unpadded_window(
            chunk, label="trajectory-statistics", entry="point delivery"
        )
        if chunk.n_new <= 0:
            return
        config = cast(Any, self.analyser.config)
        samples = chunk.samples
        start = int(chunk.sample_start)
        window = anchor_window(
            samples,
            sample_start=start,
            next_anchor=int(state.next_anchor),
            max_lag=state.max_lag,
            history=chunk.history,
            who=f"trajectory_statistics {state.label!r}",
        )
        state.samples_seen += chunk.n_new
        if window.n_anchors <= 0:
            return
        anchor_start = window.anchor_start
        anchor_stop = window.anchor_stop
        # ``time_chunk_samples`` is the largest number of anchors one backend
        # operation may fold: every implementation, the generated kernel and
        # the generic fold alike, reduces the anchor range in windows of that
        # size, and only the *segment* boundaries stay a matter of each
        # plugin's own grid. The generic fold therefore never materialises an
        # evaluated window wider than the configured bound, which is what the
        # planner bills.
        step = max(1, int(config.time_chunk_samples))
        lag = int(state.max_lag)
        for first in range(anchor_start, anchor_stop, step):
            last = min(anchor_stop, first + step)
            samples = _anchor_slice(
                window.samples, first - anchor_start, last - anchor_start, lag
            )
            if state.fused is not None and _fold_fused(state, samples, first, last):
                continue
            values = (
                evaluate_multitime(state.compiled, samples)
                if state.compiled is not None
                else _selected(samples, state.columns)
            )
            state.core.fold(values, first, last)
        state.next_anchor = anchor_stop

    def finalize(
        self, state: TrajectoryStatisticsTimeState, end: TimeChunkEnd
    ) -> Mapping[str, Any]:
        """Emit the complete typed product of this point's trajectories."""
        counts = np.asarray(state.core.counts, dtype=COUNT_DTYPE)
        if counts.size == 0:
            raise RuntimeError("trajectory_statistics state holds no trajectory")
        if int(counts.min()) != int(counts.max()):
            raise RuntimeError(
                "trajectory_statistics trajectories received different sample "
                f"counts {counts.tolist()}; the ensemble is not aligned"
            )
        n_samples = int(counts[0])
        # The node's own stream carries one anchor per sample minus the shared
        # maximum lag: with the delayed observables the last L samples of the
        # delivered record complete no anchor.
        lag = state.max_lag
        expected = int(end.valid_samples) - lag
        if n_samples != expected:
            raise RuntimeError(
                f"trajectory_statistics {state.label!r} reduced {n_samples} "
                f"anchor(s) but the stream delivered {int(end.valid_samples)} "
                f"sample(s), which carries {expected} anchor(s) at maximum lag "
                f"{lag}"
            )
        if int(state.boundaries[-1]) != n_samples:
            raise RuntimeError(
                "the statistical segmentation needs the final record length: "
                f"prepared for {int(state.boundaries[-1])} anchor(s), the "
                f"stream ended at {n_samples}. A record whose length is not "
                "known in advance cannot be segmented by the planned "
                "boundaries."
            )
        totals = state.core.host_totals()
        counts_per_block = totals["block_counts"]
        if int(np.sum(counts_per_block)) != n_samples:
            raise RuntimeError(
                "the per-segment sample counts sum to "
                f"{int(np.sum(counts_per_block))} instead of the {n_samples} "
                "samples consumed; a chunk crossed a segment boundary without "
                "being split"
            )
        config = cast(Any, self.analyser.config)
        return build_statistics_product(
            label=state.label,
            t0=state.t0,
            dt=state.dt,
            block_counts=counts_per_block,
            block_mean=block_means(totals["block_sums"], counts_per_block),
            total_sum=totals["sums"],
            time_covariance=(
                None
                if totals["cov_scatter"] is None
                else totals["cov_scatter"] / float(n_samples)
            ),
            channel_names=state.names,
            units=state.units,
            definition={
                **config.model_dump(mode="json"),
                "source": "observables" if config.observables else "channels",
                "reduction": "time_streamed",
            },
        )

    def checkpoint(self, state: TrajectoryStatisticsTimeState) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable host arrays."""
        from ..contracts.snapshot import portable_snapshot_payload

        core = state.core
        payload = {
            "label": state.label,
            "names": list(state.names),
            "units": state.units,
            "t0": state.t0,
            "dt": state.dt,
            "columns": list(state.columns),
            "input_modes": list(state.input_modes),
            "boundaries": np.array(state.boundaries, dtype=COUNT_DTYPE),
            "next_anchor": int(state.next_anchor),
            "samples_seen": int(state.samples_seen),
            "counts": np.array(core.counts, dtype=COUNT_DTYPE),
            "block_counts": np.array(core.block_counts, dtype=COUNT_DTYPE),
            "sums": convert_to_numpy(core.sums),
            "sums_error": convert_to_numpy(core.sums_error),
            "block_sums": convert_to_numpy(core.block_sums),
            "block_sums_error": convert_to_numpy(core.block_sums_error),
        }
        if core.covariance:
            payload["cov_mean"] = convert_to_numpy(core.cov_mean)
            payload["cov_scatter"] = convert_to_numpy(core.cov_scatter)
        return portable_snapshot_payload(payload)

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> TrajectoryStatisticsTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan
        payload = snapshot
        boundaries = np.asarray(payload["boundaries"], dtype=COUNT_DTYPE).copy()
        names = tuple(str(name) for name in payload["names"])
        counts = np.asarray(payload["counts"], dtype=COUNT_DTYPE)
        core = StatisticsAccumulatorCore(
            n_traj=int(counts.shape[0]),
            n_channels=len(names),
            blocks=int(boundaries.shape[0] - 1),
            boundaries=boundaries,
            covariance="cov_scatter" in payload,
            backend=backend,
        )
        for name in (
            "counts",
            "block_counts",
            "sums",
            "sums_error",
            "block_sums",
            "block_sums_error",
        ):
            setattr(core, name, np.array(payload[name]))
        if core.covariance:
            core.cov_mean = np.array(payload["cov_mean"])
            core.cov_scatter = np.array(payload["cov_scatter"])
        input_modes = tuple(int(mode) for mode in payload.get("input_modes", ()))
        compiled = (
            self.analyser.compile_for(input_modes)
            if input_modes and cast(Any, self.analyser.config).observables
            else None
        )
        state = TrajectoryStatisticsTimeState(
            label=str(payload["label"]),
            names=names,
            units=str(payload.get("units", "")),
            t0=float(payload["t0"]),
            dt=float(payload["dt"]),
            compiled=compiled,
            input_modes=input_modes,
            columns=tuple(int(column) for column in payload["columns"]),
            boundaries=boundaries,
            core=core,
            fallback_reason="restored_state_uses_generic_fold",
        )
        state.next_anchor = int(payload["next_anchor"])
        state.samples_seen = int(payload.get("samples_seen", 0))
        return state

    def close(self, state: TrajectoryStatisticsTimeState) -> None:
        """Release the host accumulators of one finalized state."""
        del state


def _selected(samples: Any, columns: tuple[int, ...]) -> Any:
    """Return the configured channel columns of one window."""
    if tuple(columns) == tuple(range(int(samples.shape[2]))):
        return samples
    return samples[:, :, list(columns)]


def _shared_boundaries(boundaries: np.ndarray) -> np.ndarray:
    """Return one immutable boundary array shared by every state of a node.

    A synchronized tile segments every scan point identically, so one array
    is created per prepared node and handed to every point state and its
    batch core; a per-point ``.copy()`` would duplicate the same data once
    per scan point (M10a P1-2).
    """
    shared = np.asarray(boundaries, dtype=COUNT_DTYPE)
    shared.flags.writeable = False
    return shared

def _anchor_slice(samples: Any, first: int, last: int, lag: int) -> Any:
    """Return the sample view of the anchors ``[first, last)`` of one window.

    The window carries ``lag`` trailing samples beyond its last anchor, so the
    anchors ``[first, last)`` are the view ``[first, last + lag)``: a borrowed
    view of the same buffer, never a copy, and never wider than the configured
    anchor bound.
    """
    stop = min(int(samples.shape[1]), int(last) + int(lag))
    return samples[:, int(first) : stop, :]


def _fold_fused(
    state: TrajectoryStatisticsTimeState,
    samples: Any,
    anchor_start: int,
    anchor_stop: int,
) -> bool:
    """Reduce one anchor range straight from the samples with the generated kernel.

    ``samples`` is the window starting at ``anchor_start`` and carrying the
    shared lookahead, so local anchor index ``a - anchor_start`` reads the
    samples ``a .. a + max_lag`` it needs. Every statistical segment the range
    overlaps is reduced by its own launch and its part sums are added to the
    core's compensated accumulators, exactly where the generic fold would add
    its own window sums. Returns ``False`` when no segment overlaps, so the
    caller keeps the generic fold instead of losing the contribution from the
    total.
    """
    core = state.core
    boundaries = core.boundaries
    overlaps: list[tuple[int, int, int, int]] = []
    for block in range(int(core.blocks)):
        segment_start = int(boundaries[block])
        segment_stop = int(boundaries[block + 1])
        overlap = min(int(anchor_stop), segment_stop) - max(
            int(anchor_start), segment_start
        )
        if overlap <= 0:
            continue
        overlaps.append(
            (
                block,
                max(int(anchor_start), segment_start) - int(anchor_start),
                min(int(anchor_stop), segment_stop) - int(anchor_start),
                overlap,
            )
        )
    if not overlaps:
        return False
    for block, first, last, overlap in overlaps:
        state.fused.fold(
            samples,
            first=first,
            last=last,
            sums=core.sums,
            sums_error=core.sums_error,
            block_sums=core.block_sums[block],
            block_sums_error=core.block_sums_error[block],
            anchor_first=int(anchor_start),
            sample_start=int(anchor_start),
        )
        core.block_counts[block] += int(overlap)
    core.counts += int(anchor_stop) - int(anchor_start)
    return True


def _capabilities(analyser: Any) -> TimeConsumerCapabilities:
    """Build the capability record of one statistics reduction."""
    config = cast(Any, analyser.config)
    declaration = _declaration(config)
    lag = max_multitime_lag(config.observables) if config.observables else 0
    return TimeConsumerCapabilities(
        kind="time_reduction",
        bounded_state=True,
        batched_delivery=True,
        max_lookahead_samples=lag,
        max_history_samples=lag,
        allows_empty_chunks=True,
        supports_early_termination=False,
        supports_restore=True,
        retains_history=lag > 0,
        requires_sampling_stride=None,
        state_bytes_per_trajectory=declaration.state_bytes_per_trajectory,
        state_bytes_per_point=declaration.state_bytes_per_point,
        host_state_bytes_per_trajectory=declaration.host_state_bytes_per_trajectory,
        host_state_bytes_per_point=declaration.host_state_bytes_per_point,
        real_channels=declaration.real_channels,
    )
