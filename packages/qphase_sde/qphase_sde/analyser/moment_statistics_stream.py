"""Time-streaming consumer of the c-number occupation moments.

The materialized reference of :mod:`~qphase_sde.analyser.moment_statistics`
reads a complete record and reduces it in bounded time chunks. This module
performs the same reduction while the record is being produced: every chunk of
samples is folded into per-trajectory sufficient statistics, and the trailing
post-processing (g2, covariance, leave-one-trajectory-out jackknife) runs once
on the complete ensemble.

The state per trajectory is exactly what §7.1 asks for: the intensity moments
of the selected modes, the joint intensity products, the sample count and the
per-statistical-segment sums. Nothing of the record survives a chunk.

Numerics (§7.3): the accumulated quantities are sums of non-negative reals, so
there is no cancellation between terms; what remains is floating-point drift on
long records. Every accumulator therefore uses float64 with Neumaier
compensation, and the per-chunk reduction is the backend's pairwise sum. The
sample count is a 64-bit integer.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from qphase.backend.xputil import convert_to_numpy, get_xp

from ..contracts.snapshot import portable_snapshot_payload
from ..contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
    TimeTileChunk,
    require_unpadded_window,
)
from ..numerics.compensation import neumaier_add
from .reduction_execution import prepare_reduction

__all__ = [
    "MomentStatisticsTimeConsumer",
    "MomentStatisticsTimeState",
    "MomentStatisticsTileState",
]


class MomentStatisticsTimeState:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    ``sums``/``products`` are per-trajectory sums of ``n_i`` and ``n_i n_j``
    with a Neumaier compensation term each; ``block_sums``/``block_products``
    are the same sums restricted to one statistical segment. ``counts`` counts
    the valid samples each trajectory contributed, so a segment sum is never
    divided by the wrong length.
    """

    __slots__ = (
        "label",
        "modes",
        "t0",
        "dt",
        "counts",
        "sums",
        "sums_error",
        "products",
        "products_error",
        "block_sums",
        "block_sums_error",
        "block_products",
        "block_products_error",
        "block_counts",
        "boundaries",
        "n_samples_seen",
        "fused",
        "reduction",
        "fallback_reason",
    )

    def __init__(
        self,
        *,
        label: str,
        modes: tuple[int, ...],
        t0: float,
        dt: float,
        n_traj: int,
        blocks: int,
        boundaries: np.ndarray,
        backend: Any = None,
        fused: Any = None,
        reduction: Any = None,
        fallback_reason: str = "",
        arrays: Mapping[str, Any] | None = None,
    ) -> None:
        n_modes = len(modes)
        self.label = label
        self.modes = modes
        self.t0 = float(t0)
        self.dt = float(dt)
        self.fused = fused
        self.reduction = reduction
        self.fallback_reason = fallback_reason
        # The accumulators live wherever the samples live, so a chunk is folded
        # without a host round trip; only the finalize/checkpoint boundary
        # moves the small products to the host (§8.2.2).
        if arrays is not None:
            self.counts = arrays["counts"]
            self.sums = arrays["sums"]
            self.sums_error = arrays["sums_error"]
            self.products = arrays["products"]
            self.products_error = arrays["products_error"]
            self.block_sums = arrays["block_sums"]
            self.block_sums_error = arrays["block_sums_error"]
            self.block_products = arrays["block_products"]
            self.block_products_error = arrays["block_products_error"]
            self.block_counts = arrays["block_counts"]
        else:
            backend = backend if backend is not None else _host_backend()
            self.counts = np.zeros((n_traj,), dtype=np.int64)
            self.sums = backend.zeros((n_traj, n_modes), dtype=np.float64)
            self.sums_error = backend.zeros((n_traj, n_modes), dtype=np.float64)
            self.products = backend.zeros(
                (n_traj, n_modes, n_modes), dtype=np.float64
            )
            self.products_error = backend.zeros(
                (n_traj, n_modes, n_modes), dtype=np.float64
            )
            self.block_sums = backend.zeros(
                (blocks, n_traj, n_modes), dtype=np.float64
            )
            self.block_sums_error = backend.zeros(
                (blocks, n_traj, n_modes), dtype=np.float64
            )
            self.block_products = backend.zeros(
                (blocks, n_traj, n_modes, n_modes), dtype=np.float64
            )
            self.block_products_error = backend.zeros(
                (blocks, n_traj, n_modes, n_modes), dtype=np.float64
            )
            self.block_counts = np.zeros((blocks,), dtype=np.int64)
        self.boundaries = boundaries
        self.n_samples_seen = 0

    @property
    def n_blocks(self) -> int:
        """Number of statistical segments."""
        return int(self.block_sums.shape[0])


def _host_backend() -> Any:
    """Return a minimal ``zeros`` provider for host-side states."""

    def zeros(shape: Any, dtype: Any = np.float64) -> np.ndarray:
        return np.zeros(shape, dtype)

    return SimpleNamespace(zeros=zeros)


class MomentStatisticsTileState:
    """Point-major batched accumulators of one tile of scan points.

    Every scan point keeps its own independent state; the device arrays are
    one contiguous tile buffer whose row ``p * B + b`` belongs to trajectory
    ``b`` of point ``p``, so one generated-kernel launch reduces every point of
    a delivery without copying the tile. The per-point states hold views of
    that buffer, so ``finalize``, ``checkpoint`` and ``restore`` keep their
    per-point contract and byte layout.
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
        "n_modes",
        "blocks",
    )

    def __init__(
        self,
        *,
        states: tuple[MomentStatisticsTimeState, ...],
        backing: dict[str, Any],
        fused: Any,
        reduction: Any,
        columns: tuple[int, ...],
        boundaries: np.ndarray,
        n_traj: int,
    ) -> None:
        self.states = states
        self.backing = backing
        self.fused = fused
        self.reduction = reduction
        self.columns = columns
        self.boundaries = boundaries
        self.n_points = len(states)
        self.n_traj = int(n_traj)
        self.n_modes = len(states[0].modes)
        self.blocks = int(states[0].block_sums.shape[0])


class MomentStatisticsTimeConsumer:
    """Accumulate occupation moments while the record is produced.

    The consumer is stateless between runs: ``prepare`` returns an independent
    :class:`MomentStatisticsTimeState` per point and batch, so two scan points
    or two trajectory batches never share history.
    """

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser
        self.last_batch_fallback_reason = ""

    # -- contract ---------------------------------------------------------

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation half of the time-streaming contract."""
        config = cast(Any, self.analyser.config)
        channels = None if config.modes is None else len(config.modes)
        return self._capabilities(channels, resolved=channels is not None)

    def resolve_capabilities(self, schema: Any) -> TimeConsumerCapabilities:
        """Resolve the capabilities against the actual input stream schema."""
        config = cast(Any, self.analyser.config)
        if config.modes is None:
            channels = len(schema.modes) if getattr(schema, "modes", ()) else None
        elif getattr(schema, "modes", ()):
            incoming = {int(mode) for mode in schema.modes}
            channels = sum(1 for mode in config.modes if int(mode) in incoming)
        else:
            channels = len(config.modes)
        return self._capabilities(channels, resolved=channels is not None)

    def _capabilities(
        self, channels: int | None, *, resolved: bool
    ) -> TimeConsumerCapabilities:
        """Build the capability record for a resolved (or unresolved) count."""
        from .moment_statistics import _time_streaming_declaration

        config = cast(Any, self.analyser.config)
        declaration = _time_streaming_declaration(
            config, resolved_channels=channels
        )
        return TimeConsumerCapabilities(
            kind="time_reduction",
            bounded_state=True,
            batched_delivery=True,
            channels_resolved_at_runtime=not resolved,
            max_lookahead_samples=0,
            max_history_samples=0,
            allows_empty_chunks=True,
            supports_early_termination=False,
            supports_restore=True,
            retains_history=False,
            requires_sampling_stride=None,
            state_bytes_per_trajectory=declaration.state_bytes_per_trajectory,
            state_bytes_per_point=declaration.state_bytes_per_point,
            host_state_bytes_per_trajectory=declaration.host_state_bytes_per_trajectory,
            host_state_bytes_per_point=declaration.host_state_bytes_per_point,
            real_channels=channels,
        )

    def prepare(
        self, schema: TimeConsumerSchema, plan: Any, backend: Any
    ) -> MomentStatisticsTimeState:
        """Create the independent state of one point's trajectory batch.

        The reduction description is resolved against the prepared input and
        the implementation it selects is built here, once per state, **before**
        any sample of the stream is consumed: a fallback therefore either
        applies to the whole stream or never, and the state layout is the same
        under both implementations.
        """
        del plan
        blocks = int(self.analyser.config.time_blocks)
        boundaries = self._boundaries(schema.planned_samples, blocks)
        modes = tuple(int(mode) for mode in schema.modes)
        provider = getattr(self.analyser, "reduction_spec", None)
        reduction = provider(schema) if callable(provider) else None
        fused, reason = prepare_reduction(
            reduction, backend=backend, delivered_columns=len(modes)
        )
        return MomentStatisticsTimeState(
            label=str(schema.label),
            modes=modes,
            t0=float(schema.t0),
            dt=float(schema.dt),
            n_traj=int(schema.n_traj),
            blocks=max(1, len(boundaries) - 1),
            boundaries=boundaries,
            backend=backend,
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
    ) -> MomentStatisticsTileState | None:
        """Prepare one point-major state of a whole scan tile (§5.1).

        The same reduction description the planner resolved selects the
        implementation: when the generated kernel is not available for this
        backend or structure the method returns ``None`` and the schedule keeps
        the per-point path of every point. Nothing is consumed here and the
        arrays are allocated only after the implementation is known.
        """
        del plan
        self.last_batch_fallback_reason = ""
        schema_list = tuple(schemas)
        if not schema_list:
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
        provider = getattr(self.analyser, "reduction_spec", None)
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
        n_traj = int(ref.n_traj)
        n_points = len(schema_list)
        n_modes = len(modes)
        blocks = int(self.analyser.config.time_blocks)
        boundaries = self._boundaries(int(ref.planned_samples), blocks)
        n_blocks = max(1, len(boundaries) - 1)
        rows = n_points * n_traj
        backing: dict[str, Any] = {
            "sums": backend.zeros((rows, n_modes), dtype=np.float64),
            "sums_error": backend.zeros((rows, n_modes), dtype=np.float64),
            "products": backend.zeros(
                (rows, n_modes, n_modes), dtype=np.float64
            ),
            "products_error": backend.zeros(
                (rows, n_modes, n_modes), dtype=np.float64
            ),
            "block_sums": backend.zeros(
                (n_blocks, rows, n_modes), dtype=np.float64
            ),
            "block_sums_error": backend.zeros(
                (n_blocks, rows, n_modes), dtype=np.float64
            ),
            "block_products": backend.zeros(
                (n_blocks, rows, n_modes, n_modes), dtype=np.float64
            ),
            "block_products_error": backend.zeros(
                (n_blocks, rows, n_modes, n_modes), dtype=np.float64
            ),
            "counts": np.zeros((n_points, n_traj), dtype=np.int64),
            "block_counts": np.zeros((n_points, n_blocks), dtype=np.int64),
        }
        states: list[MomentStatisticsTimeState] = []
        for index, schema in enumerate(schema_list):
            first = index * n_traj
            stop = first + n_traj
            arrays = {
                "counts": backing["counts"][index],
                "sums": backing["sums"][first:stop],
                "sums_error": backing["sums_error"][first:stop],
                "products": backing["products"][first:stop],
                "products_error": backing["products_error"][first:stop],
                "block_sums": backing["block_sums"][:, first:stop, :],
                "block_sums_error": backing["block_sums_error"][
                    :, first:stop, :
                ],
                "block_products": backing["block_products"][:, first:stop, :, :],
                "block_products_error": backing["block_products_error"][
                    :, first:stop, :, :
                ],
                "block_counts": backing["block_counts"][index],
            }
            states.append(
                MomentStatisticsTimeState(
                    label=str(schema.label),
                    modes=modes,
                    t0=float(schema.t0),
                    dt=float(schema.dt),
                    n_traj=n_traj,
                    blocks=n_blocks,
                    boundaries=boundaries,
                    backend=backend,
                    fused=fused,
                    reduction=reduction,
                    arrays=arrays,
                )
            )
        self.last_batch_fallback_reason = ""
        return MomentStatisticsTileState(
            states=tuple(states),
            backing=backing,
            fused=fused,
            reduction=reduction,
            columns=mapped,
            boundaries=boundaries,
            n_traj=n_traj,
        )

    def consume_tile(
        self,
        chunk: TimeTileChunk,
        state: MomentStatisticsTileState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one point-major tile delivery into every point's state."""
        context.raise_if_cancelled()
        if not isinstance(chunk, TimeTileChunk):
            raise TypeError(
                "moment-statistics batched delivery needs a TimeTileChunk, "
                f"got {type(chunk).__name__}"
            )
        # The batched entry reduces every delivered sample of the tile; a
        # padded window (valid_length < n_new) is a different stream and is
        # refused instead of folded as if it were valid data.
        require_unpadded_window(
            chunk, label="moment-statistics", entry="batched delivery"
        )
        if int(chunk.n_points) != state.n_points:
            raise ValueError(
                f"moment-statistics tile holds {state.n_points} point state(s) "
                f"but received {chunk.n_points} point(s)"
            )
        if int(chunk.n_traj) != state.n_traj:
            raise ValueError(
                f"moment-statistics tile state expects {state.n_traj} "
                f"trajectories per point but received {chunk.n_traj}"
            )
        if tuple(chunk.columns) != state.columns:
            raise ValueError(
                f"moment-statistics kernel was prepared for columns "
                f"{list(state.columns)} but the tile delivers "
                f"{list(chunk.columns)}"
            )
        if max(state.columns, default=0) >= int(chunk.samples.shape[2]):
            raise ValueError(
                "moment-statistics column selection exceeds the delivered "
                "source columns"
            )
        for point_state in state.states:
            if tuple(point_state.modes) != tuple(chunk.modes):
                raise ValueError(
                    "moment-statistics tile state modes disagree with the "
                    "batched chunk"
                )
            if float(point_state.dt) != float(chunk.dt):
                raise ValueError(
                    "moment-statistics tile state sample dt disagrees with the "
                    "batched chunk"
                )
        if int(chunk.n_new) == 0:
            return
        values = chunk.samples
        window = int(self.analyser.config.time_chunk_samples)
        n_points = state.n_points
        n_traj = state.n_traj
        if values.shape[0] != n_points * n_traj:
            raise ValueError(
                f"moment-statistics tile carries {int(values.shape[0])} rows "
                f"but the state holds {n_points} x {n_traj}"
            )
        for start in range(int(chunk.sample_start), int(chunk.sample_stop), window):
            stop = min(int(chunk.sample_stop), start + window)
            first = start - int(chunk.sample_start)
            last = stop - int(chunk.sample_start)
            window_values = values[:, first:last, :]
            self._fold_tile_window(state, window_values, start, stop)
        state.backing["counts"] += int(chunk.n_new)
        for point_state in state.states:
            point_state.n_samples_seen += int(chunk.n_new)

    def _fold_tile_window(
        self,
        state: MomentStatisticsTileState,
        values: Any,
        start: int,
        stop: int,
    ) -> None:
        """Fold one time window of every point of the tile in one pass."""
        fused = state.fused
        if fused is None:  # pragma: no cover - prepare_tile refuses generic
            raise RuntimeError("batched moment reduction has no fused kernel")
        boundaries = state.boundaries
        backing = state.backing
        for block in range(state.blocks):
            segment_start = int(boundaries[block])
            segment_stop = int(boundaries[block + 1])
            overlap = min(stop, segment_stop) - max(start, segment_start)
            if overlap <= 0:
                continue
            first = max(start, segment_start) - int(start)
            last = min(stop, segment_stop) - int(start)
            fused.fold(
                values,
                first=first,
                last=last,
                sums=backing["sums"],
                sums_error=backing["sums_error"],
                products=backing["products"],
                products_error=backing["products_error"],
                block_sums=backing["block_sums"][block],
                block_sums_error=backing["block_sums_error"][block],
                block_products=backing["block_products"][block],
                block_products_error=backing["block_products_error"][block],
            )
            backing["block_counts"][:, block] += int(overlap)

    def consume(
        self,
        chunk: TimeChunk,
        state: MomentStatisticsTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        del context
        # The per-point entry reduces every delivered sample exactly as the
        # batched one does, so it refuses a padded window the same way.
        require_unpadded_window(
            chunk, label="moment-statistics", entry="point delivery"
        )
        if chunk.n_new == 0:
            return
        values = chunk.samples
        n_traj = int(values.shape[0])
        if n_traj != state.counts.shape[0]:
            raise ValueError(
                f"moment-statistics chunk holds {n_traj} trajectories but the "
                f"state was prepared for {state.counts.shape[0]}"
            )
        window = int(self.analyser.config.time_chunk_samples)
        for start in range(chunk.sample_start, chunk.sample_stop, window):
            stop = min(chunk.sample_stop, start + window)
            first = start - chunk.sample_start
            last = stop - chunk.sample_start
            self._fold(state, values[:, first:last, :], start, stop)
        state.n_samples_seen += int(chunk.n_new)

    def finalize(
        self, state: MomentStatisticsTimeState, end: TimeChunkEnd
    ) -> Mapping[str, Any]:
        """Emit the complete typed product of this point's trajectories."""
        from .moment_statistics import _build_moment_statistics_products

        counts = np.asarray(convert_to_numpy(state.counts))
        if counts.size == 0:
            raise RuntimeError("moment-statistics state holds no trajectory")
        if int(counts.min()) != int(counts.max()):
            raise RuntimeError(
                "moment-statistics trajectories received different sample "
                f"counts {counts.tolist()}; the ensemble is not aligned"
            )
        n_samples = int(counts[0])
        if n_samples != int(end.valid_samples):
            raise RuntimeError(
                f"moment-statistics consumed {n_samples} samples but the stream "
                f"stopped after {int(end.valid_samples)} valid samples"
            )
        if state.boundaries[-1] != n_samples:
            raise RuntimeError(
                "the statistical segmentation needs the final record length: "
                f"prepared for {int(state.boundaries[-1])} samples, the stream "
                f"ended at {n_samples}. A record whose length is not known in "
                "advance cannot be segmented by the planned boundaries."
            )
        analyser = self.analyser
        modes = list(state.modes)
        # One host transfer per accumulator: the compensated totals are the only
        # data that leaves the backend, and they leave once, here. Every array
        # handed to the summary is float64: the streaming reduction accumulates
        # in float64 (§7.3) and publishes float64, whatever precision the
        # record carries, so the plan bills the product as float64 as well.
        trajectory_sums = self._total(state.sums, state.sums_error)
        trajectory_products = self._total(state.products, state.products_error)
        payload = analyser._summarize(
            per_trajectory=np.asarray(
                trajectory_sums / float(n_samples), dtype=np.float64
            ),
            per_trajectory_product=np.asarray(
                trajectory_products / float(n_samples), dtype=np.float64
            ),
            block_occupation=self._block_mean(
                self._total(state.block_sums, state.block_sums_error),
                state.block_counts,
            ),
            block_product=self._block_mean(
                self._total(state.block_products, state.block_products_error),
                state.block_counts,
            ),
            modes=modes,
            n_samples=n_samples,
            t0=state.t0,
            dt=state.dt,
            boundaries=state.boundaries,
        )
        emitted = _build_moment_statistics_products(
            payload, scan_size=None, label=state.label
        )
        if not emitted:
            raise ValueError("moment_statistics produced no typed product")
        return emitted

    def checkpoint(self, state: MomentStatisticsTimeState) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable host arrays.

        Every accumulator is materialized on the host and the whole payload is
        validated at the SDE snapshot boundary, so what leaves this consumer is
        already portable: a device handle is converted here, never committed.
        """
        return portable_snapshot_payload(
            {
                "label": state.label,
                "modes": list(state.modes),
                "t0": state.t0,
                "dt": state.dt,
                "counts": np.array(state.counts),
                "sums": convert_to_numpy(state.sums),
                "sums_error": convert_to_numpy(state.sums_error),
                "products": convert_to_numpy(state.products),
                "products_error": convert_to_numpy(state.products_error),
                "block_sums": convert_to_numpy(state.block_sums),
                "block_sums_error": convert_to_numpy(state.block_sums_error),
                "block_products": convert_to_numpy(state.block_products),
                "block_products_error": convert_to_numpy(state.block_products_error),
                "block_counts": np.array(state.block_counts),
                "boundaries": np.array(state.boundaries),
                "n_samples_seen": int(state.n_samples_seen),
            }
        )

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> MomentStatisticsTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan, backend
        payload = snapshot
        modes = tuple(int(mode) for mode in payload["modes"])
        state = MomentStatisticsTimeState(
            label=str(payload["label"]),
            modes=modes,
            t0=float(payload["t0"]),
            dt=float(payload["dt"]),
            n_traj=int(np.asarray(payload["counts"]).shape[0]),
            blocks=int(np.asarray(payload["block_sums"]).shape[0]),
            boundaries=np.asarray(payload["boundaries"], dtype=np.int64).copy(),
            fallback_reason="restored_state_uses_generic_fold",
        )
        for name in (
            "counts",
            "sums",
            "sums_error",
            "products",
            "products_error",
            "block_sums",
            "block_sums_error",
            "block_products",
            "block_products_error",
            "block_counts",
        ):
            setattr(state, name, np.array(payload[name]))
        state.n_samples_seen = int(payload.get("n_samples_seen", 0))
        return state

    def close(self, state: MomentStatisticsTimeState) -> None:
        """Release the host accumulators of one finalized state."""
        del state

    # -- internals --------------------------------------------------------

    def _boundaries(self, planned_samples: int, blocks: int) -> np.ndarray:
        """Statistical segment boundaries of the whole valid record.

        One immutable array is created per prepared node and shared by every
        point state and its batch core of a tile: the segmentation of a
        synchronized tile is one fact, so a second copy of it would be a second
        array for data the states only ever read (M10a P1-2).
        """
        from .moment_statistics import _block_boundaries

        config = cast(Any, self.analyser.config)
        boundaries = _block_boundaries(
            int(planned_samples), int(blocks), int(config.min_block_samples)
        )
        boundaries = np.asarray(boundaries, dtype=np.int64)
        boundaries.flags.writeable = False
        return boundaries

    def _fold(
        self,
        state: MomentStatisticsTimeState,
        values: Any,
        start: int,
        stop: int,
    ) -> None:
        """Accumulate one time window of samples into every segment it covers.

        The implementation chosen at ``prepare`` decides which code folds the
        window; both accumulate into the state's own compensated arrays, so the
        published product, the boundary bookkeeping and the host counters are
        the same either way.
        """
        fused = state.fused
        if fused is not None and self._fold_fused(state, fused, values, start, stop):
            return
        xp = get_xp(values)
        intensity = xp.abs(values)
        intensity = intensity * intensity
        rows = xp.sum(intensity, axis=1)
        pairs = xp.einsum("rti,rtj->rij", intensity, intensity)
        count = int(stop - start)
        neumaier_add(state.sums, state.sums_error, rows, xp=xp)
        neumaier_add(state.products, state.products_error, pairs, xp=xp)
        state.counts += count
        boundaries = state.boundaries
        for block in range(state.n_blocks):
            segment_start = int(boundaries[block])
            segment_stop = int(boundaries[block + 1])
            overlap = min(stop, segment_stop) - max(start, segment_start)
            if overlap <= 0:
                continue
            if segment_start <= start and stop <= segment_stop:
                block_rows = rows
                block_pairs = pairs
            else:
                first = max(start, segment_start) - start
                last = min(stop, segment_stop) - start
                window = intensity[:, first:last, :]
                block_rows = xp.sum(window, axis=1)
                block_pairs = xp.einsum("rti,rtj->rij", window, window)
            neumaier_add(
                state.block_sums[block],
                state.block_sums_error[block],
                block_rows,
                xp=xp,
            )
            neumaier_add(
                state.block_products[block],
                state.block_products_error[block],
                block_pairs,
                xp=xp,
            )
            state.block_counts[block] += int(overlap)

    def _fold_fused(
        self,
        state: MomentStatisticsTimeState,
        fused: Any,
        values: Any,
        start: int,
        stop: int,
    ) -> bool:
        """Fold one window with the generated occupation-moment kernel.

        Every statistical segment the window overlaps is reduced by its own
        launch over its own sample range, and the kernel's part sums are added
        to the state's compensated accumulators with the same Neumaier rule the
        generic fold uses. Returns ``False`` when no segment overlaps (a window
        outside the prepared segmentation), so the caller falls back to the
        generic fold instead of dropping the contribution from the total.
        """
        boundaries = state.boundaries
        overlaps: list[tuple[int, int, int, int]] = []
        for block in range(state.n_blocks):
            segment_start = int(boundaries[block])
            segment_stop = int(boundaries[block + 1])
            overlap = min(int(stop), segment_stop) - max(int(start), segment_start)
            if overlap <= 0:
                continue
            overlaps.append(
                (
                    block,
                    max(int(start), segment_start) - int(start),
                    min(int(stop), segment_stop) - int(start),
                    overlap,
                )
            )
        if not overlaps:
            return False
        for block, first, last, overlap in overlaps:
            fused.fold(
                values,
                first=first,
                last=last,
                sums=state.sums,
                sums_error=state.sums_error,
                products=state.products,
                products_error=state.products_error,
                block_sums=state.block_sums[block],
                block_sums_error=state.block_sums_error[block],
                block_products=state.block_products[block],
                block_products_error=state.block_products_error[block],
            )
            state.block_counts[block] += int(overlap)
        state.counts += int(stop) - int(start)
        return True

    @staticmethod
    def _total(total: Any, error: Any) -> np.ndarray:
        """Combine a compensated total with its error term, on the host."""
        return np.asarray(convert_to_numpy(total + error), dtype=np.float64)

    @staticmethod
    def _block_mean(totals: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Per-segment mean over trajectories, divided by the real count."""
        means = []
        for block, total in enumerate(totals):
            count = int(counts[block])
            means.append(
                np.asarray(np.mean(total, axis=0), dtype=np.float64)
                / float(max(count, 1))
            )
        return np.asarray(means, dtype=np.float64)
