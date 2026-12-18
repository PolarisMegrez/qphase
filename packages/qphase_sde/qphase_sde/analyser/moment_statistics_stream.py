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
)
from ..numerics.compensation import neumaier_add
from .reduction_execution import prepare_reduction

__all__ = ["MomentStatisticsTimeConsumer", "MomentStatisticsTimeState"]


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
        backend = backend if backend is not None else _host_backend()
        self.counts = np.zeros((n_traj,), dtype=np.int64)
        self.sums = backend.zeros((n_traj, n_modes), dtype=np.float64)
        self.sums_error = backend.zeros((n_traj, n_modes), dtype=np.float64)
        self.products = backend.zeros((n_traj, n_modes, n_modes), dtype=np.float64)
        self.products_error = backend.zeros(
            (n_traj, n_modes, n_modes), dtype=np.float64
        )
        self.block_sums = backend.zeros((blocks, n_traj, n_modes), dtype=np.float64)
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


class MomentStatisticsTimeConsumer:
    """Accumulate occupation moments while the record is produced.

    The consumer is stateless between runs: ``prepare`` returns an independent
    :class:`MomentStatisticsTimeState` per point and batch, so two scan points
    or two trajectory batches never share history.
    """

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser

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

    def consume(
        self,
        chunk: TimeChunk,
        state: MomentStatisticsTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        del context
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
        """Statistical segment boundaries of the whole valid record."""
        from .moment_statistics import _block_boundaries

        config = cast(Any, self.analyser.config)
        return _block_boundaries(
            int(planned_samples), int(blocks), int(config.min_block_samples)
        )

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
