"""Time-streaming reduction of the Hermitian quadratic-observable moments.

The materialized reference of :mod:`~qphase_sde.analyser.quadratic_moments`
reads a complete record and reduces it in bounded time chunks. This module
performs the same reduction while the record is produced: every chunk is
mapped through the shared quadratic form ``Re(alpha^dagger Q alpha) - c`` of
:mod:`~qphase_sde.numerics.observable` and folded into per-trajectory raw
moment sums, and the trailing post-processing (central moments, cumulants,
trajectory SEM and the cumulant jackknife) runs once on the complete ensemble.

The state per trajectory is exactly what §7.1 asks for: the compiled observable
matrices and their centers, the raw moment sums of orders ``1 .. max_order`` of
each observable and the same sums restricted to each statistical segment of
``time_blocks``. Nothing of the record survives a chunk; the matrices and
centers are staged once per point on the backend the samples live on.

Numerics: the observable is a *centered* quadratic form, so a large direct
current is already removed before the powers are accumulated — the centered
value is what enters every power, and the moments therefore keep their
fluctuations instead of cancelling against a large mean. The accumulators are
float64 with Neumaier compensation (§7.3) whatever precision the record carries;
the sample count is a 64-bit integer.

The segmentation divides the *planned* valid length into
``floor(k * S / K)`` samples through the existing block boundaries, so an early
stop is refused instead of segmenting a truncated record.
"""

from __future__ import annotations

from collections.abc import Mapping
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
from ..numerics.observable import (
    compile_quadratic_observables,
    evaluate_quadratic_observables,
    stage_quadratic_observables_for_dtype,
)

__all__ = ["QuadraticMomentTimeConsumer", "QuadraticMomentTimeState"]


class QuadraticMomentTimeState:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    ``sums``/``sums_error`` hold the per-trajectory raw moment sums of every
    observable and order with their Neumaier compensation, ``block_sums``/
    ``block_sums_error`` the same sums restricted to one statistical segment.
    ``matrices``/``centers`` are the staged observable definition (the compiled
    host arrays are kept alongside for the published provenance).
    """

    __slots__ = (
        "label",
        "modes",
        "names",
        "t0",
        "dt",
        "compiled",
        "matrices",
        "centers",
        "counts",
        "sums",
        "sums_error",
        "block_sums",
        "block_sums_error",
        "block_counts",
        "boundaries",
        "n_samples_seen",
    )

    def __init__(
        self,
        *,
        label: str,
        modes: tuple[int, ...],
        names: tuple[str, ...],
        t0: float,
        dt: float,
        compiled: Any,
        matrices: Any,
        centers: Any,
        n_traj: int,
        order: int,
        blocks: int,
        boundaries: np.ndarray,
        backend: Any,
    ) -> None:
        n_observables = len(names)
        self.label = label
        self.modes = modes
        self.names = names
        self.t0 = float(t0)
        self.dt = float(dt)
        self.compiled = compiled
        self.matrices = matrices
        self.centers = centers
        self.counts = np.zeros((n_traj,), dtype=np.int64)
        self.sums = backend.zeros((n_traj, n_observables, order), dtype=np.float64)
        self.sums_error = backend.zeros(
            (n_traj, n_observables, order), dtype=np.float64
        )
        self.block_sums = backend.zeros(
            (blocks, n_traj, n_observables, order), dtype=np.float64
        )
        self.block_sums_error = backend.zeros(
            (blocks, n_traj, n_observables, order), dtype=np.float64
        )
        self.block_counts = np.zeros((blocks,), dtype=np.int64)
        self.boundaries = boundaries
        self.n_samples_seen = 0

    @property
    def n_blocks(self) -> int:
        """Number of statistical segments."""
        return int(self.block_sums.shape[0])

    @property
    def n_traj(self) -> int:
        """Number of trajectories in this stream."""
        return int(self.counts.shape[0])

    @property
    def max_order(self) -> int:
        """Highest retained raw moment order."""
        return int(self.sums.shape[2])


class QuadraticMomentTimeConsumer:
    """Accumulate the quadratic-observable moments while the record is produced."""

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser

    # -- contract ---------------------------------------------------------

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation half of the time-streaming contract."""
        channels = _resolved_channel_count(self.analyser)
        return self._capabilities(channels, resolved=channels is not None)

    def resolve_capabilities(self, schema: Any) -> TimeConsumerCapabilities:
        """Resolve the capabilities against the actual input stream schema."""
        config = cast(Any, self.analyser.config)
        incoming = tuple(int(mode) for mode in getattr(schema, "modes", ()))
        if config.modes is None:
            channels = len(incoming) if incoming else None
        elif incoming:
            present = set(incoming)
            channels = sum(1 for mode in config.modes if int(mode) in present)
        else:
            channels = len(config.modes)
        return self._capabilities(channels, resolved=channels is not None)

    def _capabilities(
        self, channels: int | None, *, resolved: bool
    ) -> TimeConsumerCapabilities:
        """Build the capability record for a resolved (or unresolved) count."""
        from .quadratic_moments import _time_streaming_declaration

        config = cast(Any, self.analyser.config)
        declaration = _time_streaming_declaration(config, resolved_channels=channels)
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
    ) -> QuadraticMomentTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan
        config = cast(Any, self.analyser.config)
        from .quadratic_moments import _block_boundaries

        planned = int(schema.planned_samples)
        if planned < 1:
            raise ValueError(
                "quadratic_moments needs a known, positive number of samples to "
                f"segment the record, got {planned}"
            )
        if int(schema.n_traj) < 1:
            raise ValueError(
                "quadratic_moments needs at least one trajectory per stream"
            )
        modes = tuple(int(mode) for mode in schema.modes)
        if not modes:
            raise ValueError("quadratic_moments reads no channel of its stream")
        compiled = compile_quadratic_observables(
            config.observables, len(modes), float(config.hermitian_tolerance)
        )
        matrices, centers = stage_quadratic_observables_for_dtype(
            compiled, schema.dtype, backend
        )
        boundaries = _block_boundaries(
            planned, int(config.time_blocks), int(config.min_block_samples)
        )
        return QuadraticMomentTimeState(
            label=str(schema.label),
            modes=modes,
            names=tuple(compiled.names),
            t0=float(schema.t0),
            dt=float(schema.dt),
            compiled=compiled,
            matrices=matrices,
            centers=centers,
            n_traj=int(schema.n_traj),
            order=int(config.max_order),
            blocks=max(1, len(boundaries) - 1),
            boundaries=boundaries,
            backend=backend,
        )

    def consume(
        self,
        chunk: TimeChunk,
        state: QuadraticMomentTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        if chunk.n_new == 0:
            return
        values = chunk.samples
        if int(values.shape[0]) != state.n_traj:
            raise ValueError(
                f"quadratic_moments chunk holds {int(values.shape[0])} "
                f"trajectories but the state was prepared for {state.n_traj}"
            )
        if int(values.shape[2]) != len(state.modes):
            raise ValueError(
                f"quadratic_moments chunk holds {int(values.shape[2])} channel(s) "
                f"but its state reads the {len(state.modes)} mode(s) "
                f"{list(state.modes)}"
            )
        if not np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(
                "quadratic_moments consumes complex field amplitudes, got dtype "
                f"{values.dtype}"
            )
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        if stop > int(state.boundaries[-1]):
            raise RuntimeError(
                f"quadratic_moments {state.label!r} received samples up to "
                f"{stop} but the planned record ends at "
                f"{int(state.boundaries[-1])}; the planned segmentation cannot "
                "place them in a segment"
            )
        window = int(cast(Any, self.analyser.config).time_chunk_samples)
        order_count = state.max_order
        boundaries = state.boundaries
        backend = context.backend
        for block in range(state.n_blocks):
            segment_start = int(boundaries[block])
            segment_stop = int(boundaries[block + 1])
            overlap_start = max(start, segment_start)
            overlap_stop = min(stop, segment_stop)
            if overlap_stop <= overlap_start:
                continue
            for first in range(overlap_start, overlap_stop, window):
                last = min(overlap_stop, first + window)
                selected = values[:, first - start : last - start, :]
                observable = evaluate_quadratic_observables(
                    selected,
                    state.matrices,
                    state.centers,
                    backend=backend,
                )
                xp = get_xp(observable)
                power = observable
                for order in range(order_count):
                    rows = xp.sum(power, axis=1)
                    neumaier_add(
                        state.sums[:, :, order],
                        state.sums_error[:, :, order],
                        rows,
                        xp=xp,
                    )
                    neumaier_add(
                        state.block_sums[block, :, :, order],
                        state.block_sums_error[block, :, :, order],
                        rows,
                        xp=xp,
                    )
                    if order + 1 < order_count:
                        power = power * observable
            state.block_counts[block] += int(overlap_stop - overlap_start)
        state.counts += int(chunk.n_new)
        state.n_samples_seen += int(chunk.n_new)

    def finalize(
        self, state: QuadraticMomentTimeState, end: TimeChunkEnd
    ) -> Mapping[str, Any]:
        """Emit the complete typed product of this point's trajectories."""
        from .quadratic_moments import _build_quadratic_moments_products

        counts = np.asarray(state.counts)
        if counts.size == 0:
            raise RuntimeError("quadratic-moment state holds no trajectory")
        if int(counts.min()) != int(counts.max()):
            raise RuntimeError(
                "quadratic-moment trajectories received different sample counts "
                f"{counts.tolist()}; the ensemble is not aligned"
            )
        n_samples = int(counts[0])
        if n_samples != int(end.valid_samples):
            raise RuntimeError(
                f"quadratic_moments consumed {n_samples} samples but the stream "
                f"stopped after {int(end.valid_samples)} valid samples"
            )
        if int(state.boundaries[-1]) != n_samples:
            raise RuntimeError(
                "the statistical segmentation needs the final record length: "
                f"prepared for {int(state.boundaries[-1])} samples, the stream "
                f"ended at {n_samples}. A record whose length is not known in "
                "advance cannot be segmented by the planned boundaries."
            )
        widths = np.diff(state.boundaries)
        if not np.array_equal(np.asarray(state.block_counts), widths):
            raise RuntimeError(
                "the per-segment sample counts "
                f"{np.asarray(state.block_counts).tolist()} do not match the "
                f"planned segment widths {widths.tolist()}; a chunk crossed a "
                "segment boundary without being split"
            )
        # One host transfer per accumulator, once, here (§8.2.2).
        sums = np.asarray(
            convert_to_numpy(state.sums + state.sums_error), dtype=np.float64
        )
        block_sums = np.asarray(
            convert_to_numpy(state.block_sums + state.block_sums_error),
            dtype=np.float64,
        )
        compiled = state.compiled
        payload = self.analyser._summarize(
            per_trajectory_raw_moments=sums / float(n_samples),
            block_raw_moments=np.stack(
                [
                    np.mean(block_sums[block], axis=0) / float(int(widths[block]))
                    for block in range(int(widths.shape[0]))
                ],
                axis=0,
            ),
            names=list(state.names),
            matrices=compiled.matrices_used,
            centers=compiled.centers,
            reference_matrices=compiled.reference_matrices,
            modes=list(state.modes),
            n_samples=n_samples,
            t0=state.t0,
            dt=state.dt,
            boundaries=state.boundaries,
        )
        emitted = _build_quadratic_moments_products(
            payload, scan_size=None, label=state.label
        )
        if not emitted:
            raise ValueError("quadratic_moments produced no typed product")
        return emitted

    def checkpoint(self, state: QuadraticMomentTimeState) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable host arrays."""
        return portable_snapshot_payload(
            {
                "label": state.label,
                "modes": list(state.modes),
                "names": list(state.names),
                "t0": state.t0,
                "dt": state.dt,
                "counts": np.array(state.counts),
                "sums": convert_to_numpy(state.sums),
                "sums_error": convert_to_numpy(state.sums_error),
                "block_sums": convert_to_numpy(state.block_sums),
                "block_sums_error": convert_to_numpy(state.block_sums_error),
                "block_counts": np.array(state.block_counts),
                "boundaries": np.array(state.boundaries),
                "n_samples_seen": int(state.n_samples_seen),
                "matrices": convert_to_numpy(state.matrices),
                "centers": convert_to_numpy(state.centers),
            }
        )

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> QuadraticMomentTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan
        payload = snapshot
        config = cast(Any, self.analyser.config)
        modes = tuple(int(mode) for mode in payload["modes"])
        names = tuple(str(name) for name in payload["names"])
        counts = np.asarray(payload["counts"], dtype=np.int64)
        boundaries = np.asarray(payload["boundaries"], dtype=np.int64).copy()
        compiled = compile_quadratic_observables(
            config.observables, len(modes), float(config.hermitian_tolerance)
        )
        matrices = backend.asarray(np.asarray(payload["matrices"]))
        centers = backend.asarray(np.asarray(payload["centers"]))
        state = QuadraticMomentTimeState(
            label=str(payload["label"]),
            modes=modes,
            names=names,
            t0=float(payload["t0"]),
            dt=float(payload["dt"]),
            compiled=compiled,
            matrices=matrices,
            centers=centers,
            n_traj=int(counts.shape[0]),
            order=int(np.asarray(payload["sums"]).shape[2]),
            blocks=max(1, int(boundaries.shape[0]) - 1),
            boundaries=boundaries,
            backend=backend,
        )
        for name in (
            "counts",
            "sums",
            "sums_error",
            "block_sums",
            "block_sums_error",
            "block_counts",
        ):
            setattr(state, name, np.array(payload[name]))
        state.n_samples_seen = int(payload.get("n_samples_seen", 0))
        return state

    def close(self, state: QuadraticMomentTimeState) -> None:
        """Release the accumulators of one finalized state."""
        del state


def _resolved_channel_count(analyser: Any) -> int | None:
    """Channel count of the configured selection, or None when unresolved."""
    from .quadratic_moments import _resolved_channel_count as configured

    return configured(cast(Any, analyser.config))
