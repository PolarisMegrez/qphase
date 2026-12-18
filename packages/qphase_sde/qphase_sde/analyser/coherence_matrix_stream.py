"""Time-streaming reduction of the ensemble first-order coherence matrix.

The materialized reference of :mod:`~qphase_sde.analyser.coherence_matrix`
reads a complete record and reduces it in bounded time chunks. This module
performs the same reduction while the record is produced: every chunk of
samples is folded into per-trajectory sufficient statistics, and the trailing
post-processing (Hermitian projection, connected part, normalization, spectrum,
leave-one-trajectory-out purity jackknife) runs once on the complete ensemble.

The state per trajectory is exactly what §7.1 asks for: the amplitude sum
``sum_t alpha_i``, the complex matrix sum ``sum_t alpha_i conj(alpha_j)`` and
the same sums restricted to each statistical segment of ``time_blocks``. Nothing
of the record survives a chunk.

Conjugation direction: the matrix element of the definition is
``alpha_i * conj(alpha_j)`` — the ensemble mean of the outer product
``alpha alpha^dagger`` — so the *second* factor is the conjugated one. Swapping
the two factors replaces the matrix by its transpose, which reverses the phase
of every off-diagonal element; the tests carry a non-zero imaginary part so
that this cannot be mistaken for a real symmetric accumulator.

The segmentation divides the *planned* valid length into
``floor(k * S / K)`` samples (the existing ``_block_boundaries`` of the
analyser), so it needs the final length: an early stop is refused instead of
segmenting a truncated record, and ``finalize`` refuses a stream that ended
anywhere but at the planned length.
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

__all__ = ["CoherenceMatrixTimeConsumer", "CoherenceMatrixTimeState"]


class CoherenceMatrixTimeState:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    Every accumulator is a complex array on the backend the samples live on;
    each has a Neumaier compensation partner so a long record with a large
    coherent amplitude does not lose its fluctutations to the running sum.
    ``boundaries`` are the planned segment boundaries of the complete valid
    sequence and ``block_counts`` the real number of samples each segment has
    received.
    """

    __slots__ = (
        "label",
        "modes",
        "t0",
        "dt",
        "complex_dtype",
        "counts",
        "amplitude_sum",
        "amplitude_error",
        "matrix_sum",
        "matrix_error",
        "block_matrix_sum",
        "block_matrix_error",
        "block_counts",
        "boundaries",
        "n_samples_seen",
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
        backend: Any,
        complex_dtype: Any = np.complex128,
    ) -> None:
        n_modes = len(modes)
        self.label = label
        self.modes = modes
        self.t0 = float(t0)
        self.dt = float(dt)
        self.complex_dtype = np.dtype(complex_dtype)
        self.counts = np.zeros((n_traj,), dtype=np.int64)
        self.amplitude_sum = backend.zeros((n_traj, n_modes), dtype=self.complex_dtype)
        self.amplitude_error = backend.zeros(
            (n_traj, n_modes), dtype=self.complex_dtype
        )
        self.matrix_sum = backend.zeros(
            (n_traj, n_modes, n_modes), dtype=self.complex_dtype
        )
        self.matrix_error = backend.zeros(
            (n_traj, n_modes, n_modes), dtype=self.complex_dtype
        )
        self.block_matrix_sum = backend.zeros(
            (blocks, n_traj, n_modes, n_modes), dtype=self.complex_dtype
        )
        self.block_matrix_error = backend.zeros(
            (blocks, n_traj, n_modes, n_modes), dtype=self.complex_dtype
        )
        self.block_counts = np.zeros((blocks,), dtype=np.int64)
        self.boundaries = boundaries
        self.n_samples_seen = 0

    @property
    def n_blocks(self) -> int:
        """Number of statistical segments."""
        return int(self.block_matrix_sum.shape[0])

    @property
    def n_traj(self) -> int:
        """Number of trajectories in this stream."""
        return int(self.counts.shape[0])


class CoherenceMatrixTimeConsumer:
    """Accumulate the coherence matrix while the record is produced."""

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
        from .coherence_matrix import _time_streaming_declaration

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
    ) -> CoherenceMatrixTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan
        config = cast(Any, self.analyser.config)
        from .coherence_matrix import _block_boundaries

        planned = int(schema.planned_samples)
        if planned < 1:
            raise ValueError(
                "coherence_matrix needs a known, positive number of samples to "
                f"segment the record, got {planned}"
            )
        if int(schema.n_traj) < 1:
            raise ValueError(
                "coherence_matrix needs at least one trajectory per stream"
            )
        modes = tuple(int(mode) for mode in schema.modes)
        if not modes:
            raise ValueError("coherence_matrix reads no channel of its stream")
        boundaries = _block_boundaries(
            planned, int(config.time_blocks), int(config.min_block_samples)
        )
        return CoherenceMatrixTimeState(
            label=str(schema.label),
            modes=modes,
            t0=float(schema.t0),
            dt=float(schema.dt),
            n_traj=int(schema.n_traj),
            blocks=max(1, len(boundaries) - 1),
            boundaries=boundaries,
            backend=backend,
        )

    def consume(
        self,
        chunk: TimeChunk,
        state: CoherenceMatrixTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        del context
        if chunk.n_new == 0:
            return
        values = chunk.samples
        if int(values.shape[0]) != state.n_traj:
            raise ValueError(
                f"coherence_matrix chunk holds {int(values.shape[0])} "
                f"trajectories but the state was prepared for {state.n_traj}"
            )
        if int(values.shape[2]) != len(state.modes):
            raise ValueError(
                f"coherence_matrix chunk holds {int(values.shape[2])} channel(s) "
                f"but its state reads the {len(state.modes)} mode(s) "
                f"{list(state.modes)}"
            )
        if not np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(
                "coherence_matrix consumes complex field amplitudes, got dtype "
                f"{values.dtype}"
            )
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        if stop > int(state.boundaries[-1]):
            raise RuntimeError(
                f"coherence_matrix {state.label!r} received samples up to "
                f"{stop} but the planned record ends at "
                f"{int(state.boundaries[-1])}; the planned segmentation cannot "
                "place them in a segment"
            )
        window = int(cast(Any, self.analyser.config).time_chunk_samples)
        xp = get_xp(values)
        boundaries = state.boundaries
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
                amplitudes = xp.einsum("rti->ri", selected)
                # ``alpha_i conj(alpha_j)``: the second factor is conjugated, so
                # the off-diagonal element carries the physical phase
                # ``phi_i - phi_j`` (its transpose would carry the opposite).
                matrices = xp.einsum("rti,rtj->rij", selected, selected.conj())
                neumaier_add(
                    state.amplitude_sum, state.amplitude_error, amplitudes, xp=xp
                )
                neumaier_add(state.matrix_sum, state.matrix_error, matrices, xp=xp)
                neumaier_add(
                    state.block_matrix_sum[block],
                    state.block_matrix_error[block],
                    matrices,
                    xp=xp,
                )
            state.block_counts[block] += int(overlap_stop - overlap_start)
        state.counts += int(chunk.n_new)
        state.n_samples_seen += int(chunk.n_new)

    def finalize(
        self, state: CoherenceMatrixTimeState, end: TimeChunkEnd
    ) -> Mapping[str, Any]:
        """Emit the complete typed product of this point's trajectories."""
        from .coherence_matrix import _build_coherence_matrix_products

        counts = np.asarray(state.counts)
        if counts.size == 0:
            raise RuntimeError("coherence-matrix state holds no trajectory")
        if int(counts.min()) != int(counts.max()):
            raise RuntimeError(
                "coherence-matrix trajectories received different sample counts "
                f"{counts.tolist()}; the ensemble is not aligned"
            )
        n_samples = int(counts[0])
        if n_samples != int(end.valid_samples):
            raise RuntimeError(
                f"coherence_matrix consumed {n_samples} samples but the stream "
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
        # One host transfer per accumulator: the compensated totals are the
        # only data that leaves the backend, and they leave once, here (§8.2).
        matrix_total = np.asarray(
            convert_to_numpy(state.matrix_sum + state.matrix_error), dtype=np.complex128
        )
        amplitude_total = np.asarray(
            convert_to_numpy(state.amplitude_sum + state.amplitude_error),
            dtype=np.complex128,
        )
        block_totals = np.asarray(
            convert_to_numpy(state.block_matrix_sum + state.block_matrix_error),
            dtype=np.complex128,
        )
        per_trajectory = matrix_total / float(n_samples)
        per_trajectory_mean = amplitude_total / float(n_samples)
        block_matrices = np.stack(
            [
                np.mean(block_totals[block], axis=0) / float(int(widths[block]))
                for block in range(int(widths.shape[0]))
            ],
            axis=0,
        )
        payload = self.analyser._summarize(
            per_trajectory=per_trajectory,
            per_trajectory_mean=per_trajectory_mean,
            block_matrices=block_matrices,
            modes=list(state.modes),
            n_samples=n_samples,
            t0=state.t0,
            dt=state.dt,
            boundaries=state.boundaries,
        )
        emitted = _build_coherence_matrix_products(
            payload, scan_size=None, label=state.label
        )
        if not emitted:
            raise ValueError("coherence_matrix produced no typed product")
        return emitted

    def checkpoint(self, state: CoherenceMatrixTimeState) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable host arrays."""
        return portable_snapshot_payload(
            {
                "label": state.label,
                "modes": list(state.modes),
                "t0": state.t0,
                "dt": state.dt,
                "counts": np.array(state.counts),
                "amplitude_sum": convert_to_numpy(state.amplitude_sum),
                "amplitude_error": convert_to_numpy(state.amplitude_error),
                "matrix_sum": convert_to_numpy(state.matrix_sum),
                "matrix_error": convert_to_numpy(state.matrix_error),
                "block_matrix_sum": convert_to_numpy(state.block_matrix_sum),
                "block_matrix_error": convert_to_numpy(state.block_matrix_error),
                "block_counts": np.array(state.block_counts),
                "boundaries": np.array(state.boundaries),
                "n_samples_seen": int(state.n_samples_seen),
            }
        )

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> CoherenceMatrixTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan, backend
        payload = snapshot
        modes = tuple(int(mode) for mode in payload["modes"])
        counts = np.asarray(payload["counts"], dtype=np.int64)
        boundaries = np.asarray(payload["boundaries"], dtype=np.int64).copy()
        state = CoherenceMatrixTimeState(
            label=str(payload["label"]),
            modes=modes,
            t0=float(payload["t0"]),
            dt=float(payload["dt"]),
            n_traj=int(counts.shape[0]),
            blocks=max(1, int(boundaries.shape[0]) - 1),
            boundaries=boundaries,
            backend=_host_backend(),
        )
        for name in (
            "counts",
            "amplitude_sum",
            "amplitude_error",
            "matrix_sum",
            "matrix_error",
            "block_matrix_sum",
            "block_matrix_error",
            "block_counts",
        ):
            setattr(state, name, np.array(payload[name]))
        state.n_samples_seen = int(payload.get("n_samples_seen", 0))
        return state

    def close(self, state: CoherenceMatrixTimeState) -> None:
        """Release the accumulators of one finalized state."""
        del state


def _host_backend() -> Any:
    """Return a minimal ``zeros`` provider for restored host-side states."""

    def zeros(shape: Any, dtype: Any = np.complex128) -> np.ndarray:
        return np.zeros(shape, dtype)

    return SimpleNamespace(zeros=zeros)


def _resolved_channel_count(analyser: Any) -> int | None:
    """Channel count of the configured selection, or None when unresolved."""
    from .coherence_matrix import _resolved_channel_count as configured

    return configured(cast(Any, analyser.config))
