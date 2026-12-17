"""Time-streaming consumer of the delayed field-product observables.

The materialized reference of :mod:`~qphase_sde.analyser.multitime_observable`
evaluates its anchors on a complete record. This module emits the *same*
anchors while the record is produced: every chunk completes the anchors whose
last needed sample just arrived, and each anchor is emitted exactly once.

Ownership (§5.2): the transform keeps no sample of its own. The runtime owns a
bounded history window of ``L + 1`` samples (M3d) and hands it to ``consume``
together with the borrowed chunk; the transform builds the contiguous window
it needs for *this* call, evaluates the anchors that became complete and drops
it again. The cross-chunk state is two integers (the next anchor index and the
consumed sample count), so a streamed transform costs no record-sized memory.

Anchor arithmetic: with ``L = compiled.max_lag`` and the samples
``[start, stop)`` first reached by this call, the anchors whose last sample is
in the chunk are ``n .. stop - L - 1`` where ``n`` is the next anchor not yet
emitted. Every anchor index is the *physical* sample index of its first factor
— the completion time of an anchor is never mistaken for its position.
"""

from __future__ import annotations

from typing import Any, cast

from ..contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
)
from ..numerics.multitime import (
    CompiledMultitime,
    anchor_window,
    evaluate_multitime,
)

__all__ = ["MultitimeTimeConsumer", "MultitimeTimeState"]


class MultitimeTimeState:
    """Cross-chunk bookkeeping of one trajectory batch of one scan point.

    ``next_anchor`` is the index of the next anchor to emit (the physical
    sample index of its first factor) and ``emitted`` counts the anchors this
    stream produced. Neither grows with the number of chunks.
    """

    __slots__ = (
        "label",
        "compiled",
        "input_modes",
        "n_traj",
        "output_modes",
        "channel_names",
        "units",
        "dt",
        "next_anchor",
        "emitted",
        "samples_seen",
    )

    def __init__(
        self,
        *,
        label: str,
        compiled: CompiledMultitime,
        input_modes: tuple[int, ...],
        n_traj: int,
        output_modes: tuple[int, ...],
        channel_names: tuple[str, ...],
        units: tuple[str, ...],
        dt: float,
    ) -> None:
        self.label = label
        self.compiled = compiled
        self.input_modes = tuple(int(mode) for mode in input_modes)
        self.n_traj = int(n_traj)
        self.output_modes = output_modes
        self.channel_names = channel_names
        self.units = units
        self.dt = float(dt)
        self.next_anchor = 0
        self.emitted = 0
        self.samples_seen = 0

    @property
    def max_lag(self) -> int:
        """Shared anchor lag of every channel."""
        return int(self.compiled.max_lag)


class MultitimeTimeConsumer:
    """Emit one channel block of real anchors per completed window."""

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser

    # -- contract ---------------------------------------------------------

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation half of the time-streaming contract."""
        return _capabilities(self.analyser, input_dtype=None)

    def resolve_capabilities(self, schema: Any) -> TimeConsumerCapabilities:
        """Resolve the capabilities against the actual input stream schema."""
        return _capabilities(self.analyser, input_dtype=schema.dtype)

    def prepare(
        self, schema: TimeConsumerSchema, plan: Any, backend: Any
    ) -> MultitimeTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan, backend
        if schema.n_traj < 1:
            raise ValueError(
                "multitime_observable needs at least one trajectory per stream"
            )
        compiled = self.analyser.compile_for(schema.modes)
        declaration = self.analyser.resolve_time_streaming(schema)
        return MultitimeTimeState(
            label=str(schema.label),
            compiled=compiled,
            input_modes=tuple(int(mode) for mode in schema.modes),
            n_traj=int(schema.n_traj),
            output_modes=tuple(int(mode) for mode in declaration.output_modes),
            channel_names=tuple(declaration.channel_names),
            units=tuple(declaration.units),
            dt=float(schema.dt),
        )

    def consume(
        self,
        chunk: TimeChunk,
        state: MultitimeTimeState,
        context: TimeConsumerContext,
    ) -> TimeChunk | None:
        """Emit the anchors completed by this chunk, or ``None``."""
        del context
        if chunk.n_new <= 0:
            return None
        samples = chunk.samples
        if int(samples.shape[0]) != int(state.n_traj):
            raise ValueError(
                f"multitime_observable {state.label!r} received "
                f"{int(samples.shape[0])} trajectories but its state was "
                f"prepared for {int(state.n_traj)}"
            )
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        if int(state.next_anchor) > stop:
            raise ValueError(
                f"multitime_observable {state.label!r} was at anchor "
                f"{int(state.next_anchor)} but the next chunk stops at sample "
                f"{stop}: the anchor grid and the delivered stream disagree"
            )
        window = anchor_window(
            samples,
            sample_start=start,
            next_anchor=int(state.next_anchor),
            max_lag=state.max_lag,
            history=chunk.history,
            who=f"multitime_observable {state.label!r}",
        )
        state.samples_seen += chunk.n_new
        if window.n_anchors <= 0:
            return None
        values = evaluate_multitime(state.compiled, window.samples)
        anchor_start = window.anchor_start
        anchor_stop = window.anchor_stop
        state.next_anchor = anchor_stop
        state.emitted += window.n_anchors
        # The anchor grid is numbered by the physical sample index of the first
        # factor: the time of anchor 0 is the time of sample 0, whatever chunk
        # boundary completed it.
        t0 = float(chunk.t0) - (start - anchor_start) * float(chunk.dt)
        return TimeChunk(
            samples=values,
            modes=state.output_modes,
            sample_start=anchor_start,
            sample_stop=anchor_stop,
            t0=t0,
            dt=float(chunk.dt),
            valid_length=int(values.shape[1]),
            end=chunk.end,
            sequence=chunk.sequence,
            point_index=chunk.point_index,
            trajectory_start=chunk.trajectory_start,
            step_range=chunk.step_range,
            channel_names=state.channel_names,
            units=state.units,
        )

    def finalize(self, state: MultitimeTimeState, end: TimeChunkEnd) -> None:
        """Emit nothing: the trailing ``L`` samples form no anchor."""
        del state, end
        return None

    def checkpoint(self, state: MultitimeTimeState) -> dict[str, Any]:
        """Serialize the two counters that define the cross-chunk state."""
        return {
            "label": state.label,
            "input_modes": list(state.input_modes),
            "modes": list(state.compiled.modes),
            "n_traj": int(state.n_traj),
            "dt": state.dt,
            "next_anchor": int(state.next_anchor),
            "emitted": int(state.emitted),
            "samples_seen": int(state.samples_seen),
        }

    def restore(self, snapshot: Any, plan: Any, backend: Any) -> MultitimeTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan, backend
        payload = snapshot
        input_modes = tuple(int(mode) for mode in payload["input_modes"])
        compiled = self.analyser.compile_for(input_modes)
        declaration = self.analyser.execution_capabilities().time_streaming
        state = MultitimeTimeState(
            label=str(payload["label"]),
            compiled=compiled,
            input_modes=input_modes,
            n_traj=int(payload.get("n_traj", 0)),
            output_modes=tuple(int(mode) for mode in declaration.output_modes),
            channel_names=tuple(declaration.channel_names),
            units=tuple(declaration.units),
            dt=float(payload["dt"]),
        )
        state.next_anchor = int(payload["next_anchor"])
        state.emitted = int(payload["emitted"])
        state.samples_seen = int(payload.get("samples_seen", 0))
        return state

    def close(self, state: MultitimeTimeState) -> None:
        """Release one finalized state."""
        del state

    # -- internals --------------------------------------------------------


def _capabilities(
    analyser: Any, *, input_dtype: str | None
) -> TimeConsumerCapabilities:
    """Build the capability record of one delayed-product transform."""
    from .multitime_observable import _declaration

    config = cast(Any, analyser.config)
    declaration = _declaration(config, input_dtype=input_dtype)
    return TimeConsumerCapabilities(
        kind="transform",
        bounded_state=True,
        max_lookahead_samples=declaration.max_lookahead_samples,
        max_history_samples=declaration.max_lookahead_samples,
        allows_empty_chunks=True,
        supports_early_termination=True,
        supports_restore=False,
        retains_history=int(declaration.max_lookahead_samples) > 0,
        requires_sampling_stride=None,
        state_bytes_per_trajectory=declaration.state_bytes_per_trajectory,
        state_bytes_per_point=declaration.state_bytes_per_point,
        real_channels=declaration.real_channels,
        anchor_lag_samples=declaration.anchor_lag_samples,
        output_dtype=declaration.output_dtype,
        output_modes=declaration.output_modes,
        channel_names=declaration.channel_names,
        units=declaration.units,
    )
