"""Time-streaming transform of complex amplitudes into sampled observables.

The materialized reference of
:mod:`~qphase_sde.analyser.observable_transform` evaluates its Hermitian
quadratic forms on a complete record. This module evaluates the *same*
expressions while the record is produced: every chunk of complex field samples
is mapped to the real sampled-observable chunk
``y_o(t) = Re(alpha(t)^dagger Q_o alpha(t)) - c_o`` through the shared numerics
of :mod:`~qphase_sde.numerics.observable` — the same compile, stage and
evaluate functions ``quadratic_moments`` uses, so the two analysers can never
drift apart.

The transform is block-local: ``consume`` returns one view per chunk for its
successors and keeps no sample of the record. Its cross-chunk state is two
counters and the staged observable definition, so a streamed transform costs no
record-sized memory; the samples it emits keep the source sample range, so a
successor's anchor grid is numbered by physical sample index.

Publication is the planner's decision, not this module's: a published chunk
product needs an incremental writer, which V1 has none of, so the planner
reports ``missing_incremental_writer`` and the ``auto`` policy falls back to the
materialized reference path (``required`` fails). This consumer emits its views
for graph successors only; it never writes a product itself.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from ..contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerSchema,
)
from ..numerics.observable import (
    compile_quadratic_observables,
    evaluate_quadratic_observables,
    stage_quadratic_observables_for_dtype,
)

__all__ = ["ObservableTransformTimeConsumer", "ObservableTransformTimeState"]


class ObservableTransformTimeState:
    """Cross-chunk bookkeeping of one trajectory batch of one scan point.

    ``compiled`` is the validated observable definition, ``matrices``/``centers``
    its staging on the backend the samples live on, and ``emitted``/
    ``samples_seen`` the two counters that define the cross-chunk state. No
    sample of the record is kept: the transform is chunk-local.
    """

    __slots__ = (
        "label",
        "compiled",
        "input_modes",
        "input_dtype",
        "n_traj",
        "output_modes",
        "channel_names",
        "units",
        "dt",
        "matrices",
        "centers",
        "emitted",
        "samples_seen",
    )

    def __init__(
        self,
        *,
        label: str,
        compiled: Any,
        input_modes: tuple[int, ...],
        input_dtype: str,
        n_traj: int,
        output_modes: tuple[int, ...],
        channel_names: tuple[str, ...],
        units: tuple[str, ...],
        dt: float,
        matrices: Any,
        centers: Any,
    ) -> None:
        self.label = label
        self.compiled = compiled
        self.input_modes = tuple(int(mode) for mode in input_modes)
        self.input_dtype = str(input_dtype)
        self.n_traj = int(n_traj)
        self.output_modes = output_modes
        self.channel_names = channel_names
        self.units = units
        self.dt = float(dt)
        self.matrices = matrices
        self.centers = centers
        self.emitted = 0
        self.samples_seen = 0


class ObservableTransformTimeConsumer:
    """Map each ordered chunk of complex amplitudes to real observables."""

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
    ) -> ObservableTransformTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan
        if int(schema.n_traj) < 1:
            raise ValueError(
                "observable_transform needs at least one trajectory per stream"
            )
        config = cast(Any, self.analyser.config)
        modes = tuple(int(mode) for mode in schema.modes)
        if not modes:
            raise ValueError("observable_transform reads no channel of its stream")
        compiled = compile_quadratic_observables(
            config.observables, len(modes), float(config.hermitian_tolerance)
        )
        matrices, centers = stage_quadratic_observables_for_dtype(
            compiled, schema.dtype, backend
        )
        declaration = self.analyser.resolve_time_streaming(schema)
        return ObservableTransformTimeState(
            label=str(schema.label),
            compiled=compiled,
            input_modes=modes,
            input_dtype=str(schema.dtype),
            n_traj=int(schema.n_traj),
            output_modes=tuple(int(mode) for mode in declaration.output_modes),
            channel_names=tuple(declaration.channel_names),
            units=tuple(declaration.units),
            dt=float(schema.dt),
            matrices=matrices,
            centers=centers,
        )

    def consume(
        self,
        chunk: TimeChunk,
        state: ObservableTransformTimeState,
        context: TimeConsumerContext,
    ) -> TimeChunk | None:
        """Emit the observable samples of this chunk, or ``None`` when empty."""
        if chunk.n_new <= 0:
            return None
        samples = chunk.samples
        if int(samples.shape[0]) != int(state.n_traj):
            raise ValueError(
                f"observable_transform {state.label!r} received "
                f"{int(samples.shape[0])} trajectories but its state was "
                f"prepared for {int(state.n_traj)}"
            )
        if int(samples.shape[2]) != len(state.input_modes):
            raise ValueError(
                f"observable_transform {state.label!r} received "
                f"{int(samples.shape[2])} channel(s) but its state reads the "
                f"{len(state.input_modes)} mode(s) {list(state.input_modes)}"
            )
        if not np.issubdtype(samples.dtype, np.complexfloating):
            raise ValueError(
                "observable_transform consumes complex field amplitudes, got "
                f"dtype {samples.dtype}"
            )
        value = evaluate_quadratic_observables(
            samples,
            state.matrices,
            state.centers,
            backend=context.backend,
        )
        state.emitted += int(chunk.n_new)
        state.samples_seen += int(chunk.n_new)
        # The output keeps the source sample range: the chunk that starts at
        # sample ``s`` of the record produces the observable of sample ``s``, so
        # a successor's anchor grid is never shifted by chunk boundaries.
        return TimeChunk(
            samples=value,
            modes=state.output_modes,
            sample_start=int(chunk.sample_start),
            sample_stop=int(chunk.sample_stop),
            t0=float(chunk.t0),
            dt=float(chunk.dt),
            valid_length=int(chunk.valid_length),
            end=chunk.end,
            sequence=chunk.sequence,
            point_index=chunk.point_index,
            trajectory_start=chunk.trajectory_start,
            step_range=chunk.step_range,
            channel_names=state.channel_names,
            units=state.units,
        )

    def finalize(self, state: ObservableTransformTimeState, end: TimeChunkEnd) -> None:
        """Emit nothing: the transform has no delayed tail to drain."""
        del state, end
        return None

    def checkpoint(self, state: ObservableTransformTimeState) -> dict[str, Any]:
        """Serialize the counters and the input stream layout."""
        return {
            "label": state.label,
            "input_modes": list(state.input_modes),
            "input_dtype": state.input_dtype,
            "n_traj": int(state.n_traj),
            "dt": state.dt,
            "emitted": int(state.emitted),
            "samples_seen": int(state.samples_seen),
        }

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> ObservableTransformTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan
        payload = snapshot
        config = cast(Any, self.analyser.config)
        input_modes = tuple(int(mode) for mode in payload["input_modes"])
        input_dtype = str(payload.get("input_dtype", "complex128"))
        compiled = compile_quadratic_observables(
            config.observables, len(input_modes), float(config.hermitian_tolerance)
        )
        declaration = self.analyser.resolve_time_streaming(_schema_stub(input_dtype))
        matrices, centers = stage_quadratic_observables_for_dtype(
            compiled, input_dtype, backend
        )
        state = ObservableTransformTimeState(
            label=str(payload["label"]),
            compiled=compiled,
            input_modes=input_modes,
            input_dtype=input_dtype,
            n_traj=int(payload.get("n_traj", 0)),
            output_modes=tuple(int(mode) for mode in declaration.output_modes),
            channel_names=tuple(declaration.channel_names),
            units=tuple(declaration.units),
            dt=float(payload["dt"]),
            matrices=matrices,
            centers=centers,
        )
        state.emitted = int(payload["emitted"])
        state.samples_seen = int(payload.get("samples_seen", 0))
        return state

    def close(self, state: ObservableTransformTimeState) -> None:
        """Release one finalized state."""
        del state


def _schema_stub(dtype: str) -> Any:
    """Minimal schema stand-in for resolving the declaration on restore."""
    return SimpleNamespace(modes=(), dtype=str(dtype), channels=0)


def _capabilities(
    analyser: Any, *, input_dtype: str | None
) -> TimeConsumerCapabilities:
    """Build the capability record of one quadratic observable transform."""
    from .observable_transform import _time_streaming_declaration

    config = cast(Any, analyser.config)
    declaration = _time_streaming_declaration(config, input_dtype=input_dtype)
    return TimeConsumerCapabilities(
        kind="transform",
        bounded_state=True,
        max_lookahead_samples=0,
        max_history_samples=0,
        allows_empty_chunks=True,
        supports_early_termination=True,
        supports_restore=False,
        retains_history=False,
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
