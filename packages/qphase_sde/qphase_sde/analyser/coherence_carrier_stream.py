"""Time-streaming reduction of the short-delay coherence correlations.

The materialized reference of
:mod:`~qphase_sde.analyser.coherence_carrier` reads a complete record and
accumulates, per trajectory, per readout and per lag ``0 .. L`` the complex
correlation ``c_m(tau) = <conj(alpha(t)) M_m alpha(t + tau)>``. This module
performs the same accumulation while the record is produced: every chunk
completes the pairs whose right endpoint it delivers, the pair sums are folded
into per-trajectory sufficient statistics, and the trailing post-processing
(per-lag normalization, nested-window selection, phase fit, validity checks and
the leave-one-trajectory-out jackknife) runs once on the complete ensemble.

The state per trajectory is exactly what §7.1 asks for: for a known finite lag
set ``0 .. maximum_lag_points`` the complex correlation sum of every readout
with its Neumaier compensation term, and the number of pairs each lag actually
received. The lag set and the history depth are fixed by the *configuration*
(``maximum_lag_points <= 256``), never by the record length or by a trial run
of the estimator, so nothing in the state is proportional to the number of
samples; the planner bills the runtime-owned history window (``L + 1`` samples
per trajectory) through the declared ``max_lookahead_samples``.

Two conventions of §5.2 that this consumer must *not* inherit from the delayed
product observables:

* **each lag is normalized by its own valid pair count ``S - lag``** — not by a
  shared anchor count. Lag ``0`` averages ``S`` pairs, lag ``L`` averages
  ``S - L``; the estimator's ``correlation[0]`` normalization and every nested
  window ``lag_points`` therefore see the same numbers the complete record
  gives;
* **the signal direction is the original one**: the left sample is conjugated
  and the right sample is not (``conj(alpha(t)) M alpha(t + lag)``), so the
  phase of the correlation and the sign of the estimated carrier frequency are
  the ones the materialized path produces.

Because the per-lag counts are recorded as they really arrive, an early stop
only shortens every lag's average instead of mis-normalizing it: the consumer
declares ``supports_early_termination`` and ``requires_known_length=False``.
A record that ends at or before ``maximum_lag_points`` is refused with the same
error the materialized path raises.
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

__all__ = ["CoherenceCarrierTimeConsumer", "CoherenceCarrierTimeState"]


class CoherenceCarrierTimeState:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    ``sums``/``sums_error`` hold the complex correlation sums of shape
    ``(n_traj, n_measurements, maximum_lag_points + 1)``; ``pair_counts`` is the
    real number of pairs every lag has received so far (one count per lag, not
    per trajectory: an aligned ensemble delivers the same samples to every
    trajectory). ``matrices`` is the staged readout definition and
    ``recorded`` the recorded mode labels the measurement matrices index.
    """

    __slots__ = (
        "label",
        "names",
        "kinds",
        "recorded",
        "matrices",
        "matrices_host",
        "t0",
        "dt",
        "max_lag",
        "complex_dtype",
        "counts",
        "sums",
        "sums_error",
        "pair_counts",
        "samples_seen",
    )

    def __init__(
        self,
        *,
        label: str,
        names: tuple[str, ...],
        kinds: tuple[str, ...],
        recorded: tuple[int, ...],
        matrices: Any,
        matrices_host: np.ndarray,
        t0: float,
        dt: float,
        max_lag: int,
        complex_dtype: Any,
        n_traj: int,
        backend: Any,
    ) -> None:
        self.label = label
        self.names = names
        self.kinds = kinds
        self.recorded = recorded
        self.matrices = matrices
        self.matrices_host = matrices_host
        self.t0 = float(t0)
        self.dt = float(dt)
        self.max_lag = int(max_lag)
        self.complex_dtype = np.dtype(complex_dtype)
        self.counts = np.zeros((n_traj,), dtype=np.int64)
        self.sums = backend.zeros(
            (n_traj, len(names), self.max_lag + 1), dtype=self.complex_dtype
        )
        self.sums_error = backend.zeros(
            (n_traj, len(names), self.max_lag + 1), dtype=self.complex_dtype
        )
        self.pair_counts = np.zeros((self.max_lag + 1,), dtype=np.int64)
        self.samples_seen = 0

    @property
    def n_traj(self) -> int:
        """Number of trajectories in this stream."""
        return int(self.counts.shape[0])

    @property
    def n_measurements(self) -> int:
        """Number of configured readouts."""
        return len(self.names)


class CoherenceCarrierTimeConsumer:
    """Accumulate the lag-resolved correlations while the record is produced."""

    def __init__(self, analyser: Any) -> None:
        self.analyser = analyser

    # -- contract ---------------------------------------------------------

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation half of the time-streaming contract."""
        return self._capabilities(None, resolved=False)

    def resolve_capabilities(self, schema: Any) -> TimeConsumerCapabilities:
        """Resolve the capabilities against the actual input stream schema."""
        incoming = tuple(int(mode) for mode in getattr(schema, "modes", ()))
        channels = len(incoming) if incoming else None
        return self._capabilities(channels, resolved=channels is not None)

    def _capabilities(
        self, channels: int | None, *, resolved: bool
    ) -> TimeConsumerCapabilities:
        """Build the capability record for a resolved (or unresolved) count."""
        from .coherence_carrier import _time_streaming_declaration

        config = cast(Any, self.analyser.config)
        declaration = _time_streaming_declaration(config, resolved_channels=channels)
        lags = int(config.maximum_lag_points)
        return TimeConsumerCapabilities(
            kind="time_reduction",
            bounded_state=True,
            channels_resolved_at_runtime=not resolved,
            max_lookahead_samples=lags,
            max_history_samples=lags,
            allows_empty_chunks=True,
            supports_early_termination=True,
            supports_restore=True,
            retains_history=lags > 0,
            requires_sampling_stride=None,
            state_bytes_per_trajectory=declaration.state_bytes_per_trajectory,
            state_bytes_per_point=declaration.state_bytes_per_point,
            host_state_bytes_per_trajectory=declaration.host_state_bytes_per_trajectory,
            host_state_bytes_per_point=declaration.host_state_bytes_per_point,
            real_channels=channels,
        )

    def prepare(
        self, schema: TimeConsumerSchema, plan: Any, backend: Any
    ) -> CoherenceCarrierTimeState:
        """Create the independent state of one point's trajectory batch."""
        del plan
        from .coherence_carrier import _measurement_matrices_for_recorded

        config = cast(Any, self.analyser.config)
        if int(schema.n_traj) < 1:
            raise ValueError(
                "coherence_carrier needs at least one trajectory per stream"
            )
        recorded = tuple(int(mode) for mode in schema.modes)
        if not recorded:
            raise ValueError("coherence_carrier reads no channel of its stream")
        names, kinds, recorded_modes, matrices = _measurement_matrices_for_recorded(
            list(recorded), config
        )
        dtype = np.dtype(schema.dtype)
        if dtype.kind != "c":
            raise ValueError(
                "coherence_carrier consumes complex field amplitudes, got dtype "
                f"{dtype.name}"
            )
        staged = backend.asarray(matrices, dtype=dtype)
        return CoherenceCarrierTimeState(
            label=str(schema.label),
            names=tuple(names),
            kinds=tuple(kinds),
            recorded=tuple(int(mode) for mode in recorded_modes),
            matrices=staged,
            matrices_host=np.asarray(matrices),
            t0=float(schema.t0),
            dt=float(schema.dt),
            max_lag=int(config.maximum_lag_points),
            complex_dtype=np.complex128,
            n_traj=int(schema.n_traj),
            backend=backend,
        )

    def consume(
        self,
        chunk: TimeChunk,
        state: CoherenceCarrierTimeState,
        context: TimeConsumerContext,
    ) -> None:
        """Fold one ordered chunk into the sufficient statistics."""
        if chunk.n_new == 0:
            return
        samples = chunk.samples
        if int(samples.shape[0]) != state.n_traj:
            raise ValueError(
                f"coherence_carrier chunk holds {int(samples.shape[0])} "
                f"trajectories but the state was prepared for {state.n_traj}"
            )
        if int(samples.shape[2]) != len(state.recorded):
            raise ValueError(
                f"coherence_carrier chunk holds {int(samples.shape[2])} "
                f"channel(s) but its readout matrices index the "
                f"{len(state.recorded)} recorded mode(s) {list(state.recorded)}"
            )
        if not np.issubdtype(samples.dtype, np.complexfloating):
            raise ValueError(
                "coherence_carrier consumes complex field amplitudes, got dtype "
                f"{samples.dtype}"
            )
        start = int(chunk.sample_start)
        stop = int(chunk.sample_stop)
        xp = get_xp(samples)
        history = chunk.history
        if history is not None and int(history.n_samples) > 0:
            if int(history.sample_stop) != start:
                raise ValueError(
                    f"coherence_carrier {state.label!r} needs the contiguous "
                    f"history before sample {start} but the runtime window "
                    f"covers [{int(history.sample_start)}, "
                    f"{int(history.sample_stop)})"
                )
            combined = xp.concatenate([history.samples, samples], axis=1)
            base = int(history.sample_start)
        else:
            combined = samples
            base = start
        window = int(cast(Any, self.analyser.config).time_chunk_samples)
        backend = context.backend
        for lag in range(state.max_lag + 1):
            # Pairs whose *right* endpoint this chunk delivers: the left
            # endpoint is ``n`` and the right one ``n + lag``, so the pairs
            # completed here start at ``max(0, start - lag)``. Lag 0 therefore
            # accumulates every sample, lag L only the pairs a full delay fits.
            first_pair = max(0, start - lag)
            last_pair = stop - lag
            count = last_pair - first_pair
            if count <= 0:
                continue
            if first_pair < base:
                raise ValueError(
                    f"coherence_carrier {state.label!r} needs the sample at "
                    f"{first_pair} to complete lag {lag} of its chunk "
                    f"[{start}, {stop}) but the runtime window starts at {base}; "
                    "the consumer must declare that it retains history"
                )
            for offset in range(0, count, window):
                left_start = first_pair + offset
                left_stop = min(last_pair, left_start + window)
                left = combined[:, left_start - base : left_stop - base, :]
                right = combined[:, left_start + lag - base : left_stop + lag - base, :]
                contribution = backend.einsum(
                    "rti,mij,rtj->rm",
                    left.conj(),
                    state.matrices,
                    right,
                )
                neumaier_add(
                    state.sums[:, :, lag],
                    state.sums_error[:, :, lag],
                    contribution,
                    xp=get_xp(contribution),
                )
            state.pair_counts[lag] += int(count)
        state.counts += int(chunk.n_new)
        state.samples_seen += int(chunk.n_new)

    def finalize(
        self, state: CoherenceCarrierTimeState, end: TimeChunkEnd
    ) -> Mapping[str, Any]:
        """Emit the complete typed product of this point's trajectories."""
        from .coherence_carrier import _build_coherence_carrier_products

        if state.n_traj < 1:
            raise RuntimeError("coherence-carrier state holds no trajectory")
        n_samples = int(state.samples_seen)
        if n_samples != int(end.valid_samples):
            raise RuntimeError(
                f"coherence_carrier consumed {n_samples} samples but the stream "
                f"stopped after {int(end.valid_samples)} valid samples"
            )
        if n_samples <= int(state.max_lag):
            raise ValueError(
                "coherence_carrier requires trajectories longer than "
                f"maximum_lag_points: the stream delivered {n_samples} sample(s) "
                f"against a maximum lag of {int(state.max_lag)}"
            )
        expected = np.maximum(0, n_samples - np.arange(state.max_lag + 1))
        counts = np.asarray(state.pair_counts)
        if not np.array_equal(counts, expected):
            raise RuntimeError(
                "coherence_carrier accumulated "
                f"{counts.tolist()} pairs per lag but a stream of {n_samples} "
                f"samples carries {expected.tolist()}; a pair was counted twice "
                "or missed at a chunk boundary"
            )
        totals = np.asarray(
            convert_to_numpy(state.sums + state.sums_error), dtype=np.complex128
        )
        # Each lag is normalized by its own pair count ``S - lag``: the anchored
        # grid of the delayed-product observables is deliberately not imposed
        # on the correlation function (§5.2).
        per_trajectory = totals / expected.astype(np.float64)[None, None, :]
        payload = self.analyser._summarize(
            per_trajectory=per_trajectory,
            names=list(state.names),
            kinds=list(state.kinds),
            recorded_modes=list(state.recorded),
            matrices=state.matrices_host,
            dt=state.dt,
            n_samples=n_samples,
            t0=state.t0,
        )
        emitted = _build_coherence_carrier_products(
            payload, scan_size=None, label=state.label
        )
        if not emitted:
            raise ValueError("coherence_carrier produced no typed product")
        return emitted

    def checkpoint(self, state: CoherenceCarrierTimeState) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable host arrays."""
        return portable_snapshot_payload(
            {
                "label": state.label,
                "names": list(state.names),
                "kinds": list(state.kinds),
                "recorded": list(state.recorded),
                "matrices": np.array(state.matrices_host),
                "t0": state.t0,
                "dt": state.dt,
                "max_lag": int(state.max_lag),
                "counts": np.array(state.counts),
                "sums": convert_to_numpy(state.sums),
                "sums_error": convert_to_numpy(state.sums_error),
                "pair_counts": np.array(state.pair_counts),
                "samples_seen": int(state.samples_seen),
            }
        )

    def restore(
        self, snapshot: Any, plan: Any, backend: Any
    ) -> CoherenceCarrierTimeState:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        del plan
        payload = snapshot
        counts = np.asarray(payload["counts"], dtype=np.int64)
        sums = np.asarray(payload["sums"])
        state = CoherenceCarrierTimeState(
            label=str(payload["label"]),
            names=tuple(str(name) for name in payload["names"]),
            kinds=tuple(str(kind) for kind in payload["kinds"]),
            recorded=tuple(int(mode) for mode in payload["recorded"]),
            matrices=backend.asarray(
                np.asarray(payload["matrices"]), dtype=np.dtype(sums.dtype)
            ),
            matrices_host=np.asarray(payload["matrices"]),
            t0=float(payload["t0"]),
            dt=float(payload["dt"]),
            max_lag=int(payload["max_lag"]),
            complex_dtype=sums.dtype,
            n_traj=int(counts.shape[0]),
            backend=backend,
        )
        for name in ("counts", "sums", "sums_error", "pair_counts"):
            setattr(state, name, np.array(payload[name]))
        state.samples_seen = int(payload.get("samples_seen", 0))
        return state

    def close(self, state: CoherenceCarrierTimeState) -> None:
        """Release the accumulators of one finalized state."""
        del state
