"""qphase_sde: Time-consumer contract (2.0)
---------------------------------------------------------
The runtime-facing half of the time-streaming contract. A planner-facing
declaration (:class:`~qphase_sde.contracts.analyser.TimeStreamingDeclaration`)
states the bounded state a consumer needs; this module states *how* the runtime
hands a trajectory record to that consumer, chunk by chunk, and how the
declaration and the implementation are checked against each other.

Ownership rules of one chunk (task book §5.2, §8.2):

* the sample array is a **borrowed view** of the integrator's output; the
  consumer reads it inside ``consume`` and must take its own copy before it
  keeps anything beyond the call,
* the chunk carries the half-open range ``[start, stop)`` of samples **first
  reached** by this call — samples already delivered in an earlier chunk are
  never counted again,
* the chunk carries the absolute scan point and global trajectory mapping, so
  history of different points, batches or jobs can never be mixed.

Three consumer kinds share the interface:

``transform``
    block-local: ``consume`` returns zero or more consumable views
    (:class:`TimeChunk` values) for its successors and ``finalize`` returns the
    views of its drained tail; it emits no typed product of its own,
``time_reduction``
    accumulates per trajectory and emits one bounded Dataset at ``finalize``,
``record_only``
    reads the record without emitting a trajectory statistic.

A transform chain is wired by the runtime, not by the consumer: one transform is
called **once** per chunk no matter how many successors read its output, every
successor receives the same views in topological order, and a successor is only
finalized after the tail of every predecessor has been delivered to it.

Public API
----------
TimeChunk
    One ordered segment of a trajectory record handed to a consumer.
TimeChunkEnd
    Stream-end facts attached to every chunk and to ``finalize``.
TimeConsumerSchema
    Layout of the stream a consumer is prepared for.
TimeConsumerContext
    Backend, label, scan point and scheduler services of one invocation.
TimeConsumerCapabilities
    Implementation-side capability record of a consumer.
TimeConsumer
    The prepare/consume/finalize/checkpoint/restore protocol.
TimeConsumerSupport
    Both halves of the contract, after checking that they agree.
time_consumer_support
    Resolve and validate both halves of the contract for one analyser.
owned_copy
    Take an independent-lifetime copy of a borrowed chunk array.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "ObserverStreamingDeclaration",
    "ChunkHistory",
    "TimeChunk",
    "TimeChunkEnd",
    "TimeConsumer",
    "TimeConsumerCapabilities",
    "TimeConsumerContext",
    "TimeConsumerContractError",
    "TimeConsumerKind",
    "TimeConsumerSchema",
    "TimeConsumerSupport",
    "TimeStreamingInputSchema",
    "TimeTileChunk",
    "TileHistory",
    "observer_streaming_declarations",
    "owned_copy",
    "require_declared_padding",
    "require_unpadded_window",
    "time_consumer_support",
]

#: The three semantics a time consumer can declare.
TimeConsumerKind = Literal["transform", "time_reduction", "record_only"]
TIME_CONSUMER_KINDS: tuple[str, ...] = ("transform", "time_reduction", "record_only")

#: Methods every consumer implementation must provide.
_TIME_CONSUMER_METHODS: tuple[str, ...] = (
    "prepare",
    "consume",
    "finalize",
    "checkpoint",
    "restore",
)


class TimeConsumerContractError(RuntimeError):
    """Raised when the declaration and the implementation disagree.

    Planning turns this into a located :class:`~qphase_sde.planning.TimeBlocker`
    so that ``required`` fails before anything is allocated; the runtime raises
    it when a streamed plan reaches an entry point with an incomplete
    consumer. A declared capability without an implementation is *not* a
    capability, and neither is an implementation without its declaration.
    """


@dataclass(frozen=True)
class TimeChunkEnd:
    """Stream-end facts of one chunk.

    ``final`` marks the last chunk of the stream. ``valid_samples`` is the
    number of samples of the whole stream delivered so far (never counting
    padding): a stopped batch reports the samples that really exist.
    """

    final: bool = False
    stopped_early: bool = False
    stop_reason: str | None = None
    steps_completed: int = 0
    total_steps: int = 0
    valid_samples: int = 0


@dataclass(frozen=True)
class ChunkHistory:
    """The bounded history the runtime owns for one retaining consumer.

    ``samples`` is a runtime-owned view of the last at most ``capacity``
    samples delivered *before* the current chunk, with shape
    ``(n_traj, n_history, n_channel)``; the container array is reused by later
    chunks, so a consumer that keeps it beyond the call must copy it. The range
    ``[sample_start, sample_stop)`` is contiguous with the chunk it accompanies
    and ``t0``/``dt`` describe its sample spacing in the same signal index
    space. ``modes`` names the channels (the consumer's own selection).
    """

    samples: Any
    modes: tuple[int, ...]
    sample_start: int
    sample_stop: int
    t0: float
    dt: float

    @property
    def n_samples(self) -> int:
        """Number of retained history samples."""
        return int(self.sample_stop - self.sample_start)

    @property
    def n_traj(self) -> int:
        """Number of trajectories in the history."""
        return int(self.samples.shape[0])

    @property
    def n_channels(self) -> int:
        """Number of channels in the history."""
        return int(self.samples.shape[2])

    def __post_init__(self) -> None:
        """Reject a history whose geometry contradicts itself."""
        shape = getattr(self.samples, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(
                "ChunkHistory.samples must be a (n_traj, n_history, n_channel) "
                f"view, got shape {shape}"
            )
        if int(shape[1]) != self.n_samples:
            raise ValueError(
                f"ChunkHistory holds {shape[1]} samples but declares the range "
                f"[{self.sample_start}, {self.sample_stop})"
            )
        if int(shape[2]) != len(self.modes):
            raise ValueError(
                f"ChunkHistory holds {shape[2]} channels but declares "
                f"{len(self.modes)} modes"
            )


@dataclass(frozen=True)
class TimeChunk:
    """One ordered time segment of one realization set.

    ``samples`` is a borrowed view of shape ``(n_traj, n_new, n_channel)``
    holding the states first reached by this call. ``modes`` names the channel
    of each delivered column, in column order; ``channel_names`` and ``units``
    carry the channel metadata of the stream when its producer declares it.
    ``sample_start`` and ``sample_stop`` are the half-open range of *sampled
    signal indices* first reached by this chunk; ``t0`` is the physical time of
    sample ``sample_start`` and ``dt`` the real spacing of the delivered samples
    (never a nominal one).

    ``history`` is the bounded runtime-owned history window a consumer that
    declared retention receives (:class:`ChunkHistory`); it is ``None`` for a
    consumer that declared none.
    """

    samples: Any
    modes: tuple[int, ...]
    sample_start: int
    sample_stop: int
    t0: float
    dt: float
    valid_length: int
    end: TimeChunkEnd
    sequence: int = 0
    point_index: int = 0
    trajectory_start: int = 0
    step_range: tuple[int, int] = (0, 0)
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    history: ChunkHistory | None = None

    @property
    def n_new(self) -> int:
        """Number of samples this chunk delivers."""
        return int(self.sample_stop - self.sample_start)

    @property
    def n_traj(self) -> int:
        """Number of trajectories in this stream."""
        return int(self.samples.shape[0])

    @property
    def n_channels(self) -> int:
        """Number of delivered mode channels."""
        return int(self.samples.shape[2])

    def __post_init__(self) -> None:
        """Reject a chunk whose geometry contradicts itself."""
        shape = getattr(self.samples, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(
                "TimeChunk.samples must be a (n_traj, n_new, n_channel) view, "
                f"got shape {shape}"
            )
        if int(shape[1]) != self.n_new:
            raise ValueError(
                f"TimeChunk holds {shape[1]} samples but declares the range "
                f"[{self.sample_start}, {self.sample_stop})"
            )
        if int(shape[2]) != len(self.modes):
            raise ValueError(
                f"TimeChunk holds {shape[2]} channels but declares "
                f"{len(self.modes)} modes"
            )
        if self.channel_names and len(self.channel_names) != len(self.modes):
            raise ValueError(
                f"TimeChunk declares {len(self.channel_names)} channel names "
                f"for {len(self.modes)} channels"
            )
        if self.units and len(self.units) != len(self.modes):
            raise ValueError(
                f"TimeChunk declares {len(self.units)} unit annotations for "
                f"{len(self.modes)} channels"
            )
        if not 0 <= self.valid_length <= self.n_new:
            raise ValueError(
                f"TimeChunk.valid_length={self.valid_length} is outside "
                f"[0, {self.n_new}]"
            )
        history = self.history
        if history is not None:
            if history.n_traj != int(shape[0]):
                raise ValueError(
                    f"TimeChunk history carries {history.n_traj} trajectories "
                    f"but the chunk carries {int(shape[0])}"
                )
            if history.sample_stop > self.sample_start:
                raise ValueError(
                    "TimeChunk history must precede the chunk: history stops at "
                    f"{history.sample_stop}, chunk starts at {self.sample_start}"
                )


@dataclass(frozen=True)
class TileHistory:
    """Borrowed point-major history window of one tile's scan points.

    ``samples`` is a ``(n_points * n_traj, n_history, n_channel)`` view over
    the runtime-owned history storage, where point block ``p`` occupies rows
    ``[p * n_traj, (p + 1) * n_traj)`` and is the same contiguous tail its
    single-point :class:`ChunkHistory` exposes. Every point of one tile
    receives the same stream boundaries, so the range ``[sample_start,
    sample_stop)``, the count ``n_samples`` and the sample spacing are shared;
    a schedule whose points disagree refuses to build a tile window instead of
    pairing samples that were never adjacent.
    """

    samples: Any
    modes: tuple[int, ...]
    sample_start: int
    sample_stop: int
    t0: float
    dt: float
    n_points: int
    n_traj: int

    @property
    def n_samples(self) -> int:
        """Number of retained history samples per point."""
        return int(self.sample_stop - self.sample_start)

    @property
    def n_channels(self) -> int:
        """Number of channels in the history."""
        return int(self.samples.shape[2])

    def __post_init__(self) -> None:
        """Reject a window whose geometry contradicts itself."""
        shape = getattr(self.samples, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(
                "TileHistory.samples must be a (n_points*n_traj, n_history, "
                f"n_channel) view, got shape {shape}"
            )
        if int(shape[0]) != int(self.n_points) * int(self.n_traj):
            raise ValueError(
                f"TileHistory holds {int(shape[0])} rows for "
                f"{int(self.n_points)} points x {int(self.n_traj)} trajectories"
            )
        if int(shape[1]) != self.n_samples:
            raise ValueError(
                f"TileHistory holds {int(shape[1])} samples but declares the "
                f"range [{self.sample_start}, {self.sample_stop})"
            )
        if int(shape[2]) != len(self.modes):
            raise ValueError(
                f"TileHistory holds {int(shape[2])} channels but declares "
                f"{len(self.modes)} modes"
            )

    def point(self, offset: int) -> ChunkHistory:
        """Return the :class:`ChunkHistory` of one point block, as a view."""
        index = int(offset)
        if not 0 <= index < int(self.n_points):
            raise IndexError(f"tile point {index} outside [0, {self.n_points})")
        start = index * int(self.n_traj)
        return ChunkHistory(
            samples=self.samples[start : start + int(self.n_traj)],
            modes=self.modes,
            sample_start=self.sample_start,
            sample_stop=self.sample_stop,
            t0=self.t0,
            dt=self.dt,
        )


@dataclass(frozen=True)
class TimeTileChunk:
    """One ordered time segment of a whole scan tile's trajectories.

    This is the batched counterpart of :class:`TimeChunk` (§5.1 of the task
    book): one plugin instance reads the point-major rows of every scan point
    of a tile in one call. ``samples`` is a **borrowed view** of shape
    ``(n_points * n_traj, n_new, n_source_channel)``: rows
    ``[p * n_traj, (p + 1) * n_traj)`` belong to point ``p``. The view is never
    a copy of the tile: the runtime builds it as a strided slice of the
    integrator's saved block and passes the equivalent row-range description
    here. ``modes`` names the channels the consumer reads (its selected
    columns, in delivery order), ``columns[k]`` is the column of ``samples``
    that carries ``modes[k]``, and ``source_modes`` labels the columns of
    ``samples`` itself. When ``columns`` is the identity over ``source_modes``
    the tile carries the consumer's stream unchanged.

    ``point_indices`` are the **absolute** scan-point indices in row order
    (never tile-local ids), ``n_points`` the tile point count ``P`` and
    ``n_traj`` the actual physical batch ``B`` of every point (a tail batch is
    simply its true length; it is never padded). ``sample_start``/``sample_stop``
    are the half-open range of sampled signal indices first reached by this
    call, identical for every point of one synchronized tile stream; the
    optional ``history`` carries the bounded, point-major history window a
    retaining consumer declared.

    Empty deliveries (``n_new == 0``), single-point tiles (``P == 1``),
    single-trajectory batches (``B == 1``) and non-identity column selections
    are all legal values of this descriptor; they are not special cases of a
    copied array.
    """

    samples: Any
    modes: tuple[int, ...]
    columns: tuple[int, ...]
    source_modes: tuple[int, ...]
    point_indices: tuple[int, ...]
    sample_start: int
    sample_stop: int
    t0: float
    dt: float
    valid_length: int
    end: TimeChunkEnd
    sequence: int = 0
    trajectory_start: int = 0
    step_range: tuple[int, int] = (0, 0)
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    history: TileHistory | None = None

    @property
    def n_points(self) -> int:
        """Number of scan points in this tile block."""
        return len(self.point_indices)

    @property
    def n_traj(self) -> int:
        """Physical trajectory batch size of every point."""
        return int(self.samples.shape[0]) // max(1, self.n_points)

    @property
    def n_new(self) -> int:
        """Number of new samples every point delivers."""
        return int(self.sample_stop - self.sample_start)

    @property
    def n_channels(self) -> int:
        """Number of channels the consumer reads."""
        return len(self.modes)

    @property
    def source_channels(self) -> int:
        """Number of columns the borrowed sample block carries."""
        return int(self.samples.shape[2])

    def point_rows(self, offset: int) -> tuple[int, int]:
        """Row range ``[first, stop)`` of one point block."""
        index = int(offset)
        width = int(self.samples.shape[0]) // max(1, self.n_points)
        if not 0 <= index < self.n_points:
            raise IndexError(f"tile point {index} outside [0, {self.n_points})")
        return index * width, (index + 1) * width

    def point_samples(self, offset: int) -> Any:
        """Borrowed ``(n_traj, n_new, n_source_channel)`` view of one point."""
        first, stop = self.point_rows(offset)
        return self.samples[first:stop]

    def point_history(self, offset: int) -> ChunkHistory | None:
        """Borrowed history window of one point, or ``None``."""
        if self.history is None:
            return None
        return self.history.point(offset)

    def __post_init__(self) -> None:
        """Reject a tile chunk whose geometry contradicts itself."""
        shape = getattr(self.samples, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(
                "TimeTileChunk.samples must be a (n_points*n_traj, n_new, "
                f"n_source_channel) view, got shape {shape}"
            )
        if self.n_points < 1:
            raise ValueError("TimeTileChunk needs at least one scan point")
        if int(shape[0]) % self.n_points:
            raise ValueError(
                f"TimeTileChunk carries {int(shape[0])} rows which do not "
                f"divide into {self.n_points} scan point(s)"
            )
        if int(shape[1]) != self.n_new:
            raise ValueError(
                f"TimeTileChunk holds {int(shape[1])} samples but declares the "
                f"range [{self.sample_start}, {self.sample_stop})"
            )
        if int(shape[2]) != len(self.source_modes):
            raise ValueError(
                f"TimeTileChunk carries {int(shape[2])} source channel(s) but "
                f"declares {len(self.source_modes)} source mode(s)"
            )
        if len(self.columns) != len(self.modes):
            raise ValueError(
                f"TimeTileChunk declares {len(self.columns)} column(s) for "
                f"{len(self.modes)} selected mode(s)"
            )
        if any(not 0 <= int(column) < int(shape[2]) for column in self.columns):
            raise ValueError(
                f"TimeTileChunk column selection {list(self.columns)} is "
                f"outside the {int(shape[2])} delivered column(s)"
            )
        if len(set(self.point_indices)) != self.n_points:
            raise ValueError(
                "TimeTileChunk names the same absolute scan point twice: "
                f"{list(self.point_indices)}"
            )
        if self.channel_names and len(self.channel_names) != len(self.modes):
            raise ValueError(
                f"TimeTileChunk declares {len(self.channel_names)} channel "
                f"names for {len(self.modes)} channels"
            )
        if self.units and len(self.units) != len(self.modes):
            raise ValueError(
                f"TimeTileChunk declares {len(self.units)} unit annotations for "
                f"{len(self.modes)} channels"
            )
        if not 0 <= self.valid_length <= self.n_new:
            raise ValueError(
                f"TimeTileChunk.valid_length={self.valid_length} is outside "
                f"[0, {self.n_new}]"
            )
        history = self.history
        if history is not None:
            if history.n_points != self.n_points or history.n_traj != self.n_traj:
                raise ValueError(
                    "TimeTileChunk history carries "
                    f"{history.n_points}x{history.n_traj} trajectories but the "
                    f"chunk carries {self.n_points}x{self.n_traj}"
                )
            if history.sample_stop > self.sample_start:
                raise ValueError(
                    "TimeTileChunk history must precede the chunk: history "
                    f"stops at {history.sample_stop}, chunk starts at "
                    f"{self.sample_start}"
                )


@dataclass(frozen=True)
class TimeConsumerSchema:
    """Layout of the stream one consumer state is prepared for.

    ``modes`` are the channels the consumer reads (in delivery column order),
    ``dtype`` the sample dtype of the stream it consumes, and
    ``planned_samples`` the number of samples the time plan propagates to this
    node for the whole stream (including the initial state of a ``t0 = 0``
    run). ``point_index`` is the absolute scan point, so two points of one tile
    never share a state. ``channel_names`` and ``units`` carry the resolved
    channel metadata of the incoming stream.
    """

    label: str
    modes: tuple[int, ...]
    dtype: str
    n_traj: int
    dt: float
    t0: float
    planned_samples: int
    point_index: int = 0
    statistical_blocks: int = 1
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    history_samples: int = 0


@dataclass(frozen=True)
class TimeConsumerContext:
    """Services the runtime hands to one consumer invocation."""

    backend: Any
    label: str
    point_index: int = 0
    reporter: Any | None = None
    cancellation: Any | None = None
    scheduler: Any | None = None

    def raise_if_cancelled(self) -> None:
        """Raise when the scheduler cancelled the job."""
        cancellation = self.cancellation
        if cancellation is not None:
            cancellation.raise_if_cancelled()

    def report(self, *, completed: float, unit: str, stage: str = "analyze") -> None:
        """Heartbeat progress through the scheduler reporter, when present."""
        if self.reporter is not None:
            self.reporter.update(completed=float(completed), unit=unit, stage=stage)


@dataclass(frozen=True)
class TimeConsumerCapabilities:
    """Implementation-side capabilities of one time consumer.

    ``kind`` is the semantic class of the consumer. ``bounded_state`` states
    that the cross-chunk state does not grow with the number of chunks;
    ``channels_resolved_at_runtime`` marks a consumer whose channel count is
    only known from the run's recorded signal, which means its declaration could
    not state the size of its bounded state and the planner must refuse it;
    ``real_channels`` is the channel count the implementation itself reports
    once its input schema is known (``None`` leaves it to the declaration).
    ``max_history_samples`` is the largest number of past samples the consumer
    keeps (the declaration's ``max_lookahead_samples`` is the forward delay).
    ``requires_sampling_stride`` pins the sampling grid the consumer expects.
    ``state_bytes_per_*`` are the cross-chunk accumulators the consumer keeps on
    the sample backend and ``host_state_bytes_per_*`` the counters and segment
    boundaries it keeps as host ``numpy`` arrays; ``time_consumer_support``
    requires both halves of the declaration to agree on all four numbers.
    ``supports_restore`` states that ``checkpoint`` exports the complete
    cross-chunk state as portable values and that ``restore`` continues the
    stream exactly from it; the planner needs it on every time-phase node of a
    job that asks for the ``time`` resume level.
    ``supports_padded_window`` states that the consumer folds only the first
    ``valid_length`` samples of a chunk and ignores the trailing padding a
    sampled-product producer may leave in it. A chunk whose ``valid_length`` is
    below ``n_new`` is refused at every entry of a consumer that does not
    declare it: whether padding is acceptable is a property of the consumer,
    never something the runtime infers from the samples it happens to hold.
    For a transform, ``anchor_lag_samples``, ``output_dtype``,
    ``output_modes``, ``channel_names`` and ``units`` describe its output
    stream and must agree with its final declaration.
    """

    kind: TimeConsumerKind = "time_reduction"
    bounded_state: bool = True
    #: Whether the consumer implements the optional batched tile entry
    #: (``prepare_tile`` / ``consume_tile``). ``False`` keeps the per-point
    #: schedule; a third-party consumer needs no new method.
    batched_delivery: bool = False
    #: Whether the consumer accepts a padded window (``valid_length < n_new``).
    #: ``False`` — the default — makes the runtime refuse such a delivery at
    #: every entry instead of letting a consumer fold padding as data.
    supports_padded_window: bool = False
    max_lookahead_samples: int = 0
    max_history_samples: int = 0
    allows_empty_chunks: bool = True
    supports_early_termination: bool = False
    supports_restore: bool = False
    retains_history: bool = False
    requires_sampling_stride: int | None = None
    channels_resolved_at_runtime: bool = False
    backend_requirements: tuple[str, ...] = ()
    state_bytes_per_trajectory: int = 0
    state_bytes_per_point: int = 0
    host_state_bytes_per_trajectory: int = 0
    host_state_bytes_per_point: int = 0
    real_channels: int | None = None
    anchor_lag_samples: int = 0
    output_dtype: str | None = None
    output_modes: tuple[int, ...] = ()
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the declared magnitudes."""
        if self.kind not in TIME_CONSUMER_KINDS:
            raise ValueError(
                f"unknown time consumer kind {self.kind!r}; expected one of "
                f"{list(TIME_CONSUMER_KINDS)}"
            )
        for name in (
            "max_lookahead_samples",
            "max_history_samples",
            "state_bytes_per_trajectory",
            "state_bytes_per_point",
            "host_state_bytes_per_trajectory",
            "host_state_bytes_per_point",
            "anchor_lag_samples",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.real_channels is not None and self.real_channels < 0:
            raise ValueError("real_channels must be non-negative")
        if self.requires_sampling_stride is not None and (
            self.requires_sampling_stride < 1
        ):
            raise ValueError("requires_sampling_stride must be a positive integer")


@dataclass(frozen=True)
class TimeStreamingInputSchema:
    """What the planner knows about the input stream of one time node.

    Passed to the final declaration/capability resolvers, so declarations that
    depend on the input schema (``modes=None`` meaning "every recorded mode")
    resolve against the actual stream instead of a placeholder count.
    ``modes`` are the channel labels of the incoming stream, ``channels`` its
    count, ``dtype`` its sample dtype and ``planned_samples`` the sample count
    the plan propagates to this node.
    """

    label: str
    modes: tuple[int, ...]
    channels: int
    dtype: str
    n_traj: int = 1
    dt: float = 0.0
    t0: float = 0.0
    planned_samples: int = 0
    record_modes: tuple[int, ...] = ()
    record_channels: int = 0
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize the channel labels and count."""
        modes = tuple(int(mode) for mode in self.modes)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "channel_names", tuple(self.channel_names))
        object.__setattr__(self, "units", tuple(self.units))
        if int(self.channels) != len(modes):
            if self.modes and self.channels:
                raise ValueError(
                    f"TimeStreamingInputSchema declares channels={self.channels} "
                    f"for {len(modes)} channel modes"
                )
            object.__setattr__(self, "channels", len(modes))


@runtime_checkable
class TimeConsumer(Protocol):
    """A compiled consumer of an ordered trajectory-record stream.

    ``prepare`` creates the independent state of one tile / batch / node and
    must not reuse state of another point or batch. ``consume`` receives the
    next ordered chunk of the same stream and either accumulates into the state
    or returns zero or more consumable views for its successors. ``finalize``
    handles the tail and emits the complete products of one point's
    trajectories.

    ``checkpoint`` / ``restore`` carry that state across a time-level resume:
    the runtime calls them at every safe integration boundary
    (``checkpoint.level: time``), so a payload must hold the *complete*
    cross-chunk state as portable values — including anything a transform has
    not delivered yet — and ``restore`` must rebuild a state that continues the
    stream exactly. A consumer that cannot do so reports
    ``TimeConsumerCapabilities.supports_restore=False`` and the planner refuses
    the time level for a job that configures it; batch-level resume replays the
    interrupted trajectory batch and needs no state snapshot.
    """

    def capabilities(self) -> TimeConsumerCapabilities:
        """Return the implementation-side capability record."""
        ...

    def prepare(self, schema: TimeConsumerSchema, plan: Any, backend: Any) -> Any:
        """Create the per-point, per-batch state of this consumer."""
        ...

    def consume(
        self, chunk: TimeChunk, state: Any, context: TimeConsumerContext
    ) -> Any:
        """Consume the next ordered chunk.

        A ``transform`` returns the views its successors should see: ``None``,
        one :class:`TimeChunk` or a sequence of them, in delivery order. A
        ``time_reduction`` / ``record_only`` consumer returns ``None`` and
        accumulates into its state.
        """
        ...

    def finalize(self, state: Any, end: TimeChunkEnd) -> Any:
        """Emit the complete typed products of one point's trajectories.

        A ``time_reduction`` / ``record_only`` consumer returns a mapping of
        typed products. A ``transform`` returns the views of its drained tail in
        the same form as :meth:`consume`; the runtime hands them to its
        successors before any successor is finalized.
        """
        ...

    def checkpoint(self, state: Any) -> dict[str, Any]:
        """Serialize the cross-chunk state to portable sufficient statistics."""
        ...

    def restore(self, snapshot: Any, plan: Any, backend: Any) -> Any:
        """Rebuild a state from a :meth:`checkpoint` payload."""
        ...


@dataclass(frozen=True)
class ObserverStreamingDeclaration:
    """Boundedness facts an observer declares for time-streamed runs.

    An observer never sees the trajectory record, so its state is bounded by
    the ensemble size unless the implementation accumulates a per-check event
    list. ``bounded_state`` states that the state (and the final payload) does
    not grow with the number of integration checks; ``unbounded_events`` marks
    an observer that appends one record per check or per hit, which a
    time-streamed job refuses. ``can_stop_batch`` / ``can_fail_job`` report
    whether the configured observer can end the batch before the planned number
    of steps, which a consumer that needs the final length cannot accept.

    ``exact_state`` states that the observer exports its whole run state through
    :meth:`Observer.export_state` as portable values and accepts it back through
    :meth:`Observer.import_state`, so a time-level resume can restore the
    debounce counters, the confirmed hits and their timestamps instead of
    re-deriving a different stream. An observer that cannot do so keeps the
    conservative default and the planner refuses a time-level resume for a job
    that configures it.
    """

    bounded_state: bool = False
    unbounded_events: bool = False
    can_stop_batch: bool = False
    can_fail_job: bool = False
    state_bytes_per_trajectory: int = 0
    exact_state: bool = False

    @property
    def streaming_capable(self) -> bool:
        """Whether the observer may run in a time-streamed job."""
        return bool(self.bounded_state and not self.unbounded_events)

    @property
    def can_end_batch_early(self) -> bool:
        """Whether the configured observer can end a batch before its last step."""
        return bool(self.can_stop_batch or self.can_fail_job)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible declaration metadata."""
        return {
            "bounded_state": self.bounded_state,
            "unbounded_events": self.unbounded_events,
            "can_stop_batch": self.can_stop_batch,
            "can_fail_job": self.can_fail_job,
            "state_bytes_per_trajectory": self.state_bytes_per_trajectory,
            "exact_state": self.exact_state,
        }


def observer_streaming_declarations(
    observers: Mapping[str, Any] | None,
) -> tuple[tuple[str, ObserverStreamingDeclaration], ...]:
    """Return the streaming declaration of every configured observer.

    An observer that does not implement the declaration is conservatively
    reported as unbounded, so the planner keeps an undeclared observer on the
    materialized path instead of guessing.
    """
    declarations: list[tuple[str, ObserverStreamingDeclaration]] = []
    for name, observer in (observers or {}).items():
        provider = getattr(observer, "streaming_declaration", None)
        declaration = provider() if callable(provider) else None
        if not isinstance(declaration, ObserverStreamingDeclaration):
            declaration = ObserverStreamingDeclaration(bounded_state=False)
        declarations.append((str(name), declaration))
    return tuple(declarations)


@dataclass(frozen=True)
class TimeConsumerSupport:
    """Both halves of a consumer contract, after they have been checked."""

    declaration: Any
    capabilities: TimeConsumerCapabilities
    consumer: Any


def time_consumer_support(
    analyser: Any, *, label: str, schema: TimeStreamingInputSchema | None = None
) -> TimeConsumerSupport | None:
    """Return both halves of the time-consumer contract of one analyser.

    ``None`` means the analyser does not claim time streaming at all. A claim
    without an implementation, or an implementation that contradicts the
    declaration, raises :class:`TimeConsumerContractError`: the two halves are
    checked against each other at planning time so that a declared capability
    can never run on a missing implementation.

    With ``schema`` the configuration declaration is resolved into its *final*
    declaration through the analyser's ``resolve_time_streaming`` hook (and the
    consumer's ``resolve_capabilities`` hook), and the contract is checked
    again on that final layer. A declaration that depends on the input schema
    (``modes=None`` means "all recorded modes") is therefore sized from the
    actual stream, and a disagreement between the final declaration and the
    implementation is still refused.
    """
    provider = getattr(analyser, "execution_capabilities", None)
    if not callable(provider):
        return None
    capabilities = provider()
    declaration = getattr(capabilities, "time_streaming", None)
    if not bool(getattr(capabilities, "supports_time_streaming", False)):
        if declaration is not None:
            raise TimeConsumerContractError(
                f"analyser {label!r} declares a time streaming contract but "
                "reports supports_time_streaming=False"
            )
        return None
    if declaration is None:
        raise TimeConsumerContractError(
            f"analyser {label!r} reports supports_time_streaming=True without a "
            "TimeStreamingDeclaration, so its bounded state cannot be planned"
        )
    factory = getattr(analyser, "time_consumer", None)
    if not callable(factory):
        raise TimeConsumerContractError(
            f"analyser {label!r} declares time streaming but implements no "
            "TimeConsumer: add time_consumer() returning a consumer with "
            "prepare/consume/finalize/checkpoint/restore, or drop the "
            "declaration"
        )
    consumer = factory()
    if consumer is None:
        raise TimeConsumerContractError(
            f"analyser {label!r} declares time streaming but time_consumer() "
            "returned None; a declared capability without an implementation is "
            "not a capability"
        )
    missing = [
        name
        for name in (*_TIME_CONSUMER_METHODS, "capabilities")
        if not callable(getattr(consumer, name, None))
    ]
    if missing:
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} does not implement "
            f"{missing}; the contract needs prepare/consume/finalize/"
            "checkpoint/restore/capabilities"
        )
    implementation = consumer.capabilities()
    if not isinstance(implementation, TimeConsumerCapabilities):
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} returned "
            f"{type(implementation).__name__} from capabilities(); expected "
            "TimeConsumerCapabilities"
        )
    _check_consistency(label, declaration, implementation)
    if schema is not None:
        declaration = _resolve_declaration(label, analyser, declaration, schema)
        implementation = _resolve_capabilities(label, consumer, implementation, schema)
        if not isinstance(implementation, TimeConsumerCapabilities):
            raise TimeConsumerContractError(
                f"time consumer of analyser {label!r} returned "
                f"{type(implementation).__name__} from resolve_capabilities(); "
                "expected TimeConsumerCapabilities"
            )
        _check_consistency(label, declaration, implementation)
    return TimeConsumerSupport(
        declaration=declaration,
        capabilities=implementation,
        consumer=consumer,
    )


def _resolve_declaration(
    label: str, analyser: Any, declaration: Any, schema: TimeStreamingInputSchema
) -> Any:
    """Resolve the configuration declaration against the actual input schema."""
    resolver = getattr(analyser, "resolve_time_streaming", None)
    if not callable(resolver):
        return declaration
    resolved = resolver(schema)
    if not isinstance(resolved, type(declaration)):
        raise TimeConsumerContractError(
            f"analyser {label!r} resolved its time streaming declaration to "
            f"{type(resolved).__name__}; expected TimeStreamingDeclaration"
        )
    return resolved


def _resolve_capabilities(
    label: str,
    consumer: Any,
    implementation: TimeConsumerCapabilities,
    schema: TimeStreamingInputSchema,
) -> TimeConsumerCapabilities:
    """Resolve the implementation capabilities against the actual schema."""
    resolver = getattr(consumer, "resolve_capabilities", None)
    if not callable(resolver):
        return implementation
    resolved = resolver(schema)
    if not isinstance(resolved, TimeConsumerCapabilities):
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} resolved its capabilities to "
            f"{type(resolved).__name__}; expected TimeConsumerCapabilities"
        )
    return resolved


def _check_consistency(label: str, declaration: Any, implementation: Any) -> None:
    """Reject a declaration that contradicts its implementation."""
    if implementation.channels_resolved_at_runtime and int(declaration.real_channels):
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} resolves its channels at run "
            f"time but declares real_channels={declaration.real_channels}"
        )
    if not implementation.bounded_state:
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} declares an unbounded cross-chunk "
            "state; a time-streamed plan needs a bounded state"
        )
    deltas: list[str] = []
    if int(implementation.max_lookahead_samples) != int(
        declaration.max_lookahead_samples
    ):
        deltas.append(
            "max_lookahead_samples "
            f"declared {declaration.max_lookahead_samples}, implemented "
            f"{implementation.max_lookahead_samples}"
        )
    if int(implementation.max_history_samples) > int(declaration.max_lookahead_samples):
        deltas.append(
            f"retains {implementation.max_history_samples} history samples but "
            f"declares max_lookahead_samples={declaration.max_lookahead_samples}"
        )
    if declaration.requires_known_length and implementation.supports_early_termination:
        deltas.append(
            "declares requires_known_length=True but the implementation claims "
            "supports_early_termination=True"
        )
    if (
        int(implementation.state_bytes_per_trajectory)
        != int(declaration.state_bytes_per_trajectory)
        or int(implementation.state_bytes_per_point)
        != int(declaration.state_bytes_per_point)
        or int(implementation.host_state_bytes_per_trajectory)
        != int(declaration.host_state_bytes_per_trajectory)
        or int(implementation.host_state_bytes_per_point)
        != int(declaration.host_state_bytes_per_point)
    ):
        deltas.append(
            "state sizes declared "
            f"({declaration.state_bytes_per_trajectory}/"
            f"{declaration.state_bytes_per_point} backend, "
            f"{declaration.host_state_bytes_per_trajectory}/"
            f"{declaration.host_state_bytes_per_point} host) but implemented "
            f"({implementation.state_bytes_per_trajectory}/"
            f"{implementation.state_bytes_per_point} backend, "
            f"{implementation.host_state_bytes_per_trajectory}/"
            f"{implementation.host_state_bytes_per_point} host)"
        )
    if implementation.requires_sampling_stride is not None and (
        declaration.sampling_stride is not None
        and int(implementation.requires_sampling_stride)
        != int(declaration.sampling_stride)
    ):
        deltas.append(
            f"sampling stride declared {declaration.sampling_stride}, "
            f"implemented {implementation.requires_sampling_stride}"
        )
    if implementation.real_channels is not None and int(
        implementation.real_channels
    ) != int(declaration.real_channels):
        deltas.append(
            f"real_channels declared {declaration.real_channels}, implemented "
            f"{implementation.real_channels}"
        )
    if int(implementation.anchor_lag_samples) != int(declaration.anchor_lag_samples):
        deltas.append(
            "anchor_lag_samples "
            f"declared {declaration.anchor_lag_samples}, implemented "
            f"{implementation.anchor_lag_samples}"
        )
    if (
        implementation.output_dtype is not None
        and declaration.output_dtype is not None
        and implementation.output_dtype != declaration.output_dtype
    ):
        deltas.append(
            f"output dtype declared {declaration.output_dtype}, implemented "
            f"{implementation.output_dtype}"
        )
    for name in ("output_modes", "channel_names", "units"):
        implemented = tuple(getattr(implementation, name))
        declared = tuple(getattr(declaration, name))
        if implemented and declared and implemented != declared:
            deltas.append(
                f"{name} declared {list(declared)}, implemented {list(implemented)}"
            )
        if implemented and not declared and declaration.real_channels:
            deltas.append(
                f"{name} implemented as {list(implemented)} but the declaration "
                "names no channels"
            )
    if deltas:
        raise TimeConsumerContractError(
            f"time consumer of analyser {label!r} disagrees with its "
            "TimeStreamingDeclaration: " + "; ".join(deltas)
        )


def require_unpadded_window(chunk: Any, *, label: str, entry: str) -> None:
    """Refuse a padded delivery at an entry that folds every delivered sample.

    ``valid_length < n_new`` comes from the sampled-product model, where a
    window may carry trailing padding; a reduction that reduces every sample it
    is handed would fold that padding as data. Both the per-point entry and the
    batched tile entry of such a consumer call this guard, so a padded window is
    refused the same way whichever entry the schedule picked.
    """
    n_new = int(chunk.n_new)
    valid = int(chunk.valid_length)
    if valid == n_new:
        return
    raise ValueError(
        f"{label} {entry} carries {n_new} sample(s) but declares {valid} valid; "
        f"a padded window is not supported by the {entry} entry"
    )


def require_declared_padding(
    chunk: Any, *, label: str, entry: str, supports_padded_window: bool
) -> None:
    """Refuse a padded window at any consumer that did not declare support.

    Every consumer entry — the per-point one, the batched tile one and each
    transform view handed downstream — checks the delivery against the
    consumer's own ``supports_padded_window`` declaration, so the padding policy
    of a plugin is an explicit capability rather than an inference from the
    samples a call happens to carry.
    """
    if bool(supports_padded_window):
        return
    n_new = int(chunk.n_new)
    valid = int(chunk.valid_length)
    if valid == n_new:
        return
    raise ValueError(
        f"{label} {entry} carries {n_new} sample(s) but declares {valid} valid; "
        f"the consumer does not declare supports_padded_window, so a padded "
        f"window is refused at the {entry} entry"
    )


def owned_copy(samples: Any, backend: Any = None) -> Any:
    """Return a copy of a borrowed chunk array with an independent lifetime.

    A chunk view lives only for the duration of ``consume``: the next fused
    integrator call overwrites it. Anything a consumer keeps — history, a last
    state, cross-stream data — must be copied through this helper first.
    """
    if backend is not None:
        copier = getattr(backend, "copy", None)
        if callable(copier):
            return copier(samples)
    copier = getattr(samples, "copy", None)
    if callable(copier):
        return copier()
    raise TypeError(
        f"cannot copy a borrowed chunk array of type {type(samples).__name__}"
    )
