"""qphase_sde: Optional reduction description of a time reduction (2.0)
---------------------------------------------------------
The time-consumer contract (:mod:`~qphase_sde.contracts.streaming`) states
*how* a consumer is driven. This module states *what it reduces*, in a
read-only form a planner can size and a backend can generate a kernel from
(SDE V1.1 §4.1).

``reduction_spec(schema)``
    The optional capability. A plugin implements it next to its time consumer
    and returns a :class:`ReductionSpec` built from its **already validated
    configuration** and the **resolved input schema** of the node it consumes.
    A plain :class:`~qphase_sde.contracts.streaming.TimeConsumer` and every
    third-party plugin without the hook need not implement it;
    ``supports_time_streaming`` keeps meaning "bounded time streaming" and
    never implies that a CUDA specialisation exists.

The description carries five groups of facts:

``input``
    source and mode mapping, dtype, effective length, the actual ``sample_dt``,
    the sampling rate, history and lookahead — always the *resolved node
    input*, never a nominal configuration value.
``observable``
    the resolved :class:`~qphase_sde.numerics.multitime.CompiledMultitime`, or a
    structured description of occupation numbers and symmetric products. A
    representation the fused backend cannot read is a declared fallback, not a
    silent substitution.
``accumulation``
    per-trajectory totals, segment sums, correlated products, counts, the
    accumulation precision, whether a covariance is reduced and how a merged
    one is combined.
``scope``
    the map from input samples to valid anchors, the segment boundaries, the
    retained history, and the behaviour of an empty window and of a tail block.
``execution``
    the selected implementation and the reason for any fallback, the template
    version, the channel grouping, the state layout, the required workspace and
    the resume protocol version.

The description duplicates no fact the existing declarations already carry: the
bounded-state sizes stay on :class:`~qphase_sde.contracts.analyser.
TimeStreamingDeclaration`, the channels, lags and labels stay on the schema,
and the expressions stay on ``CompiledMultitime``. It references them.

Public API
----------
ReductionSchema
    The resolved input facts both the planner and the runtime consumer hold.
ReductionInput / ReductionObservable / ReductionAccumulation / ReductionScope
    The four descriptive groups of one reduction.
ReductionExecution
    The selected implementation, its fallback reason and its generated-code
    key facts.
ReductionSpec
    The complete read-only description.
ReductionSpecProvider
    Structural type of a plugin that provides one.
reduction_support
    Resolve the description of one analyser against a schema, or ``None`` when
    the plugin does not provide one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "GENERIC_IMPLEMENTATION",
    "REDUCTION_SPEC_SCHEMA",
    "ReductionAccumulation",
    "ReductionExecution",
    "ReductionInput",
    "ReductionObservable",
    "ReductionSchema",
    "ReductionScope",
    "ReductionSpec",
    "ReductionSpecProvider",
    "reduction_support",
]

#: Version of the description layout itself. It enters the generated-code
#: cache key, so a changed field meaning can never reuse an old kernel.
REDUCTION_SPEC_SCHEMA = "sde.reduction_spec/1"

#: Implementation a description selects when no specialised path applies.
GENERIC_IMPLEMENTATION = "generic_streaming"


@dataclass(frozen=True)
class ReductionSchema:
    """The resolved input facts of one reduction.

    Built from whichever schema object the caller holds
    (:class:`~qphase_sde.contracts.streaming.TimeStreamingInputSchema` in the
    planner, :class:`~qphase_sde.contracts.streaming.TimeConsumerSchema` in the
    runtime consumer), so planning and execution describe the same node input
    with one type.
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
    record_modes: tuple[int, ...] = ()
    sampling_stride: int | None = None

    @classmethod
    def from_schema(
        cls, schema: Any, *, sampling_stride: int | None = None
    ) -> ReductionSchema:
        """Adapt a planner or runtime schema object to this description.

        Only the documented fields of either schema are read; a schema object
        that lacks one falls back to its neutral default, never to a nominal
        configuration value the caller did not resolve.
        """
        return cls(
            label=str(getattr(schema, "label", "")),
            modes=tuple(int(mode) for mode in getattr(schema, "modes", ())),
            dtype=str(getattr(schema, "dtype", "")),
            n_traj=int(getattr(schema, "n_traj", 1)),
            dt=float(getattr(schema, "dt", 0.0)),
            t0=float(getattr(schema, "t0", 0.0)),
            planned_samples=int(getattr(schema, "planned_samples", 0)),
            point_index=int(getattr(schema, "point_index", 0)),
            statistical_blocks=int(getattr(schema, "statistical_blocks", 1)),
            channel_names=tuple(
                str(name) for name in getattr(schema, "channel_names", ())
            ),
            units=tuple(str(unit) for unit in getattr(schema, "units", ())),
            history_samples=int(getattr(schema, "history_samples", 0)),
            record_modes=tuple(
                int(mode) for mode in getattr(schema, "record_modes", ())
            ),
            sampling_stride=(
                None if sampling_stride is None else int(sampling_stride)
            ),
        )

    @property
    def channels(self) -> int:
        """Number of channels of the resolved input stream."""
        return len(self.modes)


@dataclass(frozen=True)
class ReductionInput:
    """Where the samples of one reduction come from and how they are laid out.

    ``columns`` maps every physical mode the reduction reads onto the column of
    the incoming stream it occupies; ``valid_length`` is the effective number of
    samples the node receives over the whole stream and ``window_samples`` the
    largest number of samples one delivered chunk can carry, which is the
    capacity the workspace is sized for. ``sample_dt`` is the *actual* spacing
    of the delivered samples and ``sampling_stride`` its rate in integration
    steps.
    """

    source: str
    modes: tuple[int, ...]
    columns: tuple[int, ...]
    dtype: str
    valid_length: int
    window_samples: int
    sample_dt: float
    sampling_stride: int | None
    history_samples: int
    lookahead_samples: int
    channel_names: tuple[str, ...] = ()
    units: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReductionObservable:
    """What is evaluated per anchor before the reduction.

    ``kind`` names the structure:

    ``delayed_products``
        an expression of the shared
        :mod:`~qphase_sde.numerics.multitime` core; ``compiled`` carries the
        resolved :class:`~qphase_sde.numerics.multitime.CompiledMultitime` so
        the backend reads its products, projections and scales directly, and
        ``max_lag`` the shared anchor lag.
    ``none``
        the reduction reads the delivered channels themselves, without a
        projection (the ``channels`` path of a statistics reduction).

    ``parts`` is the set of real projections the channels use and
    ``product_factors`` the distinct ordered factor sequences, which are the
    subexpressions evaluated once per anchor.
    """

    kind: str
    channels: int
    max_lag: int = 0
    parts: tuple[str, ...] = ()
    product_factors: tuple[tuple[tuple[int, int, bool], ...], ...] = ()
    channel_scales: tuple[tuple[float, ...], ...] = ()
    channel_parts: tuple[tuple[str, ...], ...] = ()
    channel_products: tuple[tuple[int, ...], ...] = ()
    compiled: Any = None
    modes: tuple[int, ...] = ()
    occupation: bool = False
    symmetric_pairs: bool = False


@dataclass(frozen=True)
class ReductionAccumulation:
    """What is accumulated, in which precision and how segments are combined.

    ``per_trajectory_sum`` states that the state carries one sum per trajectory
    and reduced channel; ``segments`` the number of statistical segments with
    their own sums; ``correlation_pairs`` the symmetric occupation products of a
    moment reduction; ``needs_covariance`` whether a covariance is reduced and
    ``covariance_merge`` the rule by which a later chunk is merged into it
    (``pairwise_mean_scatter`` keeps the centered scatter matrix and the
    between-chunk mean difference; ``none`` states a reduction without one).
    """

    per_trajectory_sum: bool
    segments: int
    segment_rule: str
    counts: bool
    correlation_pairs: bool
    accumulation_dtype: str
    needs_covariance: bool
    covariance_merge: str
    compensation: str
    companion_terms: bool


@dataclass(frozen=True)
class ReductionScope:
    """The sample grid and the segment boundaries of one reduction.

    ``anchors`` is the anchor rule (``sample_minus_lag``: one anchor per input
    sample offset by the shared lag), ``trailing_samples`` the number of
    trailing input samples that complete no anchor, ``boundary_rule`` the
    segmentation (``floor(k * S / K)`` over the whole valid record or over the
    anchor grid), ``empty_window`` the behaviour of a chunk that completes no
    anchor and ``tail_block`` the behaviour of a final segment shorter than a
    nominal one.
    """

    anchor_rule: str
    anchor_lag: int
    trailing_samples: int
    segments: int
    boundary_rule: str
    history_samples: int
    empty_window: str
    tail_block: str


@dataclass(frozen=True)
class ReductionExecution:
    """The selected implementation and every fact its generated code depends on.

    ``implementation`` names the code path this description selects and
    ``fallback_reason`` is empty exactly when the generic streaming path is the
    selected one for a structural reason; ``template_version`` identifies the
    generator that emits the code and ``code_key`` is the immutable tuple the
    cache is keyed on. ``channel_groups`` partitions the reduced channels into
    register-bounded groups, ``state_layout`` lists the state arrays the fast
    path writes (identical to the generic path's, so a restored state is
    readable by either), ``workspace_bytes`` is the scratch the implementation
    needs and ``protocol_version`` the resume-compatibility version of that
    layout.
    """

    implementation: str
    fallback_reason: str = ""
    template_version: str = ""
    code_key: tuple[Any, ...] = ()
    channel_groups: tuple[tuple[int, ...], ...] = ()
    state_layout: tuple[str, ...] = ()
    workspace_bytes: int = 0
    protocol_version: str = ""
    channel_group_limit: int = 0


@dataclass(frozen=True)
class ReductionSpec:
    """The complete read-only description of one time reduction (§4.1)."""

    label: str
    schema: str
    input: ReductionInput
    observable: ReductionObservable
    accumulation: ReductionAccumulation
    scope: ReductionScope
    execution: ReductionExecution
    facts: Mapping[str, Any] = field(default_factory=dict)

    @property
    def fused(self) -> bool:
        """Whether the description selects a specialised (fused) backend path."""
        return self.execution.implementation != GENERIC_IMPLEMENTATION

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metadata of the whole description.

        ``compiled`` is excluded on purpose: the compiled expression is a
        runtime object, and every fact a reader needs from it (channels,
        products, projections, scales, lags) is already flattened here.
        """
        return {
            "label": self.label,
            "schema": self.schema,
            "input": {
                "source": self.input.source,
                "modes": list(self.input.modes),
                "columns": list(self.input.columns),
                "dtype": self.input.dtype,
                "valid_length": self.input.valid_length,
                "window_samples": self.input.window_samples,
                "sample_dt": self.input.sample_dt,
                "sampling_stride": self.input.sampling_stride,
                "history_samples": self.input.history_samples,
                "lookahead_samples": self.input.lookahead_samples,
                "channel_names": list(self.input.channel_names),
                "units": list(self.input.units),
            },
            "observable": {
                "kind": self.observable.kind,
                "channels": self.observable.channels,
                "max_lag": self.observable.max_lag,
                "parts": list(self.observable.parts),
                "product_factors": [
                    [list(factor) for factor in factors]
                    for factors in self.observable.product_factors
                ],
                "modes": list(self.observable.modes),
                "occupation": self.observable.occupation,
                "symmetric_pairs": self.observable.symmetric_pairs,
            },
            "accumulation": {
                "per_trajectory_sum": self.accumulation.per_trajectory_sum,
                "segments": self.accumulation.segments,
                "segment_rule": self.accumulation.segment_rule,
                "counts": self.accumulation.counts,
                "correlation_pairs": self.accumulation.correlation_pairs,
                "accumulation_dtype": self.accumulation.accumulation_dtype,
                "needs_covariance": self.accumulation.needs_covariance,
                "covariance_merge": self.accumulation.covariance_merge,
                "compensation": self.accumulation.compensation,
                "companion_terms": self.accumulation.companion_terms,
            },
            "scope": {
                "anchor_rule": self.scope.anchor_rule,
                "anchor_lag": self.scope.anchor_lag,
                "trailing_samples": self.scope.trailing_samples,
                "segments": self.scope.segments,
                "boundary_rule": self.scope.boundary_rule,
                "history_samples": self.scope.history_samples,
                "empty_window": self.scope.empty_window,
                "tail_block": self.scope.tail_block,
            },
            "execution": {
                "implementation": self.execution.implementation,
                "fallback_reason": self.execution.fallback_reason,
                "template_version": self.execution.template_version,
                "code_key": [str(part) for part in self.execution.code_key],
                "channel_groups": [
                    list(group) for group in self.execution.channel_groups
                ],
                "state_layout": list(self.execution.state_layout),
                "workspace_bytes": self.execution.workspace_bytes,
                "protocol_version": self.execution.protocol_version,
                "channel_group_limit": self.execution.channel_group_limit,
            },
            "facts": dict(self.facts),
        }


@runtime_checkable
class ReductionSpecProvider(Protocol):
    """A plugin that describes the reduction of one of its time consumers."""

    def reduction_spec(self, schema: Any) -> ReductionSpec:
        """Return the read-only reduction description of one node input."""
        ...


def reduction_support(analyser: Any, schema: Any) -> ReductionSpec | None:
    """Return the reduction description of an analyser for one node input.

    ``None`` means the plugin does not describe its reduction: the plain
    :class:`~qphase_sde.contracts.streaming.TimeConsumer` contract needs no
    description, and a planner that finds none keeps using the generic
    implementation for that node.
    """
    provider = getattr(analyser, "reduction_spec", None)
    if not callable(provider):
        return None
    description = provider(schema)
    if not isinstance(description, ReductionSpec):
        raise TypeError(
            f"reduction_spec of {getattr(analyser, 'name', analyser)!r} returned "
            f"{type(description).__name__}; expected ReductionSpec"
        )
    return description
