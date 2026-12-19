"""Per-trajectory, per-segment and ensemble statistics of sampled channels.

``trajectory_statistics`` reduces real sampled channels of every trajectory to
bounded sufficient statistics and derives the ensemble numbers only once the
whole ensemble is complete (§7.3):

``per_trajectory_sum / mean / integral``
    the sample sum, its mean over the samples and ``sum * h`` where ``h`` is
    the *actual* sample spacing of the reduced stream. No trapezoidal endpoint
    weight is implied: the integral is a sampled sum times the interval.
``block_mean`` / ``block_count``
    contiguous statistical segments of the whole valid sequence, cut at
    ``floor(k * S_valid / K)`` (§5.2). Every segment keeps its own real sample
    count; a segment is never averaged against a neighbour of another length.
    A segment without a sample reports count ``0`` and ``NaN``.
``ensemble_mean`` / ``ensemble_sem`` / ``ensemble_covariance``
    the mean over trajectories and its standard error and covariance, both
    from the per-trajectory means with ``ddof = 1``. A single trajectory keeps
    ``NaN`` — an undefined ensemble error is not zero.
``time_covariance``
    per-trajectory covariance along time with the valid sample count as
    divisor (``ddof = 0``), accumulated by the pairwise-merge rule of §7.3 so
    the between-chunk mean difference is preserved.

Two equivalent configurations exist (§7.2):

``observables``
    delayed field products evaluated by the shared
    :mod:`qphase_sde.numerics.multitime` core. The reduction may run directly
    on the field record chunk by chunk, so no time series is ever
    materialized — and it keeps its own share of the maximum lag: with ``S``
    samples and ``L`` the largest lag the reduction reports ``S - L`` anchors.
``channels``
    named real channels of an incoming sampled-observable time series (for
    example the product of ``multitime_observable``), with the same anchor
    grid, labels and units.

The maxim lag, the tail of the record and the channel metadata are handled by
one code path in both cases: the same consumer, the same accumulation core and
the same product builder.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, cast

import numpy as np
from pydantic import ConfigDict, Field, model_validator
from qphase.backend.base import BackendBase
from qphase.backend.xputil import convert_to_numpy, get_xp
from qphase.core.protocols import PluginConfigBase
from qphase.data import (
    AxisRole,
    DataKind,
    Dataset,
    ProductDeclaration,
    ProductRequirement,
    SamplingBasisSchema,
    UncertaintySchema,
)

from ..contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    AnalyserWorkspaceRequest,
    TimeStreamingDeclaration,
)
from ..contracts.quantities import SDEQuantity
from ..contracts.reduction import (
    GENERIC_IMPLEMENTATION,
    REDUCTION_SPEC_SCHEMA,
    ReductionAccumulation,
    ReductionExecution,
    ReductionInput,
    ReductionObservable,
    ReductionSchema,
    ReductionScope,
    ReductionSpec,
)
from ..numerics.multitime import (
    CompiledMultitime,
    MultitimeTerm,
    compile_multitime,
    distinct_product_count,
    evaluate_multitime,
    max_multitime_lag,
)
from ..numerics.reduction_cuda import (
    CHANNEL_GROUP_LIMIT,
    FUSED_IMPLEMENTATION,
    PROTOCOL_VERSION,
    TEMPLATE_VERSION,
    channel_groups,
    channels_code_key,
    multitime_code_key,
)
from ..products import TypedAxisSpec, assemble_typed_product, stack_payload_leaves
from .base import (
    Analyser,
    check_execution_cancelled,
    map_trajectory_product,
    requirement_source,
    trajectory_requirement,
)
from .sampled_signal import read_sampled_signal, recorded_mode_labels

__all__ = [
    "COV",
    "DIMS",
    "StatisticsAccumulatorCore",
    "StatisticsConfig",
    "TrajectoryStatisticsAnalyser",
    "block_boundaries",
    "build_statistics_product",
    "compensated_add",
    "statistics_units",
]

#: Trailing dims of the required output variables. The leading ``scan`` axis is
#: added by the scan merge of a real scan; a per-point product has none.
ROW = ("trajectory", "channel")
DIMS: dict[str, tuple[str, ...]] = {
    "per_trajectory_sum": ROW,
    "per_trajectory_mean": ROW,
    "per_trajectory_integral": ROW,
    "block_mean": ("trajectory", "block", "channel"),
    "block_count": ("block",),
    "ensemble_mean": ("channel",),
    "ensemble_sem": ("channel",),
    "n_samples": (),
    "dt": (),
    "t0": (),
    "n_traj": (),
}
COV: dict[str, tuple[str, ...]] = {
    "time_covariance": ("trajectory", "channel", "channel_2"),
    "ensemble_covariance": ("channel", "channel_2"),
}

#: Accumulation precision. Every accumulator is float64 and the sample counts
#: are 64-bit integers whatever precision the reduced record carries (§7.3).
ACCUMULATION_DTYPE = np.float64
COUNT_DTYPE = np.int64
PRODUCT_ITEMSIZE = 8


class StatisticsConfig(PluginConfigBase):
    """Configuration of one sampled-channel statistics reduction.

    Exactly one source must be configured: ``observables`` (delayed field
    products, evaluated by the shared multitime core) or ``channels`` (named
    real channels of an incoming sampled-observable time series).

    ``units`` declares the physical unit of the reduced channels. On the
    ``channels`` path the incoming product's own units are used and an explicit
    value has to agree with them; on the ``observables`` path there is no
    incoming signal to read the unit from, so the declared value (default
    ``"1"``, dimensionless) is used.
    """

    model_config = ConfigDict(extra="forbid")

    observables: dict[str, list[MultitimeTerm]] = Field(
        default_factory=dict,
        description="Named delayed field products reduced directly from the "
        "field record",
    )
    channels: list[str] = Field(
        default_factory=list,
        description="Names of the real sampled channels to reduce",
    )
    time_chunk_samples: int = Field(
        8192,
        ge=1,
        description="Maximum anchors folded into the accumulators in one "
        "backend operation",
    )
    time_blocks: int = Field(
        1,
        ge=1,
        description="Contiguous statistical segments of the valid sequence",
    )
    covariance: bool = Field(
        False,
        description="Also reduce the per-trajectory time covariance and the "
        "covariance of the per-trajectory means",
    )
    units: str | None = Field(
        None,
        min_length=1,
        description="Physical unit of the reduced channels; None inherits the "
        "incoming product's unit on the channels path and means dimensionless "
        "on the observables path",
    )

    @model_validator(mode="after")
    def check_source(self) -> StatisticsConfig:
        if bool(self.observables) == bool(self.channels):
            raise ValueError(
                "specify delayed field observables or sampled channel names, "
                "not both and not neither"
            )
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("duplicate channel names")
        if any(not name.strip() for name in self.channels):
            raise ValueError("channel names must not be blank")
        if any(not name.strip() for name in self.observables):
            raise ValueError("observable names must not be blank")
        empty = [name for name, terms in self.observables.items() if not terms]
        if empty:
            raise ValueError(
                f"observable channel(s) {empty!r} carry no term; a channel "
                "without a term would publish a zero column"
            )
        return self


def block_boundaries(n_samples: int, blocks: int) -> np.ndarray:
    """Contiguous segment boundaries ``floor(k * S / K)`` of a valid sequence.

    Integer floor division: the boundaries are exact for any record length and
    an empty segment (``K`` larger than the valid sample count) is reported as
    two equal boundaries instead of being merged or refused.
    """
    total = int(n_samples)
    count = int(blocks)
    if count < 1:
        raise ValueError(f"time_blocks must be at least 1, got {blocks}")
    return np.array([(k * total) // count for k in range(count + 1)], dtype=COUNT_DTYPE)


def compensated_add(xp: Any, total: Any, error: Any, addition: Any) -> None:
    """Add ``addition`` to ``total`` with Neumaier compensation, in place."""
    updated = total + addition
    bigger = xp.abs(total) >= xp.abs(addition)
    error += xp.where(
        bigger, (total - updated) + addition, (addition - updated) + total
    )
    total[...] = updated


class StatisticsAccumulatorCore:
    """Cross-chunk sufficient statistics of one trajectory batch of one point.

    ``sums``/``block_sums`` are compensated float64 sums, ``counts`` and
    ``block_counts`` are 64-bit sample counts, and ``cov_mean``/``cov_scatter``
    carry the per-trajectory time covariance by the pairwise merge of §7.3: a
    chunk contributes ``S2`` around its own mean and the cross term
    ``d d^T n1 n2 / (n1 + n2)`` that the previous chunks missed. Averaging the
    in-chunk covariances instead would drop that cross term and understate the
    variance of a record with a drifting mean.

    The accumulators live where the samples live (``backend``), so folding a
    chunk costs no host round trip; only ``host_totals`` moves the small
    summaries to the host, once, at finalize.
    """

    __slots__ = (
        "n_traj",
        "n_channels",
        "blocks",
        "boundaries",
        "covariance",
        "counts",
        "sums",
        "sums_error",
        "block_sums",
        "block_sums_error",
        "block_counts",
        "cov_mean",
        "cov_scatter",
    )

    def __init__(
        self,
        *,
        n_traj: int,
        n_channels: int,
        blocks: int,
        boundaries: np.ndarray,
        covariance: bool,
        backend: Any,
        arrays: Any = None,
    ) -> None:
        self.n_traj = int(n_traj)
        self.n_channels = int(n_channels)
        self.blocks = int(blocks)
        self.boundaries = np.asarray(boundaries, dtype=COUNT_DTYPE)
        self.covariance = bool(covariance)
        if self.boundaries.shape[0] != self.blocks + 1:
            raise ValueError(
                f"{self.blocks} statistical blocks need {self.blocks + 1} "
                f"boundaries, got {self.boundaries.shape[0]}"
            )
        if arrays is not None:
            self.counts = arrays["counts"]
            self.block_counts = arrays["block_counts"]
            self.sums = arrays["sums"]
            self.sums_error = arrays["sums_error"]
            self.block_sums = arrays["block_sums"]
            self.block_sums_error = arrays["block_sums_error"]
            self.cov_mean = arrays.get("cov_mean")
            self.cov_scatter = arrays.get("cov_scatter")
            return
        self.counts = np.zeros((self.n_traj,), dtype=COUNT_DTYPE)
        self.block_counts = np.zeros((self.blocks,), dtype=COUNT_DTYPE)
        self.sums = backend.zeros(
            (self.n_traj, self.n_channels), dtype=ACCUMULATION_DTYPE
        )
        self.sums_error = backend.zeros(
            (self.n_traj, self.n_channels), dtype=ACCUMULATION_DTYPE
        )
        self.block_sums = backend.zeros(
            (self.blocks, self.n_traj, self.n_channels), dtype=ACCUMULATION_DTYPE
        )
        self.block_sums_error = backend.zeros(
            (self.blocks, self.n_traj, self.n_channels), dtype=ACCUMULATION_DTYPE
        )
        if self.covariance:
            self.cov_mean = backend.zeros(
                (self.n_traj, self.n_channels), dtype=ACCUMULATION_DTYPE
            )
            self.cov_scatter = backend.zeros(
                (self.n_traj, self.n_channels, self.n_channels),
                dtype=ACCUMULATION_DTYPE,
            )
        else:
            self.cov_mean = None
            self.cov_scatter = None

    def fold(self, values: Any, start: int, stop: int) -> None:
        """Fold one contiguous window of real samples into the statistics.

        ``values`` is a ``(n_traj, n_window, n_channels)`` real window whose
        first column is sample index ``start`` of the node's stream; the
        window spans ``[start, stop)``. Every statistical segment the window
        overlaps is accumulated separately with its own real sample count, so
        a chunk that crosses several segments is split instead of being
        attributed to one of them.
        """
        count = int(stop) - int(start)
        if count <= 0:
            return
        xp = get_xp(values)
        x = values.astype(ACCUMULATION_DTYPE, copy=False)
        if int(x.shape[0]) != self.n_traj:
            raise ValueError(
                f"statistics accumulators expect {self.n_traj} trajectories "
                f"but the window carries {int(x.shape[0])}"
            )
        if int(x.shape[2]) != self.n_channels:
            raise ValueError(
                f"statistics accumulators expect {self.n_channels} channels "
                f"but the window carries {int(x.shape[2])}"
            )
        sums = xp.sum(x, axis=1)
        compensated_add(xp, self.sums, self.sums_error, sums)
        if self.covariance:
            self._merge_covariance(xp, x, sums, count)
        for block in range(self.blocks):
            segment_start = int(self.boundaries[block])
            segment_stop = int(self.boundaries[block + 1])
            overlap = min(int(stop), segment_stop) - max(int(start), segment_start)
            if overlap <= 0:
                continue
            first = max(int(start), segment_start) - int(start)
            last = min(int(stop), segment_stop) - int(start)
            part = (
                sums
                if (first == 0 and last == count)
                else xp.sum(x[:, first:last, :], axis=1)
            )
            compensated_add(
                xp, self.block_sums[block], self.block_sums_error[block], part
            )
            self.block_counts[block] += overlap
        self.counts += count

    def _merge_covariance(self, xp: Any, x: Any, sums: Any, count: int) -> None:
        """Merge one window's scatter into the per-trajectory covariance.

        ``n = n1 + n2``, ``d = m2 - m1``, ``m = m1 + d n2 / n`` and
        ``S = S1 + S2 + d d^T n1 n2 / n`` (§7.3). An empty previous slice has
        ``n1 = 0``, so its cross term vanishes and the mean is simply ``m2``.
        """
        assert self.cov_mean is not None and self.cov_scatter is not None
        mean = sums / float(count)
        centered = x - mean[:, None, :]
        scatter = xp.einsum("rti,rtj->rij", centered, centered)
        n1 = xp.asarray(self.counts, dtype=ACCUMULATION_DTYPE)
        total = n1 + float(count)
        delta = mean - self.cov_mean
        weight = n1 * float(count) / total
        self.cov_scatter += scatter + weight[:, None, None] * (
            delta[:, :, None] * delta[:, None, :]
        )
        self.cov_mean += delta * (float(count) / total)[:, None]

    def host_totals(self) -> dict[str, Any]:
        """Return the combined host totals of one batch.

        The compensated error term is added to its total exactly once here: the
        backend arrays never leave the device before this boundary.
        """
        return {
            "counts": np.array(self.counts, dtype=COUNT_DTYPE),
            "sums": np.asarray(
                convert_to_numpy(self.sums + self.sums_error),
                dtype=ACCUMULATION_DTYPE,
            ),
            "block_sums": np.asarray(
                convert_to_numpy(self.block_sums + self.block_sums_error),
                dtype=ACCUMULATION_DTYPE,
            ),
            "block_counts": np.array(self.block_counts, dtype=COUNT_DTYPE),
            "cov_scatter": (
                None
                if self.cov_scatter is None
                else np.asarray(
                    convert_to_numpy(self.cov_scatter), dtype=ACCUMULATION_DTYPE
                )
            ),
        }


def statistics_units(config: StatisticsConfig, incoming: str = "") -> str:
    """Resolve the physical unit of the reduced channels.

    On the ``channels`` path the incoming product's unit is authoritative: an
    explicit configuration value has to agree with it instead of silently
    relabelling the channels. On the ``observables`` path nothing upstream
    declares the unit, so the configured value (default ``"1"``) is used.
    """
    declared = config.units
    if config.observables:
        return str(declared) if declared else "1"
    if declared and incoming and str(declared) != str(incoming):
        raise ValueError(
            f"trajectory_statistics declares units {declared!r} but the "
            f"incoming sampled channels carry {incoming!r}; the unit of a "
            "reduced channel is its source's unit"
        )
    return str(declared) if declared else str(incoming)


def block_means(block_sums: Any, block_counts: Any) -> np.ndarray:
    """Divide every segment sum by that segment's own real sample count.

    ``block_sums`` has dims ``(block, trajectory, channel)``; the result has
    dims ``(trajectory, block, channel)``. A segment without a sample reports
    ``NaN``: it has no mean, and averaging it against a neighbouring segment of
    another length would silently reweight the record.
    """
    sums = np.asarray(block_sums, dtype=ACCUMULATION_DTYPE)
    counts = np.asarray(block_counts, dtype=COUNT_DTYPE).reshape(-1)
    if sums.ndim != 3 or sums.shape[0] != counts.size:
        raise ValueError(
            "per-segment sums must have dims (block, trajectory, channel) with "
            f"{counts.size} blocks, got shape {sums.shape}"
        )
    means = np.empty(
        (sums.shape[1], counts.size, sums.shape[2]), dtype=ACCUMULATION_DTYPE
    )
    for block, count in enumerate(counts):
        if int(count) > 0:
            means[:, block, :] = sums[block] / float(count)
        else:
            means[:, block, :] = np.nan
    return means


def build_statistics_product(
    *,
    label: str,
    t0: float,
    dt: float,
    block_counts: Any,
    block_mean: Any,
    total_sum: Any,
    time_covariance: Any,
    channel_names: tuple[str, ...],
    units: str,
    definition: Mapping[str, Any],
    scan_size: int | None = None,
) -> dict[str, Dataset]:
    """Assemble the typed statistics product of one point's trajectories.

    ``block_mean`` has dims ``(trajectory, block, channel)`` and every segment
    was already divided by its own real count (:func:`block_means`).
    ``time_covariance`` is the already normalized per-trajectory covariance
    along time (its divisor is the valid sample count, ``ddof = 0``), so a
    merged trajectory batch is the plain concatenation of the batch rows. The
    ensemble covariance and the standard error treat the per-trajectory mean as
    one observation and use ``ddof = 1``; a single trajectory keeps ``NaN``
    instead of a fabricated zero.
    """
    counts = np.asarray(block_counts, dtype=COUNT_DTYPE).reshape(-1)
    total = np.asarray(total_sum, dtype=ACCUMULATION_DTYPE)
    if total.ndim != 2:
        raise ValueError(
            "per-trajectory sums must have dims (trajectory, channel), got "
            f"shape {total.shape}"
        )
    n_traj, n_channels = (int(extent) for extent in total.shape)
    if n_channels != len(channel_names):
        raise ValueError(
            f"{n_channels} channels were reduced but {len(channel_names)} "
            "channel names were configured"
        )
    means = np.asarray(block_mean, dtype=ACCUMULATION_DTYPE)
    if means.ndim != 3 or means.shape != (n_traj, counts.size, n_channels):
        raise ValueError(
            "per-segment means must have dims (trajectory, block, channel) "
            f"with {counts.size} blocks, got shape {means.shape}"
        )
    n_samples = int(counts.sum())
    if n_samples <= 0:
        raise ValueError(
            "trajectory_statistics reduced no sample at all; a statistic of an "
            "empty record is undefined"
        )
    mean = total / float(n_samples)
    if n_traj > 1:
        sem = np.std(mean, axis=0, ddof=1) / np.sqrt(float(n_traj))
    else:
        sem = np.full((n_channels,), np.nan, dtype=ACCUMULATION_DTYPE)
    payload: dict[str, Any] = {
        "per_trajectory_sum": total,
        "per_trajectory_mean": mean,
        "per_trajectory_integral": total * float(dt),
        "block_mean": means,
        "block_count": counts,
        "ensemble_mean": np.mean(mean, axis=0),
        "ensemble_sem": sem,
        "n_samples": np.int64(n_samples),
        "dt": np.float64(dt),
        "t0": np.float64(t0),
        "n_traj": np.int64(n_traj),
    }
    dims = dict(DIMS)
    if time_covariance is not None:
        covariance = np.asarray(time_covariance, dtype=ACCUMULATION_DTYPE)
        if covariance.shape != (n_traj, n_channels, n_channels):
            raise ValueError(
                "the per-trajectory time covariance must have shape "
                f"{(n_traj, n_channels, n_channels)}, got {covariance.shape}"
            )
        centered = mean - np.mean(mean, axis=0)
        payload["time_covariance"] = covariance
        payload["ensemble_covariance"] = (
            centered.T @ centered / float(n_traj - 1)
            if n_traj > 1
            else np.full((n_channels, n_channels), np.nan, dtype=ACCUMULATION_DTYPE)
        )
        dims.update(COV)
    leaves = stack_payload_leaves(label, payload, scan_size=scan_size)
    if leaves is None:  # pragma: no cover - the payload always has leaves
        raise ValueError("trajectory_statistics produced no numeric leaf")
    units_of = {
        "per_trajectory_sum": units,
        "per_trajectory_mean": units,
        "per_trajectory_integral": f"{units}*time",
        "block_mean": units,
        "ensemble_mean": units,
        "ensemble_sem": units,
        "dt": "time",
        "t0": "time",
        "time_covariance": f"{units}^2",
        "ensemble_covariance": f"{units}^2",
    }
    product = assemble_typed_product(
        label,
        leaves,
        scan_size=scan_size,
        kind=DataKind.STATISTICS,
        declared_dims=dims,
        axis_specs={
            "channel": TypedAxisSpec("channel", AxisRole.COMPONENT),
            "channel_2": TypedAxisSpec("channel_2", AxisRole.COMPONENT),
            "trajectory": TypedAxisSpec("trajectory", AxisRole.REALIZATION),
            "block": TypedAxisSpec("block", AxisRole.COMPONENT),
        },
        quantities={"per_trajectory_sum": "trajectory_statistics"},
        variable_units=units_of,
        uncertainties=[
            UncertaintySchema(
                target="ensemble_mean",
                kind="sem",
                sampling_basis="trajectory",
                covariance="real",
                scope="sampling",
                data_variable="ensemble_sem",
            )
        ],
        sampling_bases=[
            SamplingBasisSchema(name="trajectory", source_axis="trajectory")
        ],
        attributes={
            "channel_names": list(channel_names),
            "channel_units": [units for _ in channel_names],
            "definition": dict(definition),
            "integral": "sample sum times the actual sample interval; no "
            "trapezoidal endpoint weight",
            "segment_boundaries": "floor(k * n_samples / time_blocks)",
            "time_ddof": 0,
            "ensemble_ddof": 1,
            "accumulation_dtype": "float64",
            "sample_count_dtype": "int64",
            "units": units,
            "graph_ready": True,
        },
        owner=label,
    )
    if product is None:
        raise ValueError("trajectory_statistics produced no typed product")
    return {label: product}


def _declaration(config: StatisticsConfig) -> TimeStreamingDeclaration:
    """Time-streaming declaration of one statistics instance.

    The reduction segments the *whole* valid sequence, so it needs the final
    record length: ``requires_known_length`` and a declared refusal of early
    termination. A record whose length is not known in advance — an observer
    that may stop the batch, a stream that ends before its planned length —
    cannot be segmented by the planned boundaries and is refused instead of
    being published with wrong segments.

    The state is counted array by array from
    :class:`StatisticsAccumulatorCore`, with ``A`` channels, ``K`` statistical
    segments and ``G`` the accumulation float64 itemsize:

    ``backend`` (where the samples live, the device of a CuPy job)
        the channel sum and its Neumaier partner ``2*T*A*G``, the per-segment
        sums and their partners ``2*K*T*A*G``, and with ``covariance`` the
        running mean ``T*A*G`` and the scatter matrix ``T*A*A*G`` — per
        trajectory ``16*A*(1 + K)`` plus ``8*A*(1 + A)`` with covariance.
    ``host``
        the per-trajectory sample count ``8`` (``numpy`` int64), the
        per-segment counts ``8*K`` and the segment boundaries ``8*(K + 1)`` of
        the point.
    """
    channels = len(config.observables or config.channels)
    lag = max_multitime_lag(config.observables) if config.observables else 0
    blocks = int(config.time_blocks)
    covariance = bool(config.covariance)
    count_itemsize = int(np.dtype(COUNT_DTYPE).itemsize)
    per_trajectory = 2 * PRODUCT_ITEMSIZE * channels * (1 + blocks) + (
        (channels + channels * channels) * PRODUCT_ITEMSIZE if covariance else 0
    )
    host_per_trajectory = count_itemsize
    host_per_point = count_itemsize * (2 * blocks + 1)
    return TimeStreamingDeclaration(
        max_lookahead_samples=lag,
        real_channels=channels,
        statistical_blocks=blocks,
        retains_covariance=covariance,
        state_bytes_per_trajectory=int(per_trajectory),
        state_bytes_per_point=0,
        host_state_bytes_per_trajectory=int(host_per_trajectory),
        host_state_bytes_per_point=int(host_per_point),
        sampling_stride=None,
        supports_early_termination=False,
        requires_known_length=True,
    )


def _trajectory_reduction_spec(
    config: StatisticsConfig,
    schema: ReductionSchema,
    compiled: CompiledMultitime | None,
) -> ReductionSpec:
    """Describe one trajectory-statistics reduction against its resolved input.

    The description names the implementation the structure allows and the
    reason whenever it does not: a projection the template does not emit
    (``abs``/``angle``), a covariance whose pairwise mean/scatter merge the
    template does not carry, a sample dtype other than the one the generated
    code reads, or a channel selection the incoming stream cannot resolve. Both
    implementations accumulate into the same state arrays, so a fallback never
    changes a published number.
    """
    blocks = int(config.time_blocks)
    covariance = bool(config.covariance)
    dtype = str(schema.dtype)
    window = min(int(config.time_chunk_samples), max(0, int(schema.planned_samples)))
    reasons: list[str] = []
    if config.observables:
        assert compiled is not None
        names = tuple(config.observables)
        channels = len(names)
        lag = int(compiled.max_lag)
        parts = tuple(sorted({str(term.part) for term in _all_terms(compiled)}))
        products = tuple(
            tuple(
                (int(column), int(lag), bool(conjugate))
                for column, lag, conjugate in product.factors
            )
            for product in compiled.products
        )
        columns = tuple(int(column) for column in compiled.columns)
        modes = tuple(int(mode) for mode in compiled.modes)
        source = "trajectories"
        if dtype != "complex128":
            reasons.append(f"sample_dtype_not_complex128:{dtype}")
        unsupported = [part for part in parts if part not in ("real", "imag")]
        if unsupported:
            reasons.append(f"projection_not_generated:{','.join(unsupported)}")
        observable = ReductionObservable(
            kind="delayed_products",
            channels=channels,
            max_lag=lag,
            parts=parts,
            product_factors=products,
            channel_scales=tuple(
                tuple(float(term.scale) for term in channel.terms)
                for channel in compiled.channels
            ),
            channel_parts=tuple(
                tuple(str(term.part) for term in channel.terms)
                for channel in compiled.channels
            ),
            channel_products=tuple(
                tuple(int(term.product) for term in channel.terms)
                for channel in compiled.channels
            ),
            compiled=compiled,
            modes=modes,
        )
        template = "multitime"
    else:
        names = tuple(config.channels)
        channels = len(names)
        lag = 0
        source = "signal"
        labels = tuple(str(name) for name in schema.channel_names)
        if labels:
            position = {name: index for index, name in enumerate(labels)}
            missing = [name for name in names if name not in position]
            if missing:
                reasons.append(f"channel_names_not_in_input:{missing}")
                columns = tuple(range(min(channels, len(labels))))
            else:
                columns = tuple(position[name] for name in names)
            modes = tuple(int(mode) for mode in schema.modes)
        elif len(names) == len(schema.modes):
            columns = tuple(range(len(names)))
            modes = tuple(int(mode) for mode in schema.modes)
        else:
            reasons.append(
                f"channel_names_unresolved:{len(names)}:"
                f"{len(schema.modes)}"
            )
            columns = tuple(range(len(names)))
            modes = tuple(int(mode) for mode in schema.modes)
        if dtype not in ("float64", "float32"):
            reasons.append(f"channel_dtype_not_real:{dtype}")
        observable = ReductionObservable(
            kind="none",
            channels=channels,
            max_lag=0,
            parts=(),
            modes=modes,
        )
        template = "channels"
    if channels < 1:
        reasons.append("no_reduced_channel")
    if covariance:
        reasons.append("covariance_pairwise_merge_not_generated")
    reason = reasons[0] if reasons else ""
    implementation = GENERIC_IMPLEMENTATION if reason else FUSED_IMPLEMENTATION
    groups = channel_groups(channels) if channels >= 1 else ()
    code_key: tuple[Any, ...] = ()
    if not reason:
        if template == "multitime":
            assert compiled is not None
            code_key = (
                "multitime",
                tuple(
                    multitime_code_key(compiled=compiled, group=group, dtype=dtype)
                    for group in groups
                ),
            )
        else:
            code_key = (
                "channels",
                tuple(
                    channels_code_key(columns=columns, group=group, dtype=dtype)
                    for group in groups
                ),
            )
    # The generic fold materializes the real anchor window, one complex array
    # per distinct delayed product of the compiled request (all of them alive
    # until every channel is projected) and the covariance temporaries; the
    # generated kernel reduces straight from the complex samples and needs no
    # device scratch. The reference figure uses the same rule the node bill
    # does, at the planning schema's trajectory count and window.
    product_arrays = max(1, len(compiled.products) if compiled is not None else 0)
    generic_scratch = int(schema.n_traj) * (
        window * max(channels, 1) * 8
        + window * product_arrays * 2 * PRODUCT_ITEMSIZE
        + max(channels, 1) ** 2 * PRODUCT_ITEMSIZE * (4 if covariance else 1)
    )
    state_layout = (
        "counts",
        "sums",
        "sums_error",
        "block_counts",
        "block_sums",
        "block_sums_error",
    ) + (("cov_mean", "cov_scatter") if covariance else ())
    return ReductionSpec(
        label=schema.label,
        schema=REDUCTION_SPEC_SCHEMA,
        input=ReductionInput(
            source=source,
            modes=modes,
            columns=columns,
            dtype=dtype,
            valid_length=int(schema.planned_samples),
            window_samples=window,
            sample_dt=float(schema.dt),
            sampling_stride=None,
            history_samples=int(schema.history_samples),
            lookahead_samples=lag,
            channel_names=names,
            units=tuple(str(unit) for unit in schema.units),
        ),
        observable=observable,
        accumulation=ReductionAccumulation(
            per_trajectory_sum=True,
            segments=blocks,
            segment_rule="floor(k * S / K) over the anchor grid",
            counts=True,
            correlation_pairs=False,
            accumulation_dtype="float64",
            needs_covariance=covariance,
            covariance_merge=(
                "pairwise_mean_scatter" if covariance else "none"
            ),
            compensation="neumaier",
            companion_terms=True,
        ),
        scope=ReductionScope(
            anchor_rule="identity" if lag == 0 else "sample_minus_lag",
            anchor_lag=lag,
            trailing_samples=lag,
            segments=blocks,
            boundary_rule="floor(k * S / K) over the planned anchor grid",
            history_samples=int(schema.history_samples),
            empty_window="no_op",
            tail_block="own_count",
        ),
        execution=ReductionExecution(
            implementation=implementation,
            fallback_reason=reason,
            template_version=TEMPLATE_VERSION,
            code_key=code_key,
            channel_groups=groups,
            state_layout=state_layout,
            workspace_bytes=generic_scratch if reason else 0,
            protocol_version=PROTOCOL_VERSION,
            channel_group_limit=CHANNEL_GROUP_LIMIT,
        ),
        facts={
            "template": template,
            # The description carries the *rule* and its parameters, never the
            # final byte count of a node: the node's own batch size and
            # delivery capacity decide that, and only its resolved
            # AnalyserWorkspaceRequest knows them (M10a P1-1).
            "generic_workspace_rule": {
                "rule": (
                    "n_traj * (chunk * channels * real_itemsize "
                    "+ chunk * products * 2 * 8 "
                    "+ channels^2 * 8 * (4 if covariance else 1)) "
                    "with chunk = min(time_chunk_samples, delivery_samples) "
                    "and products = the distinct complex products of the "
                    "compiled request"
                ),
                "window_samples": int(window),
                "channels": int(max(channels, 1)),
                "products": int(product_arrays),
                "covariance": bool(covariance),
                "reference_n_traj": int(schema.n_traj),
                "reference_bytes": generic_scratch,
            },
            "fused_scratch_bytes": 0,
            "workspace_billed_by": "analyser.workspace",
            "batched_delivery": template == "multitime",
            "workspace_items": (
                {
                    "name": "statistics.declared_trajectory_state",
                    "location": "backend",
                    "stage": "chunk_analysis",
                    "bytes_per_trajectory": int(
                        2 * PRODUCT_ITEMSIZE * channels * (1 + blocks)
                        + (
                            (channels + channels * channels) * PRODUCT_ITEMSIZE
                            if covariance
                            else 0
                        )
                    ),
                    "per_point": True,
                    "note": "channel sums, per-segment sums and their Neumaier "
                    "partners (plus the covariance mean/scatter when enabled)",
                },
                {
                    "name": "statistics.declared_trajectory_counters",
                    "location": "host",
                    "stage": "batch_finalize",
                    "bytes_per_trajectory": int(
                        np.dtype(COUNT_DTYPE).itemsize
                    ),
                    "per_point": True,
                    "note": "per-trajectory anchor count (int64)",
                },
                {
                    "name": "statistics.declared_point_counters",
                    "location": "host",
                    "stage": "batch_finalize",
                    "bytes_per_point": int(
                        np.dtype(COUNT_DTYPE).itemsize * (2 * blocks + 1)
                    ),
                    "per_point": True,
                    "note": "segment counts and boundaries (int64)",
                },
                {
                    "name": "reduction.selected_scratch",
                    "location": "backend",
                    "stage": "chunk_analysis",
                    "bytes_per_point": 0 if not reason else generic_scratch,
                    "per_point": True,
                    "note": "generated kernel has no device scratch; the generic "
                    "fold materializes the anchor window and covariance "
                    "temporaries",
                },
            ),
        },
    )


def _all_terms(compiled: CompiledMultitime) -> tuple[Any, ...]:
    """Return every compiled term of a multi-time request, in channel order."""
    return tuple(term for channel in compiled.channels for term in channel.terms)


class TrajectoryStatisticsAnalyser(Analyser):
    """Time, segment and ensemble statistics of real sampled channels."""

    name: ClassVar[str] = "trajectory_statistics"
    description: ClassVar[str] = (
        "Per-trajectory, per-segment and ensemble statistics of sampled channels"
    )
    config_schema: ClassVar[type[StatisticsConfig]] = StatisticsConfig

    def execution_capabilities(self) -> AnalyserExecutionCapabilities:
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=_declaration(cast(StatisticsConfig, self.config)),
        )

    def time_consumer(self) -> Any:
        """Return the time-reduction consumer that complements the declaration."""
        from .trajectory_statistics_stream import TrajectoryStatisticsTimeConsumer

        return TrajectoryStatisticsTimeConsumer(self)

    def workspace(self, request: AnalyserWorkspaceRequest) -> AnalyserWorkspaceEstimate:
        """Estimate the block workspace, the persistent product and finalize.

        The folded window of one invocation is bounded by the delivery capacity
        (``request.delivery_samples``) and ``time_chunk_samples``, so it does
        not grow with the record length. The persistent product of one point is
        counted leaf by leaf against what :func:`build_statistics_product`
        publishes, at float64 (the streaming accumulators publish float64
        whatever precision the integrator runs in):

        ``per_trajectory_sum``, ``per_trajectory_mean``,
        ``per_trajectory_integral``
            three ``(trajectory, channel)`` arrays — the mean and the integral
            are published next to the sum, not derived on demand;
        ``block_mean``
            the ``(trajectory, block, channel)`` per-segment means;
        ``time_covariance`` / ``ensemble_covariance``
            the ``(trajectory, channel, channel)`` per-trajectory covariance
            and the ``(channel, channel)`` ensemble covariance, with
            ``covariance`` on;
        ``block_count``, ``ensemble_mean``, ``ensemble_sem`` and the four
            scalars ``n_samples``, ``dt``, ``t0``, ``n_traj``.

        Concatenation, the ensemble summary of a full ensemble and the batch
        fragments an accumulator holds until its point finalizes are the
        finalize region of one point and are never multiplied by the scan size.
        """
        config = cast(StatisticsConfig, self.config)
        channels = len(config.observables or config.channels)
        blocks = int(config.time_blocks)
        covariance = bool(config.covariance)
        total_n_traj = int(request.total_n_traj or request.n_traj)
        batch_count = max(1, -(-total_n_traj // max(1, int(request.n_traj))))
        chunk = min(int(config.time_chunk_samples), int(request.delivery_samples))
        # The generic fold materialises the real anchor window and, per
        # distinct complex product of the compiled request, one complex product
        # array: ``evaluate_multitime`` keeps every product alive until all
        # channels are projected, so one output channel built from sixteen
        # different factor lists holds sixteen complex arrays, not one. The
        # count comes from the request's own factors, not from the number of
        # published channels. The covariance temporaries stay as they were.
        products = max(1, distinct_product_count(config.observables))
        invocation = int(request.n_traj) * (
            chunk * channels * int(request.real_itemsize)
            + chunk * products * 2 * PRODUCT_ITEMSIZE
            + channels * channels * PRODUCT_ITEMSIZE * (4 if covariance else 1)
        )
        if request.reduction is not None:
            facts = request.reduction.get("facts", {})
            execution = request.reduction.get("execution", {})
            implementation = str(
                execution.get("implementation", GENERIC_IMPLEMENTATION)
            )
            # Only the generated kernel replaces the fold formula, and it
            # replaces it by zero device scratch. Every other implementation
            # materialises a folded window and keeps the formula above, which
            # is computed from this request's own trajectory batch and delivery
            # capacity; the description carries the rule, not the node's bill.
            fused_selected = implementation not in ("", GENERIC_IMPLEMENTATION)
            if fused_selected and request.backend_name == "cupy":
                invocation = max(0, int(facts.get("fused_scratch_bytes", 0)))
        count_itemsize = int(np.dtype(COUNT_DTYPE).itemsize)
        # One (trajectory, channel) array of the published float64 payload.
        trajectory_payload = total_n_traj * channels * PRODUCT_ITEMSIZE
        block_payload = blocks * total_n_traj * channels * PRODUCT_ITEMSIZE
        covariance_payload = (
            total_n_traj * channels * channels * PRODUCT_ITEMSIZE if covariance else 0
        )
        summary_payload = (
            blocks * count_itemsize
            + 2 * channels * PRODUCT_ITEMSIZE
            + 4 * PRODUCT_ITEMSIZE
            + (channels * channels * PRODUCT_ITEMSIZE if covariance else 0)
        )
        product_host_bytes = (
            3 * trajectory_payload
            + block_payload
            + covariance_payload
            + summary_payload
        )
        finalize_host_bytes = (
            2 * trajectory_payload
            + covariance_payload
            + batch_count * (block_payload + summary_payload)
        )
        retained = product_host_bytes + finalize_host_bytes
        if request.backend_name == "cupy":
            return AnalyserWorkspaceEstimate(
                device_bytes=invocation,
                retained_host_bytes=retained,
                product_host_bytes=product_host_bytes,
                finalize_host_bytes=finalize_host_bytes,
            )
        return AnalyserWorkspaceEstimate(
            host_bytes=invocation,
            retained_host_bytes=retained,
            product_host_bytes=product_host_bytes,
            finalize_host_bytes=finalize_host_bytes,
        )

    def config_of(self) -> StatisticsConfig:
        """Return this instance's typed configuration."""
        return cast(StatisticsConfig, self.config)

    def reduction_spec(self, schema: Any) -> ReductionSpec:
        """Describe the reduction of one resolved node input (SDE V1.1 §4.1).

        The delayed-product channels are described from the resolved
        :class:`~qphase_sde.numerics.multitime.CompiledMultitime` — the single
        source of every multi-time expression — and the channel path from the
        resolved channel labels. Read-only: nothing is allocated or compiled.
        """
        config = self.config_of()
        resolved = ReductionSchema.from_schema(schema)
        compiled = (
            self.compile_for(resolved.modes) if config.observables else None
        )
        return _trajectory_reduction_spec(config, resolved, compiled)

    def input_requirements(self) -> list[ProductRequirement]:
        if self.config_of().observables:
            return [trajectory_requirement()]
        return [
            ProductRequirement(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity=SDEQuantity.SAMPLED_OBSERVABLE.value,
                value_domain="real",
                required_fields=["value", "valid_length"],
                accepted_axes=["scan", "trajectory", "time", "channel"],
            )
        ]

    def output_specs(self, *, label: str) -> tuple[ProductDeclaration, ...]:
        fields = list(DIMS) + (list(COV) if self.config_of().covariance else [])
        return (
            ProductDeclaration(
                name=label,
                kind=DataKind.STATISTICS,
                quantity="trajectory_statistics",
                fields=fields,
            ),
        )

    def create_result_accumulator(self) -> StatisticsResultAccumulator:
        return StatisticsResultAccumulator(self)

    def channel_names(self) -> tuple[str, ...]:
        """Channel labels of the reduced stream, in configuration order."""
        config = cast(StatisticsConfig, self.config)
        return tuple(config.observables or config.channels)

    def compile_for(self, stream_modes: Any) -> Any:
        """Compile the delayed-product request against a stream's labels."""
        config = cast(StatisticsConfig, self.config)
        return compile_multitime(config.observables, stream_modes=stream_modes)

    def execute(
        self,
        inputs: Mapping[str, Dataset],
        *,
        backend: BackendBase,
        label: str,
        metadata: Mapping[str, Any] | None = None,
        context: Any | None = None,
    ) -> Mapping[str, Dataset]:
        config = cast(StatisticsConfig, self.config)
        requirement = "trajectories" if config.observables else "signal"
        source = inputs.get(requirement)
        if source is None:
            raise TypeError(
                f"trajectory_statistics requires a {requirement!r} input product"
            )
        names = self.channel_names()

        def compute(point: Dataset) -> Mapping[str, Dataset]:
            if config.observables:
                modes = sorted(
                    {
                        int(factor.mode)
                        for terms in config.observables.values()
                        for term in terms
                        for factor in term.factors
                    }
                )
                compiled = compile_multitime(
                    config.observables,
                    stream_modes=recorded_mode_labels(point),
                )
                signal = read_sampled_signal(point, variable="alpha", channels=modes)
                values_source = signal.array
                lag = compiled.max_lag
                t0 = signal.t0
                dt = signal.dt
                units = statistics_units(config)
            else:
                signal = read_sampled_signal(
                    point, variable="value", channels=config.channels
                )
                compiled = None
                lag = 0
                values_source = signal.array[:, :, list(signal.columns)]
                t0 = signal.t0
                dt = signal.dt
                units = statistics_units(config, signal.variable_units)
            n_samples = int(values_source.shape[1]) - lag
            if n_samples <= 0:
                raise ValueError(
                    f"trajectory_statistics needs at least one anchor but the "
                    f"record holds {int(values_source.shape[1])} samples and "
                    f"the maximum lag is {lag}"
                )
            boundaries = block_boundaries(n_samples, config.time_blocks)
            core = StatisticsAccumulatorCore(
                n_traj=int(values_source.shape[0]),
                n_channels=len(names),
                blocks=int(config.time_blocks),
                boundaries=boundaries,
                covariance=bool(config.covariance),
                backend=backend,
            )
            for start in range(0, n_samples, int(config.time_chunk_samples)):
                check_execution_cancelled(context)
                stop = min(n_samples, start + int(config.time_chunk_samples))
                window = values_source[:, start : stop + lag, :]
                values = (
                    evaluate_multitime(compiled, window)
                    if compiled is not None
                    else window
                )
                core.fold(values, start, stop)
            totals = core.host_totals()
            return build_statistics_product(
                label=label,
                t0=t0,
                dt=dt,
                block_counts=totals["block_counts"],
                block_mean=block_means(totals["block_sums"], totals["block_counts"]),
                total_sum=totals["sums"],
                time_covariance=(
                    None
                    if totals["cov_scatter"] is None
                    else totals["cov_scatter"] / float(n_samples)
                ),
                channel_names=names,
                units=units,
                definition={
                    **config.model_dump(mode="json"),
                    "source": requirement,
                    "source_product": requirement_source(metadata, requirement) or "",
                },
            )

        return map_trajectory_product(source, compute, context=context)


class StatisticsResultAccumulator:
    """Keep per-trajectory summaries only and recompute ensemble moments.

    Trajectory batches are merged by appending their per-trajectory rows in the
    order the batches delivered them, which is the global trajectory order. The
    ensemble moments (``ensemble_mean``, ``ensemble_sem``,
    ``ensemble_covariance``) are recomputed on the complete set at the end:
    averaging per-batch standard errors or covariances would understate them,
    and a nonlinear ratio of batch summaries is not the ratio of the merged
    summary.
    """

    def __init__(self, analyser: TrajectoryStatisticsAnalyser) -> None:
        self.analyser = analyser
        self.rows: list[tuple[Any, ...]] = []
        self.units: str = ""

    def consume_product(self, product: Dataset) -> None:
        """Fold one finalized batch product into the accumulator."""
        names = self.analyser.channel_names()
        if tuple(product.attributes.get("channel_names", ())) != names:
            raise ValueError(
                "trajectory_statistics channel order mismatch: expected "
                f"{list(names)}, got {product.attributes.get('channel_names')}"
            )
        units = str(product.attributes.get("units", ""))
        if self.rows and units != self.units:
            raise ValueError(
                f"trajectory_statistics batches disagree on units: {self.units!r} "
                f"and {units!r}"
            )
        self.units = units

        def get(name: str) -> np.ndarray:
            return np.asarray(product.handle(name).materialize())

        self.add(
            (
                float(get("t0")),
                float(get("dt")),
                get("block_count"),
                get("per_trajectory_sum"),
                get("block_mean"),
                (
                    get("time_covariance")
                    if self.analyser.config_of().covariance
                    else None
                ),
            )
        )

    def add(self, row: tuple[Any, ...]) -> None:
        """Append one batch row after checking the shared time grid."""
        if self.rows and not all(
            np.array_equal(first, second)
            for first, second in zip(self.rows[0][:3], row[:3], strict=True)
        ):
            raise ValueError(
                "trajectory_statistics batches report different time grids "
                f"(t0, dt, block_count) {self.rows[0][:3]} and {row[:3]}"
            )
        self.rows.append(row)

    def merge(self, other: StatisticsResultAccumulator) -> None:
        """Append every batch row of another accumulator, in order."""
        for row in other.rows:
            self.add(row)

    def checkpoint(self) -> dict[str, Any]:
        """Serialize the per-batch rows of the accumulator."""
        return {"rows": list(self.rows), "units": self.units}

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore rows from a :meth:`checkpoint` payload."""
        self.units = str(checkpoint.get("units", ""))
        for row in checkpoint["rows"]:
            self.add(tuple(row))

    def finalize_product(self, label: str) -> Mapping[str, Dataset]:
        """Recompute the ensemble statistics of the complete trajectory set."""
        if not self.rows:
            raise ValueError(
                "trajectory_statistics has no batch to finalize; an empty "
                "ensemble has no statistic"
            )

        def concatenate(index: int) -> np.ndarray:
            parts = [row[index] for row in self.rows if row[index] is not None]
            return np.concatenate(parts, axis=0)

        config = cast(StatisticsConfig, self.analyser.config)
        counts = np.asarray(self.rows[0][2], dtype=COUNT_DTYPE)
        return build_statistics_product(
            label=label,
            t0=float(self.rows[0][0]),
            dt=float(self.rows[0][1]),
            block_counts=counts,
            # Every batch reports the same per-segment counts, so the merged
            # per-trajectory segment means are exactly the concatenation of the
            # batch rows along the global trajectory axis.
            block_mean=concatenate(4),
            total_sum=concatenate(3),
            time_covariance=concatenate(5) if config.covariance else None,
            channel_names=self.analyser.channel_names(),
            units=self.units or statistics_units(config),
            definition={
                **config.model_dump(mode="json"),
                "reducer": "per-trajectory rows merged by global trajectory "
                "order; ensemble moments recomputed on the complete set",
            },
        )
