"""Delayed field-product observables as a typed sampled time series.

The ``multitime_observable`` transform evaluates the shared delayed-product
mathematics of :mod:`qphase_sde.numerics.multitime` over complex field
trajectories and publishes the result as the ``sampled_observable`` time-series
product, or streams it chunk by chunk to its successors.

Anchor grid (§5.2): every channel of one instance shares one grid. With ``S``
valid samples and a maximum lag ``L`` over **all** factors of **all** terms of
**all** channels, anchor ``n`` runs over ``0 .. S - L - 1`` and reads the
samples ``n .. n + L``. The trailing ``L`` samples of a record therefore form
no anchor, which the time-streaming declaration states as
``anchor_lag_samples=L`` so the planner propagates ``S - L`` anchors to the
successors. A left sample product and its forward difference stay aligned by
construction.

Time streaming: the transform is block-local. It keeps no sample of its own —
the runtime owns the bounded history window (``L + 1`` samples, M3d), hands it
to the transform with every chunk and the transform emits the anchors that
just became complete. ``chunk_size < L``, empty chunks and a first chunk
without an anchor are all legal; a record shorter than ``L + 1`` emits no
anchor at all. The transform itself does not need the final record length, so
it declares ``supports_early_termination=True``; the reduction downstream does
(it segments by the whole record length).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, cast

import numpy as np
from pydantic import ConfigDict, Field, model_validator
from qphase.backend.base import BackendBase
from qphase.core.protocols import PluginConfigBase
from qphase.data import (
    AxisRole,
    AxisSchema,
    DataKind,
    Dataset,
    ProductDeclaration,
    ProductSchema,
    TimeSeriesDataset,
    VariableSchema,
)
from qphase.data.runtime import BackendArrayHandle, DictProductBacking, HostArrayHandle

from ..contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    AnalyserWorkspaceRequest,
    TimeStreamingDeclaration,
)
from ..contracts.quantities import SDEQuantity
from ..numerics.multitime import (
    CompiledMultitime,
    MultitimeTerm,
    compile_multitime,
    evaluate_multitime,
    max_multitime_lag,
    real_dtype_of,
)
from .base import (
    Analyser,
    check_execution_cancelled,
    map_trajectory_product,
    requirement_source,
    trajectory_requirement,
)
from .sampled_signal import read_sampled_signal, recorded_mode_labels

__all__ = ["MultitimeConfig", "MultitimeObservableAnalyser"]


class MultitimeConfig(PluginConfigBase):
    """Configuration of one delayed-product observable instance.

    ``observables`` maps a channel name to its non-empty term list; the channel
    names become the output channel labels and their order is the channel axis
    order. ``units`` is the physical unit of every channel of this instance
    (different units need separate instances). ``time_chunk_samples`` bounds
    the samples one materialized evaluation window may hold.
    """

    model_config = ConfigDict(extra="forbid")

    observables: dict[str, list[MultitimeTerm]] = Field(
        min_length=1,
        description="Named channels; each is a non-empty list of delayed "
        "products projected to a real value",
    )
    units: str = Field(
        "1",
        min_length=1,
        description="Physical unit shared by every channel of this instance",
    )
    time_chunk_samples: int = Field(
        8192,
        ge=1,
        description="Maximum anchors evaluated in one backend operation",
    )

    @model_validator(mode="after")
    def validate_channels(self) -> MultitimeConfig:
        if any(not name.strip() for name in self.observables):
            raise ValueError("observable channel names must not be blank")
        empty = [name for name, terms in self.observables.items() if not terms]
        if empty:
            raise ValueError(
                f"observable channel(s) {empty!r} carry no term; a channel "
                "without a term would publish a zero column"
            )
        return self


def _declaration(
    config: MultitimeConfig, input_dtype: str | None
) -> TimeStreamingDeclaration:
    """Time-streaming declaration of one instance against an input dtype."""
    names = tuple(config.observables)
    lag = max_multitime_lag(config.observables)
    dtype = None if input_dtype is None else str(real_dtype_of(input_dtype))
    return TimeStreamingDeclaration(
        max_lookahead_samples=lag,
        real_channels=len(names),
        statistical_blocks=1,
        state_bytes_per_trajectory=0,
        state_bytes_per_point=64,
        supports_early_termination=True,
        requires_known_length=False,
        anchor_lag_samples=lag,
        output_dtype=dtype,
        output_modes=tuple(range(len(names))),
        channel_names=names,
        units=tuple(config.units for _ in names),
    )


class MultitimeObservableAnalyser(Analyser):
    """Real sampled observables composed from delayed field products."""

    name: ClassVar[str] = "multitime_observable"
    description: ClassVar[str] = (
        "Real projections of delayed products of complex field amplitudes"
    )
    config_schema: ClassVar[type[MultitimeConfig]] = MultitimeConfig

    def execution_capabilities(self) -> AnalyserExecutionCapabilities:
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=_declaration(
                cast(MultitimeConfig, self.config), input_dtype=None
            ),
        )

    def resolve_time_streaming(self, schema: Any) -> TimeStreamingDeclaration:
        """Resolve the declaration against the actual input stream schema.

        The anchor grid (``max_lag``), the channel count and the channel
        metadata come from the configuration; only the output dtype follows the
        stream's sample precision, so the final declaration is resolved once
        the input dtype is known.
        """
        from ..contracts.streaming import TimeConsumerContractError

        config = cast(MultitimeConfig, self.config)
        try:
            real_dtype_of(schema.dtype)
        except TypeError as error:
            raise TimeConsumerContractError(
                f"multitime_observable needs complex field amplitudes but the "
                f"input stream carries {schema.dtype}: {error}"
            ) from error
        return _declaration(config, input_dtype=schema.dtype)

    def time_consumer(self) -> Any:
        """Return the block-local transform consumer of the declaration."""
        from .multitime_stream import MultitimeTimeConsumer

        return MultitimeTimeConsumer(self)

    def workspace(self, request: AnalyserWorkspaceRequest) -> AnalyserWorkspaceEstimate:
        """Estimate the block-local workspace; a streamed transform keeps none.

        The invocation peak is bounded by the samples of *one* delivery
        (``request.delivery_samples``): the owned window the transform builds
        from the borrowed history and the chunk, the distinct delayed products
        it evaluates and the real output block. Nothing here grows with the
        record length once the delivery capacity is reached.

        A *published* full time series is billed by its whole effective length
        and only when it really exists: on a time-streamed plan the transform's
        output is delivered chunk by chunk to its successors and never
        materialized, so no record-sized array is billed. On the materialized
        reference path the output product carries one value per anchor of the
        whole record and is billed as the persistent per-point product.

        The runtime-owned history window is *not* billed here: the budget
        accounts it separately per retaining consumer (M3d).
        """
        config = cast(MultitimeConfig, self.config)
        n_channels = len(config.observables)
        lag = max_multitime_lag(config.observables)
        chunk = request.delivery_samples
        complex_itemsize = 2 * request.real_itemsize
        distinct = len(
            {
                tuple(
                    (int(factor.mode), int(factor.lag), bool(factor.conjugate))
                    for factor in term.factors
                )
                for terms in config.observables.values()
                for term in terms
            }
        )
        invocation = request.n_traj * (
            (chunk + lag) * request.n_channels * complex_itemsize
            + chunk * distinct * complex_itemsize
            + chunk * n_channels * request.real_itemsize
        )
        if request.time_streamed:
            product = 0
        else:
            product = request.n_traj * (
                request.saved_samples * n_channels * request.real_itemsize + 8
            )
        retained = product
        if request.backend_name == "cupy":
            return AnalyserWorkspaceEstimate(
                device_bytes=invocation + product,
                retained_host_bytes=retained,
                product_host_bytes=product,
            )
        return AnalyserWorkspaceEstimate(
            host_bytes=invocation + product,
            retained_host_bytes=retained,
            product_host_bytes=product,
        )

    def input_requirements(self) -> list[Any]:
        return [trajectory_requirement()]

    def output_specs(self, *, label: str) -> tuple[ProductDeclaration, ...]:
        return (
            ProductDeclaration(
                name=label,
                kind=DataKind.TIME_SERIES,
                quantity=SDEQuantity.SAMPLED_OBSERVABLE.value,
                fields=["value", "valid_length"],
            ),
        )

    def compile_for(self, stream_modes: Any) -> CompiledMultitime:
        """Compile this instance's request against a stream's channel labels."""
        config = cast(MultitimeConfig, self.config)
        return compile_multitime(config.observables, stream_modes=stream_modes)

    def channel_names(self) -> tuple[str, ...]:
        """Channel labels of the produced stream, in configuration order."""
        return tuple(cast(MultitimeConfig, self.config).observables)

    def execute(
        self,
        inputs: Mapping[str, Dataset],
        *,
        backend: BackendBase,
        label: str,
        metadata: Mapping[str, Any] | None = None,
        context: Any | None = None,
    ) -> Mapping[str, Dataset]:
        requirement = trajectory_requirement()
        source = inputs.get(requirement.name)
        if source is None:
            raise TypeError(
                f"multitime_observable requires a {requirement.name!r} input product"
            )
        config = cast(MultitimeConfig, self.config)
        names = tuple(config.observables)

        def compute(point: Dataset) -> Mapping[str, Dataset]:
            modes = sorted(
                {
                    int(factor.mode)
                    for terms in config.observables.values()
                    for term in terms
                    for factor in term.factors
                }
            )
            recorded = recorded_mode_labels(point)
            compiled = compile_multitime(config.observables, stream_modes=recorded)
            signal = read_sampled_signal(point, variable="alpha", channels=modes)
            x = signal.array
            lag = compiled.max_lag
            n_anchor = int(x.shape[1]) - lag
            if n_anchor <= 0:
                raise ValueError(
                    f"maximum delayed-product lag {lag} must be smaller than the "
                    f"valid record, which holds {int(x.shape[1])} samples"
                )
            real_dtype = real_dtype_of(x.dtype)
            values = backend.zeros(
                (int(x.shape[0]), n_anchor, len(names)), dtype=real_dtype
            )
            for start in range(0, n_anchor, config.time_chunk_samples):
                check_execution_cancelled(context)
                stop = min(n_anchor, start + config.time_chunk_samples)
                values[:, start:stop, :] = evaluate_multitime(
                    compiled, x[:, start : stop + lag, :]
                )
            return {
                label: _assemble(
                    point,
                    values,
                    n_anchor=n_anchor,
                    names=names,
                    units=config.units,
                    definition=config.model_dump(mode="json"),
                    label=label,
                    source_product=requirement_source(metadata, "trajectories") or "",
                )
            }

        return map_trajectory_product(source, compute, context=context)


def _assemble(
    point: Dataset,
    values: Any,
    *,
    n_anchor: int,
    names: tuple[str, ...],
    units: str,
    definition: Mapping[str, Any],
    label: str,
    source_product: str,
) -> TimeSeriesDataset:
    """Wrap one point's anchor values into the sampled-observable product."""
    axes = [
        point.axis("trajectory"),
        point.axis("time").model_copy(update={"size": n_anchor}),
        AxisSchema(name="channel", role=AxisRole.COMPONENT, size=len(names)),
    ]
    real_dtype = np.dtype(getattr(values, "dtype", "float64"))
    variable = VariableSchema(
        name="value",
        dtype=real_dtype.str,
        value_domain="real",
        dims=("trajectory", "time", "channel"),
        quantity=SDEQuantity.SAMPLED_OBSERVABLE.value,
        units=units,
    )
    valid = next(item for item in point.variables if item.name == "valid_length")
    schema = ProductSchema(
        kind=DataKind.TIME_SERIES,
        axes=axes,
        variables=[variable, valid],
        attributes={
            "measurement_kind": "delayed_field_product",
            "representation": "c_number",
            "channel_definition": "observable",
            "independent_realizations": "trajectory",
            "channel_names": list(names),
            "channel_units": [units for _ in names],
            "anchor_convention": (
                "anchor n reads the samples n .. n + L of the source record; "
                "valid_length counts the S - L anchors"
            ),
            "producer_analyser": label,
            "source_product": source_product,
            "definition": dict(definition),
        },
    )
    device = point.handle("alpha").device
    handle = (
        HostArrayHandle(values, variable, owner=label)
        if device == "cpu"
        else BackendArrayHandle(values, variable, owner=label, device=device)
    )
    lengths = HostArrayHandle(
        np.full(int(values.shape[0]), n_anchor, np.int64), valid, owner=label
    )
    return TimeSeriesDataset(
        schema,
        DictProductBacking({"value": handle, "valid_length": lengths}),
        provenance={"producer_analyser": label, "source_product": source_product},
    )
