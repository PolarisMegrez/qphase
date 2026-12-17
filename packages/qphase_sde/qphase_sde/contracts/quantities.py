"""qphase_sde: SDE Quantity Contracts (2.0)
---------------------------------------------------------
Freezes the public quantity identifiers and product schema templates of the
SDE resource package, plus the single canonical frequency-orientation
convention. These contracts are pure declarations: they must never import
concrete plugins, models or backend implementations.

Axis roles follow the core contract: ``scan`` is a *parameter* axis (it is
swept, not sampled), and statistical uncertainties always count over a
*realization* axis (``trajectory``) — never over the scan axis.

The frequency orientation convention is defined here and consumed by analyser
implementations.

Moment families are SDE-private: the core schema has no ``moment_family``
field, so the versioned :class:`SDEMomentFamilySchema` descriptor is embedded
into the product's ``attributes``. Only moments with a single explicit
``order`` index axis and fixed remaining dims are frozen; arbitrary
mixed-rank moment tensors are deliberately *not* claimed by this schema.

Public API
----------
SDEQuantity
    SDE-specific quantity identifiers (extending core spectral quantities).
FrequencyOrientation
    Canonical phase-signed orientation values.
SpectralProductOrientation
    Orientation values allowed on spectral products: the phase-signed values
    plus ``unsigned`` for one-sided spectra of real-valued signals.
DEFAULT_FREQUENCY_ORIENTATION
    Default orientation for 2.x products.
orientation_sign
    Sign converting phase velocity to reported frequency, with the guard that
    rejects ``unsigned`` for phase-signed consumers.
SDEMomentFamilySchema
    SDE-private, versioned moment family descriptor.
SPECTRUM_PRODUCT, ALLAN_PRODUCT, MOMENT_FAMILY_PRODUCT, SAMPLED_OBSERVABLE_PRODUCT,
TRAJECTORY_STATISTICS_PRODUCT
    Open product schema templates referenced by the resource manifest.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from qphase.data import (
    AxisRole,
    AxisSchema,
    DataKind,
    ProductSchema,
    SamplingBasisSchema,
    SpectralQuantity,
    UncertaintySchema,
    VariableConstraints,
    VariableSchema,
)

__all__ = [
    "ALLAN_PRODUCT",
    "DEFAULT_FREQUENCY_ORIENTATION",
    "MOMENT_FAMILY_PRODUCT",
    "SAMPLED_OBSERVABLE_PRODUCT",
    "SPECTRUM_PRODUCT",
    "TRAJECTORY_STATISTICS_PRODUCT",
    "FrequencyOrientation",
    "SDEMomentFamilySchema",
    "SDEQuantity",
    "SpectralProductOrientation",
    "SpectralQuantity",
    "orientation_sign",
]


#: Canonical phase-signed frequency orientation values. These describe how a
#: positive frequency relates to the time dependence of a *complex* field
#: phasor; they are meaningless for spectra of real-valued signals.
FrequencyOrientation = Literal["phase_decreasing", "phase_increasing"]

DEFAULT_FREQUENCY_ORIENTATION: FrequencyOrientation = "phase_decreasing"

#: Orientation values allowed on spectral *products*. One-sided spectra of
#: real-valued sampled signals carry ``unsigned``: their frequency axis is
#: non-negative by construction, a fact expressed by the ``one_sided``
#: sidedness attribute and the coordinate values — never by a phase sign.
#: Phase-specific consumers must keep using the phase-only
#: :data:`FrequencyOrientation` helpers and reject ``unsigned`` explicitly.
SpectralProductOrientation = Literal[
    "phase_decreasing", "phase_increasing", "unsigned"
]


def _require_phase_orientation(orientation: str) -> None:
    """Guard phase-signed helpers against implicit ``else`` interpretation."""
    if orientation not in {"phase_decreasing", "phase_increasing"}:
        raise ValueError(
            f"phase-signed frequency helper does not support orientation "
            f"{orientation!r}; one-sided real-signal spectra use 'unsigned' "
            "and carry no phase sign"
        )


def orientation_sign(orientation: FrequencyOrientation) -> float:
    """Return the sign converting phase velocity to reported frequency."""
    _require_phase_orientation(orientation)
    return -1.0 if orientation == "phase_decreasing" else 1.0


class SDEQuantity(str, Enum):
    """SDE-specific quantity identifiers for time-domain and statistics data.

    Spectral quantities reuse the core ``SpectralQuantity`` enumeration; this
    enum only adds identifiers the core contract deliberately does not own.
    """

    FIELD_AMPLITUDE = "field_amplitude"
    SAMPLED_OBSERVABLE = "sampled_observable"
    INTENSITY = "intensity"
    PHASE = "phase"
    ALLAN_VARIANCE = "allan_variance"
    MOMENTS = "moments"
    DISTRIBUTION = "distribution"
    FIRST_PASSAGE = "first_passage"
    PEAK_LOCATION = "peak_location"
    COHERENCE_FREQUENCY = "coherence_frequency"
    FIT_PARAMETERS = "fit_parameters"


class SDEMomentFamilySchema(BaseModel):
    """SDE-private descriptor of one moment family.

    Only moments with a single explicit ``order`` index axis are frozen: all
    orders share the remaining dims (e.g. ``moment[scan, order, channel]`` for
    per-channel occupation moments). ``orders`` lists the explicit positive
    integer order coordinates. Arbitrary mixed-rank moment tensors (where the
    tensor rank grows with the order) are *not* representable and must wait
    for a dedicated design with a real consumer.
    """

    model_config = ConfigDict(extra="forbid")

    family_id: str = Field(min_length=1)
    moment_kind: Literal["raw", "central", "cumulant", "factorial"]
    ordering: Literal["c_number", "normal", "symmetric"]
    order_axis: Literal["order"] = "order"
    orders: list[int] = Field(
        min_length=1,
        description="Explicit positive integer order coordinates.",
    )

    @field_validator("orders")
    @classmethod
    def _check_orders(cls, value: list[int]) -> list[int]:
        for order in value:
            if order <= 0:
                raise ValueError("moment orders must be positive integers")
        if len(set(value)) != len(value):
            raise ValueError("moment orders must be unique")
        return sorted(value)


#: Open (plan-time) schema of the SDE spectral product. Axis sizes close when
#: an estimator is planned against a concrete time grid. Uncertainties count
#: over the ``trajectory`` realization axis, never over ``scan``.
SPECTRUM_PRODUCT = ProductSchema(
    kind=DataKind.SPECTRAL,
    axes=[
        AxisSchema(name="scan", role=AxisRole.PARAMETER),
        AxisSchema(name="frequency", role=AxisRole.COORDINATE, units="inverse_time"),
        AxisSchema(name="channel", role=AxisRole.COMPONENT),
    ],
    sampling_bases=[SamplingBasisSchema(name="trajectory")],
    variables=[
        VariableSchema(
            name="amplitude",
            dtype="complex128",
            value_domain="complex",
            dims=("scan", "frequency", "channel"),
            quantity=SpectralQuantity.FOURIER_AMPLITUDE.value,
        ),
        VariableSchema(
            name="power",
            dtype="float64",
            value_domain="real",
            dims=("scan", "frequency", "channel"),
            quantity=SpectralQuantity.POWER_SPECTRAL_DENSITY.value,
            constraints=VariableConstraints(nonnegative=True),
        ),
    ],
    uncertainties=[
        UncertaintySchema(
            target="power",
            kind="sample_std",
            sampling_basis="trajectory",
            covariance="real",
            scope="sampling",
        )
    ],
    attributes={
        "frequency_units": "inverse_time",
        "orientation": DEFAULT_FREQUENCY_ORIENTATION,
        "sidedness": "one_sided",
        "normalization": "density",
        "window": "hann",
        "estimator": "periodogram",
    },
)

#: Open schema of the Allan variance product. The sampling uncertainty counts
#: over independent trajectories — the scan axis is a swept parameter and must
#: never be treated as an ensemble of independent samples. ``tau`` is an
#: averaging *time*, so its coordinate units are ``time`` (the concrete Allan
#: products already record this; the open template previously misdeclared
#: ``inverse_time``).
ALLAN_PRODUCT = ProductSchema(
    kind=DataKind.STATISTICS,
    axes=[
        AxisSchema(name="scan", role=AxisRole.PARAMETER),
        AxisSchema(name="tau", role=AxisRole.COORDINATE, units="time"),
        AxisSchema(name="channel", role=AxisRole.COMPONENT),
    ],
    sampling_bases=[SamplingBasisSchema(name="trajectory")],
    variables=[
        VariableSchema(
            name="allan_variance",
            dtype="float64",
            value_domain="real",
            dims=("scan", "tau", "channel"),
            quantity=SDEQuantity.ALLAN_VARIANCE.value,
            constraints=VariableConstraints(nonnegative=True),
        )
    ],
    uncertainties=[
        UncertaintySchema(
            target="allan_variance",
            kind="sample_std",
            sampling_basis="trajectory",
            covariance="real",
            scope="sampling",
        )
    ],
    attributes={"estimator": "non_overlapping_windows"},
)

#: Open schema of the sampled-observable time-series product: a real-valued
#: readout ``y(t)`` derived from the complex field trajectories by a typed
#: measurement (first implementation: Hermitian quadratic forms). The product
#: mirrors the source trajectory grid — same scan coordinates, trajectory
#: realization axis, time axis and per-trajectory ``valid_length`` — while the
#: channel axis indexes declared observable channels, never physical modes.
#:
#: The ``value`` variable keeps the source field's floating dtype
#: (``float32`` or ``float64``; the template declares the canonical wide one)
#: and carries the per-instance declared physical units, closed when a
#: transform instance is planned. Per-instance provenance — channel names,
#: mode labels, requested/used matrices, centers, reference matrices,
#: Hermitian residuals with their tolerance and the source product identity —
#: is completed by the producing transform at assembly time; only the
#: invariant attribute values are frozen here.
SAMPLED_OBSERVABLE_PRODUCT = ProductSchema(
    kind=DataKind.TIME_SERIES,
    axes=[
        AxisSchema(name="scan", role=AxisRole.PARAMETER),
        AxisSchema(name="trajectory", role=AxisRole.REALIZATION),
        AxisSchema(
            name="time",
            role=AxisRole.COORDINATE,
            coordinate="regular",
            units="time",
        ),
        AxisSchema(name="channel", role=AxisRole.COMPONENT),
    ],
    variables=[
        VariableSchema(
            name="value",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "time", "channel"),
            quantity=SDEQuantity.SAMPLED_OBSERVABLE.value,
        ),
        VariableSchema(
            name="valid_length",
            dtype="int64",
            value_domain="real",
            dims=("scan", "trajectory"),
            quantity="valid_length",
        ),
    ],
    attributes={
        "measurement_kind": "hermitian_quadratic",
        "representation": "c_number",
        "channel_definition": "observable",
        "independent_realizations": "trajectory",
    },
)

#: Default SDE moment family descriptor, embedded into the product attributes.
DEFAULT_MOMENT_FAMILY = SDEMomentFamilySchema(
    family_id="sde-channel-moments",
    moment_kind="raw",
    ordering="c_number",
    orders=[1, 2, 3, 4],
)

#: Open schema of a moment-family statistics product: per-channel moments with
#: one explicit ``order`` index axis. The SDE-private family descriptor travels
#: in ``attributes``; the core schema has no ``moment_family`` field.
MOMENT_FAMILY_PRODUCT = ProductSchema(
    kind=DataKind.STATISTICS,
    axes=[
        AxisSchema(name="scan", role=AxisRole.PARAMETER),
        AxisSchema(name="order", role=AxisRole.INDEX),
        AxisSchema(name="channel", role=AxisRole.COMPONENT),
    ],
    sampling_bases=[SamplingBasisSchema(name="trajectory")],
    variables=[
        VariableSchema(
            name="moment",
            dtype="complex128",
            value_domain="complex",
            dims=("scan", "order", "channel"),
            quantity=SDEQuantity.MOMENTS.value,
        )
    ],
    uncertainties=[
        UncertaintySchema(
            target="moment",
            kind="sample_std",
            sampling_basis="trajectory",
            covariance="real_imag",
            scope="sampling",
        )
    ],
    attributes={
        "moment_family": DEFAULT_MOMENT_FAMILY.model_dump(mode="json"),
    },
)

#: Open schema of the sampled-channel trajectory statistics product (§7.3):
#: per-trajectory sums, per-segment means with their real sample counts and the
#: ensemble moments of the per-trajectory means. The ``trajectory``,
#: ``block``, ``channel`` and ``channel_2`` axes are the explicit reduction
#: axes of one parameter point; a real scan prepends ``scan``. A single
#: trajectory keeps every ensemble uncertainty as ``NaN`` (``ddof = 1`` on one
#: observation is undefined), and the time covariance divides by the valid
#: sample count (``ddof = 0``).
TRAJECTORY_STATISTICS_PRODUCT = ProductSchema(
    kind=DataKind.STATISTICS,
    axes=[
        AxisSchema(name="scan", role=AxisRole.PARAMETER),
        AxisSchema(name="trajectory", role=AxisRole.REALIZATION),
        AxisSchema(name="block", role=AxisRole.COMPONENT),
        AxisSchema(name="channel", role=AxisRole.COMPONENT),
        AxisSchema(name="channel_2", role=AxisRole.COMPONENT),
    ],
    sampling_bases=[SamplingBasisSchema(name="trajectory")],
    variables=[
        VariableSchema(
            name="per_trajectory_sum",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="per_trajectory_mean",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="per_trajectory_integral",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="block_mean",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "block", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="ensemble_mean",
            dtype="float64",
            value_domain="real",
            dims=("scan", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="ensemble_sem",
            dtype="float64",
            value_domain="real",
            dims=("scan", "channel"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="time_covariance",
            dtype="float64",
            value_domain="real",
            dims=("scan", "trajectory", "channel", "channel_2"),
            quantity="trajectory_statistics",
        ),
        VariableSchema(
            name="ensemble_covariance",
            dtype="float64",
            value_domain="real",
            dims=("scan", "channel", "channel_2"),
            quantity="trajectory_statistics",
        ),
    ],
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
    attributes={
        "integral": "sample sum times the actual sample interval",
        "segment_boundaries": "floor(k * n_samples / time_blocks)",
        "time_ddof": 0,
        "ensemble_ddof": 1,
        "accumulation_dtype": "float64",
        "sample_count_dtype": "int64",
    },
)
