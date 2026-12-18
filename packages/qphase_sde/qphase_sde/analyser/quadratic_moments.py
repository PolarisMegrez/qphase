"""Moments of user-defined Hermitian quadratic observables."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import numpy as np
from pydantic import Field, model_validator
from qphase.backend.base import BackendBase
from qphase.backend.xputil import convert_to_numpy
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
from ..contracts.quantities import SDEMomentFamilySchema, SDEQuantity
from ..numerics.observable import (
    QuadraticObservableSpec,
    compile_quadratic_observables,
    evaluate_quadratic_observables,
    stage_quadratic_observables,
)
from ..products import TypedAxisSpec, assemble_typed_product, stack_payload_leaves
from .base import (
    Analyser,
    map_trajectory_product,
    select_mode_columns,
    trajectory_arrays,
    trajectory_requirement,
)

__all__ = [
    "QuadraticMomentAnalyser",
    "QuadraticMomentConfig",
    "QuadraticObservableSpec",
]

_QUADRATIC_MOMENT_FIELDS: tuple[str, ...] = (
    "modes",
    "matrices",
    "centers",
    "reference_matrices",
    "max_order",
    "n_traj",
    "n_samples",
    "t0",
    "dt",
    "observation_duration",
    "raw_moments",
    "raw_moment_sem",
    "central_moments",
    "cumulants",
    "cumulant_sem",
    "per_trajectory_raw_moments",
    "time_blocks.count",
    "time_blocks.start_index",
    "time_blocks.stop_index",
    "time_blocks.start_time",
    "time_blocks.stop_time",
    "time_blocks.raw_moments",
    "time_blocks.central_moments",
    "time_blocks.cumulants",
    "time_blocks.relative_mean_distance",
    "time_blocks.first_last_mean_distance",
    "uncertainty.available",
    "uncertainty.n_independent",
    "uncertainty.time_blocks_are_independent",
)


class QuadraticMomentConfig(PluginConfigBase):
    """Configuration for Hermitian quadratic-observable moments."""

    observables: dict[str, QuadraticObservableSpec] = Field(
        min_length=1,
        description="Named Hermitian quadratic observables",
    )
    modes: list[int] | None = Field(
        None,
        min_length=1,
        description="Physical mode indices; None uses every recorded mode",
    )
    max_order: int = Field(
        4,
        ge=1,
        le=4,
        description="Highest raw moment and cumulant order to retain",
    )
    time_blocks: int = Field(
        8,
        ge=1,
        le=256,
        description="Contiguous blocks retained for stationarity diagnostics",
    )
    min_block_samples: int = Field(
        32,
        ge=2,
        description="Minimum saved samples in each requested time block",
    )
    time_chunk_samples: int = Field(
        8192,
        ge=1,
        description="Maximum saved samples reduced in one backend operation",
    )
    hermitian_tolerance: float = Field(
        1e-10,
        ge=0.0,
        allow_inf_nan=False,
        description="Relative tolerance for Hermitian matrix validation",
    )

    @model_validator(mode="after")
    def validate_configuration(self) -> QuadraticMomentConfig:
        if self.modes is not None:
            if len(set(self.modes)) != len(self.modes):
                raise ValueError("modes must not contain duplicates")
            if any(mode < 0 for mode in self.modes):
                raise ValueError("modes must be non-negative")
        if any(not name.strip() for name in self.observables):
            raise ValueError("observable names must not be blank")
        return self


class QuadraticMomentAnalyser(Analyser):
    """Estimate moments of ``alpha^dagger Q alpha`` without retaining trajectories."""

    name: ClassVar[str] = "quadratic_moments"
    description: ClassVar[str] = (
        "Raw moments and cumulants of named Hermitian quadratic observables"
    )
    config_schema: ClassVar[type[QuadraticMomentConfig]] = QuadraticMomentConfig

    def execution_capabilities(self) -> AnalyserExecutionCapabilities:
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=_time_streaming_declaration(
                cast(QuadraticMomentConfig, self.config)
            ),
        )

    def time_consumer(self) -> Any:
        """Return the time-chunk consumer that complements the declaration."""
        from .quadratic_moments_stream import QuadraticMomentTimeConsumer

        return QuadraticMomentTimeConsumer(self)

    def resolve_time_streaming(self, schema: Any) -> TimeStreamingDeclaration:
        """Resolve the declaration against the actual input stream schema.

        ``modes=None`` selects every recorded mode, so only the input schema
        fixes how many matrices are staged and validated against the incoming
        channel count. An explicit mode list is mapped onto the incoming
        stream's channel labels.
        """
        config = cast(QuadraticMomentConfig, self.config)
        if config.modes is None:
            channels = len(schema.modes)
        else:
            incoming = {int(mode) for mode in schema.modes}
            channels = sum(1 for mode in config.modes if int(mode) in incoming)
        return _time_streaming_declaration(config, resolved_channels=channels)

    def workspace(self, request: AnalyserWorkspaceRequest) -> AnalyserWorkspaceEstimate:
        config = cast(QuadraticMomentConfig, self.config)
        n_observables = len(config.observables)
        n_modes = (
            len(config.modes) if config.modes is not None else request.n_channels
        )
        # One reduced window is bounded by the delivery capacity, never by the
        # complete record length (task book §8.1/M4a).
        chunk = min(config.time_chunk_samples, request.delivery_samples)
        chunk_values = (
            request.n_traj * chunk * n_observables * request.real_itemsize * 3
        )
        matrices = n_observables * n_modes * n_modes * request.real_itemsize * 2
        centers = n_observables * request.real_itemsize
        summaries = (
            request.n_traj
            * n_observables
            * config.max_order
            * request.real_itemsize
            * 2
        )
        total_n_traj = request.total_n_traj or request.n_traj
        batch_count = math.ceil(total_n_traj / request.n_traj)
        # The published product is counted leaf by leaf at the precision it is
        # published in — float64 and complex128, never the record precision:
        # the raw-moment accumulators are float64 by contract.
        itemsize = 8
        complex_itemsize = 16
        order = int(config.max_order)
        blocks = int(config.time_blocks)
        moment_row = n_observables * order * itemsize
        trajectory_payload = total_n_traj * moment_row
        # The compiled definition carried by the product: the mode labels, the
        # order, the Hermitian matrices, the centres and the reference matrices.
        compiled_payload = (n_modes + 1) * itemsize + n_observables * (
            2 * n_modes * n_modes * complex_itemsize + itemsize
        )
        # The ensemble rows: raw moments, their sem, central moments, cumulants
        # and the cumulant sem.
        ensemble_payload = 5 * moment_row + 5 * itemsize
        # One row per segment: raw moments, central moments, cumulants, the
        # start/stop index and start/stop time, and the distance of the segment
        # mean to the ensemble mean.
        block_payload = blocks * (3 * moment_row + 5 * itemsize)
        # The segment count, the first/last segment distance and the
        # uncertainty block (two boolean leaves and the independent-sample
        # count).
        scalar_payload = 2 * itemsize + itemsize + 2
        product_host_bytes = (
            trajectory_payload
            + compiled_payload
            + ensemble_payload
            + block_payload
            + scalar_payload
        )
        # Finalize holds the published payload plus the concatenation, then
        # creates ``leave_raw``, the cumulant values and full-shape
        # subtraction/square temporaries. The extra construction-sized term
        # covers the ``leave_raw`` expression peak.
        payload_and_concatenate = 2 * trajectory_payload
        leave_raw_and_construction = 2 * trajectory_payload
        cumulant_values = trajectory_payload
        variance_temporaries = 2 * trajectory_payload
        fixed_payload = product_host_bytes - trajectory_payload
        retained_host_bytes = (
            payload_and_concatenate
            + leave_raw_and_construction
            + cumulant_values
            + variance_temporaries
            + batch_count * fixed_payload
        )
        finalize_host_bytes = retained_host_bytes - trajectory_payload
        if request.backend_name == "cupy":
            return AnalyserWorkspaceEstimate(
                device_bytes=chunk_values + summaries + matrices + centers,
                retained_host_bytes=retained_host_bytes,
                product_host_bytes=product_host_bytes,
                finalize_host_bytes=finalize_host_bytes,
            )
        return AnalyserWorkspaceEstimate(
            host_bytes=chunk_values + summaries,
            retained_host_bytes=retained_host_bytes,
            product_host_bytes=product_host_bytes,
            finalize_host_bytes=finalize_host_bytes,
        )

    def input_requirements(self) -> list[ProductRequirement]:
        return [trajectory_requirement()]

    def execute(
        self,
        inputs: Mapping[str, Dataset],
        *,
        backend: BackendBase,
        label: str,
        metadata: Mapping[str, Any] | None = None,
        context: Any | None = None,
    ) -> Mapping[str, Dataset]:
        del metadata
        trajectory = inputs.get("trajectories")
        if trajectory is None:
            raise TypeError("quadratic_moments requires a trajectories product")

        def compute(point: Dataset) -> Mapping[str, Dataset]:
            values, t0, dt, recorded = trajectory_arrays(point)
            modes, columns = select_mode_columns(
                recorded, cast(QuadraticMomentConfig, self.config).modes
            )
            payload = self._compute_payload(
                values,
                modes=modes,
                columns=columns,
                t0=t0,
                dt=dt,
                backend=backend,
            )
            products = _build_quadratic_moments_products(
                payload, scan_size=None, label=label
            )
            if not products:
                raise ValueError("quadratic_moments produced no typed product")
            return products

        return map_trajectory_product(trajectory, compute, context=context)

    def _compute_payload(
        self,
        values: Any,
        *,
        modes: list[int],
        columns: list[int],
        t0: float,
        dt: float,
        backend: BackendBase,
    ) -> dict[str, Any]:
        config = cast(QuadraticMomentConfig, self.config)
        if values.ndim != 3 or not np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(
                "quadratic_moments expects complex shape (n_traj, n_time, n_modes)"
            )
        n_traj, n_samples, _ = map(int, values.shape)
        if n_traj < 1 or n_samples < 1:
            raise ValueError("quadratic_moments requires non-empty trajectories")
        compiled = compile_quadratic_observables(
            config.observables, len(modes), config.hermitian_tolerance
        )
        names = list(compiled.names)
        matrices = compiled.matrices_used
        centers = compiled.centers
        references = compiled.reference_matrices
        backend_matrices, backend_centers = stage_quadratic_observables(
            compiled, values, backend
        )
        trajectory_sums = backend.zeros(
            (n_traj, len(names), config.max_order), dtype=values.real.dtype
        )
        boundaries = _block_boundaries(
            n_samples, config.time_blocks, config.min_block_samples
        )
        block_raw_moments: list[np.ndarray] = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            block_sums = backend.zeros(
                (n_traj, len(names), config.max_order), dtype=values.real.dtype
            )
            for chunk_start in range(start, stop, config.time_chunk_samples):
                chunk_stop = min(stop, chunk_start + config.time_chunk_samples)
                selected = values[:, chunk_start:chunk_stop, columns]
                observable = evaluate_quadratic_observables(
                    selected,
                    backend_matrices,
                    backend_centers,
                    backend=backend,
                )
                power = observable
                for order in range(config.max_order):
                    block_sums[:, :, order] += backend.einsum("rto->ro", power)
                    if order + 1 < config.max_order:
                        power = power * observable
            trajectory_sums += block_sums
            block_raw_moments.append(
                np.asarray(convert_to_numpy(backend.mean(block_sums, axis=0)))
                / float(stop - start)
            )
        return self._summarize(
            per_trajectory_raw_moments=np.asarray(convert_to_numpy(trajectory_sums))
            / float(n_samples),
            block_raw_moments=np.asarray(block_raw_moments),
            names=names,
            matrices=matrices,
            centers=centers,
            reference_matrices=references,
            modes=modes,
            n_samples=n_samples,
            t0=t0,
            dt=dt,
            boundaries=boundaries,
        )

    def output_specs(self, *, label: str) -> tuple[ProductDeclaration, ...]:
        return (
            ProductDeclaration(
                name=label,
                kind=DataKind.STATISTICS,
                quantity=SDEQuantity.MOMENTS.value,
                fields=list(_QUADRATIC_MOMENT_FIELDS),
            ),
        )

    def create_result_accumulator(self) -> QuadraticMomentResultAccumulator:
        return QuadraticMomentResultAccumulator(self)

    def _summarize(
        self,
        *,
        per_trajectory_raw_moments: np.ndarray,
        block_raw_moments: np.ndarray,
        names: list[str],
        matrices: np.ndarray,
        centers: np.ndarray,
        reference_matrices: np.ndarray,
        modes: list[int],
        n_samples: int,
        t0: float,
        dt: float,
        boundaries: np.ndarray,
    ) -> dict[str, Any]:
        n_traj = int(per_trajectory_raw_moments.shape[0])
        raw_moments = np.mean(per_trajectory_raw_moments, axis=0)
        cumulants = _raw_to_cumulants(raw_moments)
        central_moments = _raw_to_central_moments(raw_moments)
        if n_traj > 1:
            raw_sem = np.std(per_trajectory_raw_moments, axis=0, ddof=1) / math.sqrt(
                n_traj
            )
            cumulant_sem = _cumulant_jackknife_sem(
                per_trajectory_raw_moments, raw_moments
            )
        else:
            raw_sem = np.full(raw_moments.shape, np.nan)
            cumulant_sem = np.full(cumulants.shape, np.nan)

        block_cumulants = _raw_to_cumulants(block_raw_moments)
        block_central = _raw_to_central_moments(block_raw_moments)
        mean_scale = max(float(np.linalg.norm(raw_moments[:, 0])), 1e-14)
        block_distance = (
            np.linalg.norm(block_raw_moments[:, :, 0] - raw_moments[None, :, 0], axis=1)
            / mean_scale
        )
        starts = boundaries[:-1]
        stops = boundaries[1:]
        return {
            "quantity": "hermitian_quadratic_observable_moments",
            "definition": "x_o = alpha^dagger Q_o alpha - center_o",
            "ordering_correction": "none",
            "observable_names": list(names),
            "modes": list(modes),
            "matrices": matrices,
            "centers": centers,
            "reference_matrices": reference_matrices,
            "max_order": int(raw_moments.shape[-1]),
            "n_traj": n_traj,
            "n_samples": int(n_samples),
            "t0": float(t0),
            "dt": float(dt),
            "observation_duration": float(max(0, n_samples - 1) * dt),
            "raw_moments": raw_moments,
            "raw_moment_sem": raw_sem,
            "central_moments": central_moments,
            "cumulants": cumulants,
            "cumulant_sem": cumulant_sem,
            "per_trajectory_raw_moments": per_trajectory_raw_moments,
            "time_blocks": {
                "count": int(block_raw_moments.shape[0]),
                "start_index": starts,
                "stop_index": stops,
                "start_time": t0 + starts * dt,
                "stop_time": t0 + np.maximum(stops - 1, starts) * dt,
                "raw_moments": block_raw_moments,
                "central_moments": block_central,
                "cumulants": block_cumulants,
                "relative_mean_distance": block_distance,
                "first_last_mean_distance": float(
                    np.linalg.norm(
                        block_raw_moments[-1, :, 0] - block_raw_moments[0, :, 0]
                    )
                    / mean_scale
                ),
            },
            "uncertainty": {
                "available": n_traj > 1,
                "independent_unit": "trajectory",
                "n_independent": n_traj,
                "raw_moment_method": "sample_sem_across_trajectory_time_means",
                "cumulant_method": "leave_one_trajectory_out_jackknife",
                "time_blocks_are_independent": False,
            },
        }


def _moment_orders(leaves_arrays: dict[str, np.ndarray]) -> list[int]:
    """Resolve the explicit moment-order coordinates of one stacked payload."""
    raw = leaves_arrays.get("raw_moments")
    if raw is not None and raw.ndim >= 1:
        return list(range(1, int(raw.shape[-1]) + 1))
    scalar = int(np.ravel(np.asarray(leaves_arrays["max_order"]))[0])
    return list(range(1, scalar + 1))


def _build_quadratic_moments_products(
    payload: Any,
    *,
    scan_size: int | None,
    label: str,
) -> dict[str, Dataset] | None:
    """Assemble the typed quadratic-moments product of one analyser payload."""
    leaves = stack_payload_leaves(label, payload, scan_size=scan_size)
    if leaves is None:
        return None
    moments = SDEQuantity.MOMENTS.value
    orders = _moment_orders(leaves.arrays)
    kinds: tuple[tuple[str, Literal["raw", "central", "cumulant"]], ...] = (
        ("raw_moments", "raw"),
        ("central_moments", "central"),
        ("cumulants", "cumulant"),
    )
    moment_families = {
        name: SDEMomentFamilySchema(
            family_id="sde-quadratic-moments",
            moment_kind=kind,
            ordering="c_number",
            orders=orders,
        ).model_dump(mode="json")
        for name, kind in kinds
    }
    dataset = assemble_typed_product(
        label,
        leaves,
        scan_size=scan_size,
        kind=DataKind.STATISTICS,
        declared_dims={
            "raw_moments": ("channel", "order"),
            "raw_moment_sem": ("channel", "order"),
            "central_moments": ("channel", "order"),
            "cumulants": ("channel", "order"),
            "cumulant_sem": ("channel", "order"),
            "per_trajectory_raw_moments": ("trajectory", "channel", "order"),
        },
        axis_specs={
            "channel": TypedAxisSpec("channel", AxisRole.COMPONENT),
            "order": TypedAxisSpec(
                "order",
                AxisRole.INDEX,
                coordinate="regular",
                start=1.0,
                step=1.0,
            ),
            "trajectory": TypedAxisSpec("trajectory", AxisRole.REALIZATION),
        },
        quantities={
            "raw_moments": moments,
            "central_moments": moments,
            "cumulants": moments,
        },
        uncertainties=[
            UncertaintySchema(
                target="raw_moments",
                kind="sem",
                sampling_basis="trajectory",
                covariance="real",
                scope="sampling",
                data_variable="raw_moment_sem",
            ),
            UncertaintySchema(
                target="cumulants",
                kind="sem",
                sampling_basis="trajectory",
                covariance="real",
                scope="sampling",
                data_variable="cumulant_sem",
            ),
        ],
        sampling_bases=[
            SamplingBasisSchema(name="trajectory", source_axis="trajectory")
        ],
        attributes={"graph_ready": True, "moment_families": moment_families},
    )
    if dataset is None:
        return None
    return {label: dataset}


class QuadraticMomentResultAccumulator:
    """Merge trajectory batches and recompute nonlinear cumulants."""

    def __init__(self, analyser: QuadraticMomentAnalyser) -> None:
        self.analyser = analyser
        self.payloads: list[dict[str, Any]] = []

    def _consume_payload(self, payload: dict[str, Any]) -> None:
        if self.payloads:
            first = self.payloads[0]
            for key in ("observable_names", "modes", "n_samples", "max_order"):
                if first[key] != payload[key]:
                    raise ValueError(f"quadratic-moment batches used different {key}")
            for key in ("matrices", "centers", "reference_matrices"):
                if not np.allclose(first[key], payload[key], rtol=0.0, atol=0.0):
                    raise ValueError(f"quadratic-moment batches used different {key}")
            for key in ("start_index", "stop_index"):
                if not np.array_equal(
                    first["time_blocks"][key], payload["time_blocks"][key]
                ):
                    raise ValueError(
                        "quadratic-moment batches used different time blocks"
                    )
        self.payloads.append(payload)

    def consume_product(self, product: Dataset) -> None:
        def value(name: str) -> Any:
            return product.handle(name).materialize()

        self._consume_payload(
            {
                "observable_names": product.attributes["payload_meta"][
                    "observable_names"
                ],
                "modes": [int(mode) for mode in np.asarray(value("modes"))],
                "matrices": value("matrices"),
                "centers": value("centers"),
                "reference_matrices": value("reference_matrices"),
                "max_order": int(value("max_order")),
                "n_traj": int(value("n_traj")),
                "n_samples": int(value("n_samples")),
                "t0": float(value("t0")),
                "dt": float(value("dt")),
                "per_trajectory_raw_moments": value("per_trajectory_raw_moments"),
                "time_blocks": {
                    "start_index": value("time_blocks.start_index"),
                    "stop_index": value("time_blocks.stop_index"),
                    "raw_moments": value("time_blocks.raw_moments"),
                },
            }
        )

    def merge(self, other: QuadraticMomentResultAccumulator) -> None:
        for payload in other.payloads:
            self._consume_payload(payload)

    def finalize_product(self, label: str) -> Mapping[str, Dataset] | None:
        return _build_quadratic_moments_products(
            self._finalize_payload(), scan_size=None, label=label
        )

    def checkpoint(self) -> dict[str, Any]:
        return {"payloads": list(self.payloads)}

    def restore(self, checkpoint: dict[str, Any]) -> None:
        payloads = checkpoint.get("payloads")
        if not isinstance(payloads, list):
            raise TypeError("quadratic moments checkpoint is missing payloads")
        for payload in payloads:
            if not isinstance(payload, dict):
                raise TypeError("quadratic moments checkpoint payload is invalid")
            self._consume_payload(payload)

    def _finalize_payload(self) -> dict[str, Any]:
        if not self.payloads:
            raise RuntimeError("cannot finalize an empty quadratic-moment accumulator")
        first = self.payloads[0]
        counts = np.asarray([int(item["n_traj"]) for item in self.payloads])
        total = int(np.sum(counts))
        block_raw = sum(
            np.asarray(item["time_blocks"]["raw_moments"]) * count
            for item, count in zip(self.payloads, counts, strict=True)
        ) / float(total)
        return self.analyser._summarize(
            per_trajectory_raw_moments=np.concatenate(
                [
                    np.asarray(item["per_trajectory_raw_moments"])
                    for item in self.payloads
                ],
                axis=0,
            ),
            block_raw_moments=block_raw,
            names=list(first["observable_names"]),
            matrices=np.asarray(first["matrices"]),
            centers=np.asarray(first["centers"]),
            reference_matrices=np.asarray(first["reference_matrices"]),
            modes=list(first["modes"]),
            n_samples=int(first["n_samples"]),
            t0=float(first["t0"]),
            dt=float(first["dt"]),
            boundaries=np.concatenate(
                (
                    np.asarray(first["time_blocks"]["start_index"]),
                    np.asarray(first["time_blocks"]["stop_index"])[-1:],
                )
            ),
        )


def _raw_to_cumulants(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    result = np.empty_like(raw)
    mean = raw[..., 0]
    result[..., 0] = mean
    if raw.shape[-1] >= 2:
        result[..., 1] = raw[..., 1] - mean**2
    if raw.shape[-1] >= 3:
        result[..., 2] = raw[..., 2] - 3.0 * raw[..., 1] * mean + 2.0 * mean**3
    if raw.shape[-1] >= 4:
        result[..., 3] = (
            raw[..., 3]
            - 4.0 * raw[..., 2] * mean
            - 3.0 * raw[..., 1] ** 2
            + 12.0 * raw[..., 1] * mean**2
            - 6.0 * mean**4
        )
    return result


def _raw_to_central_moments(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    result = np.empty_like(raw)
    mean = raw[..., 0]
    result[..., 0] = mean
    if raw.shape[-1] >= 2:
        result[..., 1] = raw[..., 1] - mean**2
    if raw.shape[-1] >= 3:
        result[..., 2] = raw[..., 2] - 3.0 * raw[..., 1] * mean + 2.0 * mean**3
    if raw.shape[-1] >= 4:
        result[..., 3] = (
            raw[..., 3]
            - 4.0 * raw[..., 2] * mean
            + 6.0 * raw[..., 1] * mean**2
            - 3.0 * mean**4
        )
    return result


def _cumulant_jackknife_sem(
    per_trajectory: np.ndarray, raw_moments: np.ndarray
) -> np.ndarray:
    count = int(per_trajectory.shape[0])
    leave_raw = (count * raw_moments[None, :, :] - per_trajectory) / float(count - 1)
    values = _raw_to_cumulants(leave_raw)
    mean = np.mean(values, axis=0)
    return np.sqrt(
        (count - 1) / count * np.sum((values - mean[None, :, :]) ** 2, axis=0)
    )


def _block_boundaries(n_samples: int, requested: int, minimum: int) -> np.ndarray:
    maximum = max(1, n_samples // minimum)
    count = min(requested, maximum)
    return np.linspace(0, n_samples, count + 1, dtype=int)


def _resolved_channel_count(config: QuadraticMomentConfig) -> int | None:
    """Channel count of the configured selection, or None when unresolved."""
    if config.modes is None:
        return None
    return len(config.modes)


def _time_streaming_declaration(
    config: QuadraticMomentConfig,
    *,
    resolved_channels: int | None = None,
) -> TimeStreamingDeclaration:
    """Bounded-state facts of the quadratic-moments time consumer.

    The state is one float64 raw-moment accumulator per observable and order,
    with its Neumaier compensation term and repeated for the statistical
    segments of ``time_blocks`` (§7.1), plus the per-segment counts and
    boundaries of the point. The segmentation divides the *valid* record into
    ``floor(k * S / K)`` samples through the existing block boundaries, so it
    needs the final length: a possible early stop is refused instead of
    segmenting a truncated record.

    ``modes=None`` has no configuration channel count; the *final* declaration
    resolved against the input schema supplies ``resolved_channels`` (every
    incoming channel) because the observable matrices are validated against
    that count. Without a schema the declaration stays unresolved (zero
    channels), so the planner refuses to guess such a consumer's state.

    The state is counted array by array from
    :class:`~.quadratic_moments_stream.QuadraticMomentTimeState`: on the
    backend the raw-moment sums and their Neumaier partners for the whole
    record and for every segment (``2*(1 + K)*O*order*8`` per trajectory) and
    the staged observable definition (``O*(A*A*16 + 8)`` per point, a
    complex128 matrix and a float64 centre); on the host the per-trajectory
    sample count and the per-segment counts and boundaries of the point.
    """
    blocks = int(config.time_blocks)
    order = int(config.max_order)
    count_itemsize = int(np.dtype(np.int64).itemsize)
    n_observables = len(config.observables)
    n_modes = _resolved_channel_count(config)
    if n_modes is None:
        n_modes = None if resolved_channels is None else int(resolved_channels)
        if not n_modes:
            return TimeStreamingDeclaration(
                max_lookahead_samples=0,
                real_channels=0,
                statistical_blocks=blocks,
                retains_covariance=False,
                state_bytes_per_trajectory=0,
                state_bytes_per_point=0,
                host_state_bytes_per_trajectory=0,
                host_state_bytes_per_point=0,
                sampling_stride=None,
                supports_early_termination=False,
                requires_known_length=True,
            )
    # Per trajectory: the raw-moment sums and their compensation terms
    # (float64) for the whole record and for every statistical segment.
    per_trajectory = 2 * (1 + blocks) * n_observables * order * 8
    # Per point: the staged observable definition (complex128 matrices and
    # float64 centres); the host side holds the segment boundaries, the
    # per-segment counts and the per-trajectory sample counts.
    per_point = n_observables * (
        n_modes * n_modes * int(np.dtype(np.complex128).itemsize)
        + int(np.dtype(np.float64).itemsize)
    )
    return TimeStreamingDeclaration(
        max_lookahead_samples=0,
        real_channels=n_modes,
        statistical_blocks=blocks,
        retains_covariance=False,
        state_bytes_per_trajectory=int(per_trajectory),
        state_bytes_per_point=int(per_point),
        host_state_bytes_per_trajectory=count_itemsize,
        host_state_bytes_per_point=count_itemsize * (2 * blocks + 1),
        sampling_stride=None,
        supports_early_termination=False,
        requires_known_length=True,
    )
