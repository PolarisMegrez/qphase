"""Ensemble first-order coherence matrices and modal-purity diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import NormalDist
from typing import Any, ClassVar, cast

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
    VariableConstraints,
)

from ..contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    AnalyserWorkspaceRequest,
    TimeStreamingDeclaration,
)
from ..products import TypedAxisSpec, assemble_typed_product, stack_payload_leaves
from .base import (
    Analyser,
    map_trajectory_product,
    select_mode_columns,
    trajectory_arrays,
    trajectory_requirement,
)

__all__ = ["CoherenceMatrixAnalyser", "CoherenceMatrixConfig"]


class CoherenceMatrixConfig(PluginConfigBase):
    """Configuration for ensemble first-order coherence statistics."""

    modes: list[int] | None = Field(
        None,
        min_length=1,
        description="Physical mode indices; None analyzes every recorded mode",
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
    confidence_level: float = Field(
        0.95,
        gt=0.0,
        lt=1.0,
        description="Normal-approximation confidence level around jackknife SEM",
    )
    trace_tolerance: float = Field(
        1e-14,
        ge=0.0,
        description="Minimum positive trace required for normalized diagnostics",
    )

    @model_validator(mode="after")
    def validate_modes(self) -> CoherenceMatrixConfig:
        if self.modes is not None and len(set(self.modes)) != len(self.modes):
            raise ValueError("modes must not contain duplicates")
        return self


class CoherenceMatrixAnalyser(Analyser):
    """Estimate ``R_ij = <alpha_i alpha_j*>`` without retaining trajectories."""

    name: ClassVar[str] = "coherence_matrix"
    description: ClassVar[str] = (
        "Ensemble first-order coherence matrix, modal purity, and convergence"
    )
    config_schema: ClassVar[type[CoherenceMatrixConfig]] = CoherenceMatrixConfig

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
            raise TypeError("coherence_matrix requires a trajectories product")

        def compute(point: Dataset) -> Mapping[str, Dataset]:
            values, t0, dt, recorded = trajectory_arrays(point)
            modes, columns = select_mode_columns(
                recorded, cast(CoherenceMatrixConfig, self.config).modes
            )
            payload = self._compute_payload(
                values,
                modes=modes,
                columns=columns,
                t0=t0,
                dt=dt,
                backend=backend,
            )
            products = _build_coherence_matrix_products(
                payload, scan_size=None, label=label
            )
            if not products:
                raise ValueError("coherence_matrix produced no typed product")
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
        config = cast(CoherenceMatrixConfig, self.config)
        if values.ndim != 3 or not np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(
                "coherence_matrix expects complex shape (n_traj, n_time, n_modes)"
            )
        n_traj, n_samples, _ = map(int, values.shape)
        if n_traj < 1 or n_samples < 1:
            raise ValueError("coherence_matrix requires non-empty trajectories")
        n_modes = len(modes)
        matrix_sum = backend.zeros((n_traj, n_modes, n_modes), dtype=values.dtype)
        amplitude_sum = backend.zeros((n_traj, n_modes), dtype=values.dtype)
        boundaries = _block_boundaries(
            n_samples, config.time_blocks, config.min_block_samples
        )
        block_matrices = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            block_sum = backend.zeros((n_traj, n_modes, n_modes), dtype=values.dtype)
            for chunk_start in range(start, stop, config.time_chunk_samples):
                chunk_stop = min(stop, chunk_start + config.time_chunk_samples)
                selected = values[:, chunk_start:chunk_stop, columns]
                amplitude_sum += backend.einsum("rti->ri", selected)
                block_sum += backend.einsum("rti,rtj->rij", selected, selected.conj())
            matrix_sum += block_sum
            matrix = backend.mean(block_sum, axis=0) / float(stop - start)
            block_matrices.append(convert_to_numpy(matrix))
        return self._summarize(
            per_trajectory=np.asarray(convert_to_numpy(matrix_sum / float(n_samples))),
            per_trajectory_mean=np.asarray(
                convert_to_numpy(amplitude_sum / float(n_samples))
            ),
            block_matrices=np.asarray(block_matrices),
            modes=modes,
            n_samples=n_samples,
            t0=t0,
            dt=dt,
            boundaries=boundaries,
        )

    def output_specs(self, *, label: str) -> tuple[ProductDeclaration, ...]:
        """Declare the single graph-ready coherence-matrix product."""
        return (
            ProductDeclaration(
                name=label,
                kind=DataKind.STATISTICS,
                quantity="coherence_matrix",
                fields=list(_COHERENCE_MATRIX_FIELDS),
            ),
        )

    def execution_capabilities(self) -> AnalyserExecutionCapabilities:
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=_time_streaming_declaration(
                cast(CoherenceMatrixConfig, self.config)
            ),
        )

    def time_consumer(self) -> Any:
        """Return the time-chunk consumer that complements the declaration."""
        from .coherence_matrix_stream import CoherenceMatrixTimeConsumer

        return CoherenceMatrixTimeConsumer(self)

    def resolve_time_streaming(self, schema: Any) -> TimeStreamingDeclaration:
        """Resolve the declaration against the actual input stream schema.

        ``modes=None`` selects every recorded mode, so only the input schema
        fixes the channel count, the ``n_modes x n_modes`` complex matrix
        accumulator and its bounded state size. An explicit mode list is mapped
        onto the incoming stream's channel labels.
        """
        config = cast(CoherenceMatrixConfig, self.config)
        if config.modes is None:
            channels = len(schema.modes)
        else:
            incoming = {int(mode) for mode in schema.modes}
            channels = sum(1 for mode in config.modes if int(mode) in incoming)
        return _time_streaming_declaration(config, resolved_channels=channels)

    def workspace(self, request: AnalyserWorkspaceRequest) -> AnalyserWorkspaceEstimate:
        config = cast(CoherenceMatrixConfig, self.config)
        n_modes = (
            len(config.modes) if config.modes is not None else request.n_channels
        )
        # One reduced window is bounded by the delivery capacity, never by the
        # complete record length (task book §8.1/M4a).
        chunk = min(config.time_chunk_samples, request.delivery_samples)
        chunk_bytes = request.n_traj * chunk * n_modes * 4 * request.real_itemsize
        matrix_bytes = request.n_traj * n_modes * n_modes * 2 * request.real_itemsize
        amplitude_bytes = request.n_traj * n_modes * 2 * request.real_itemsize
        total_n_traj = request.total_n_traj or request.n_traj
        batch_count = math.ceil(total_n_traj / request.n_traj)
        # The published product is counted leaf by leaf at the precision it is
        # published in — complex128 and float64, never the record precision:
        # the reduction accumulates and publishes the widest precision whatever
        # the integrator runs in.
        itemsize = 8
        complex_itemsize = 16
        blocks = int(config.time_blocks)
        matrix_payload = total_n_traj * n_modes * n_modes * complex_itemsize
        amplitude_payload = total_n_traj * n_modes * complex_itemsize
        purity_payload = total_n_traj * itemsize
        trajectory_payload = matrix_payload + amplitude_payload + purity_payload
        # The ensemble matrices: ``matrix``, ``normalized_matrix``,
        # ``connected_matrix`` and ``first_order_coherence`` (complex), their
        # three real standard-error leaves and the ensemble amplitude with its
        # eigenvalue spectra.
        ensemble_payload = n_modes * n_modes * (
            4 * complex_itemsize + 3 * itemsize
        ) + n_modes * (complex_itemsize + 2 * itemsize)
        # One row per segment: its complex matrix, purity, trace, distance to
        # the ensemble, start/stop index and start/stop time.
        block_payload = blocks * (
            n_modes * n_modes * complex_itemsize + 7 * itemsize
        )
        # Point scalars: the mode labels, ``n_traj``, ``n_samples``, ``t0``,
        # ``dt``, ``observation_duration``, trace/purity/purity_sem, the
        # confidence interval, the jackknife correction, the spectral metrics,
        # the segment count, the first/last distance and the purity range.
        scalar_payload = (n_modes + 19) * itemsize
        # The uncertainty block: two boolean leaves and two scalars.
        uncertainty_payload = 2 * itemsize + 2
        product_host_bytes = (
            trajectory_payload
            + ensemble_payload
            + block_payload
            + scalar_payload
            + uncertainty_payload
        )
        # Finalize holds the published payload plus the concatenation. Matrix
        # SEM retains a full delta array, while the purity jackknife constructs
        # and retains a full leave-one-out matrix; one more matrix-sized term
        # covers the construction.
        payload_and_concatenate = 2 * trajectory_payload
        finalize_matrix_workspace = 3 * matrix_payload
        fixed_payload = product_host_bytes - trajectory_payload
        retained_host_bytes = (
            payload_and_concatenate
            + finalize_matrix_workspace
            + batch_count * fixed_payload
        )
        finalize_host_bytes = retained_host_bytes - trajectory_payload
        if request.backend_name == "cupy":
            return AnalyserWorkspaceEstimate(
                device_bytes=chunk_bytes + 2 * matrix_bytes + amplitude_bytes,
                retained_host_bytes=retained_host_bytes,
                product_host_bytes=product_host_bytes,
                finalize_host_bytes=finalize_host_bytes,
            )
        return AnalyserWorkspaceEstimate(
            host_bytes=chunk_bytes + 2 * matrix_bytes + amplitude_bytes,
            retained_host_bytes=retained_host_bytes,
            product_host_bytes=product_host_bytes,
            finalize_host_bytes=finalize_host_bytes,
        )

    def create_result_accumulator(self) -> CoherenceMatrixResultAccumulator:
        return CoherenceMatrixResultAccumulator(self)

    def _summarize(
        self,
        *,
        per_trajectory: np.ndarray,
        per_trajectory_mean: np.ndarray,
        block_matrices: np.ndarray,
        modes: list[int],
        n_samples: int,
        t0: float,
        dt: float,
        boundaries: np.ndarray,
    ) -> dict[str, Any]:
        config = cast(CoherenceMatrixConfig, self.config)
        n_traj, n_modes, _ = per_trajectory.shape
        matrix = _hermitian(np.mean(per_trajectory, axis=0))
        mean_amplitude = np.mean(per_trajectory_mean, axis=0)
        connected = _hermitian(matrix - np.outer(mean_amplitude, mean_amplitude.conj()))
        normalized = _normalized_matrix(matrix, config.trace_tolerance)
        metrics = _matrix_metrics(matrix, config.trace_tolerance)
        per_purity = np.asarray(
            [
                _matrix_metrics(item, config.trace_tolerance)["purity"]
                for item in per_trajectory
            ],
            dtype=float,
        )

        if n_traj > 1:
            delta = per_trajectory - matrix[None, :, :]
            sem_real = np.std(per_trajectory.real, axis=0, ddof=1) / math.sqrt(n_traj)
            sem_imag = np.std(per_trajectory.imag, axis=0, ddof=1) / math.sqrt(n_traj)
            matrix_sem = np.sqrt(
                np.sum(np.abs(delta) ** 2, axis=0) / (n_traj - 1) / n_traj
            )
            jackknife = _purity_jackknife(
                per_trajectory,
                matrix,
                metrics["purity"],
                config.trace_tolerance,
                config.confidence_level,
            )
        else:
            sem_real = np.full((n_modes, n_modes), np.nan)
            sem_imag = np.full((n_modes, n_modes), np.nan)
            matrix_sem = np.full((n_modes, n_modes), np.nan)
            jackknife = {
                "purity_sem": math.nan,
                "purity_ci": np.asarray([math.nan, math.nan]),
                "purity_jackknife_bias_corrected": math.nan,
            }

        block_matrices = np.asarray([_hermitian(item) for item in block_matrices])
        block_metrics = [
            _matrix_metrics(item, config.trace_tolerance) for item in block_matrices
        ]
        matrix_norm = max(float(np.linalg.norm(matrix)), config.trace_tolerance)
        block_distance = np.asarray(
            [
                float(np.linalg.norm(item - matrix) / matrix_norm)
                for item in block_matrices
            ]
        )
        block_purity = np.asarray([item["purity"] for item in block_metrics])
        block_trace = np.asarray([item["trace"] for item in block_metrics])
        starts = boundaries[:-1]
        stops = boundaries[1:]

        diagonal = np.real(np.diag(matrix))
        denominator = np.sqrt(np.maximum(diagonal[:, None] * diagonal[None, :], 0.0))
        first_order_coherence = np.full(matrix.shape, np.nan + 0.0j)
        np.divide(
            matrix,
            denominator,
            out=first_order_coherence,
            where=denominator > config.trace_tolerance,
        )
        purity_status = "ok" if normalized is not None else "nonpositive_trace"
        normalized_payload = (
            normalized
            if normalized is not None
            else np.full(matrix.shape, np.nan + 0.0j)
        )
        return {
            "quantity": "ensemble_first_order_coherence_matrix",
            "definition": "R_ij = mean_trajectory,time(alpha_i * conj(alpha_j))",
            "ordering_correction": "none",
            "modes": list(modes),
            "n_traj": int(n_traj),
            "n_samples": int(n_samples),
            "t0": float(t0),
            "dt": float(dt),
            "observation_duration": float(max(0, n_samples - 1) * dt),
            "matrix": matrix,
            "matrix_sem": matrix_sem,
            "matrix_sem_real": sem_real,
            "matrix_sem_imag": sem_imag,
            "normalized_matrix": normalized_payload,
            "mean_amplitude": mean_amplitude,
            "connected_matrix": connected,
            "first_order_coherence": first_order_coherence,
            "eigenvalues": metrics["eigenvalues"],
            "normalized_eigenvalues": metrics["normalized_eigenvalues"],
            "trace": metrics["trace"],
            "purity": metrics["purity"],
            "purity_sem": jackknife["purity_sem"],
            "purity_ci": jackknife["purity_ci"],
            "purity_jackknife_bias_corrected": jackknife[
                "purity_jackknife_bias_corrected"
            ],
            "purity_definition": "Tr[(R / Tr(R))^2]",
            "purity_status": purity_status,
            "effective_rank": metrics["effective_rank"],
            "spectral_entropy": metrics["spectral_entropy"],
            "principal_fraction": metrics["principal_fraction"],
            "minimum_eigenvalue": metrics["minimum_eigenvalue"],
            "hermiticity_residual": metrics["hermiticity_residual"],
            "per_trajectory_matrix": per_trajectory,
            "per_trajectory_mean_amplitude": per_trajectory_mean,
            "per_trajectory_purity": per_purity,
            "time_blocks": {
                "count": int(block_matrices.shape[0]),
                "start_index": starts,
                "stop_index": stops,
                "start_time": t0 + starts * dt,
                "stop_time": t0 + np.maximum(stops - 1, starts) * dt,
                "matrix": block_matrices,
                "purity": block_purity,
                "trace": block_trace,
                "relative_matrix_distance": block_distance,
                "first_last_matrix_distance": float(
                    np.linalg.norm(block_matrices[-1] - block_matrices[0]) / matrix_norm
                ),
                "purity_range": float(
                    np.nanmax(block_purity) - np.nanmin(block_purity)
                ),
            },
            "uncertainty": {
                "available": n_traj > 1,
                "independent_unit": "trajectory",
                "n_independent": int(n_traj),
                "matrix_method": "sample_sem_across_trajectory_time_means",
                "purity_method": "leave_one_trajectory_out_jackknife",
                "confidence_level": config.confidence_level,
                "time_blocks_are_independent": False,
            },
        }


#: Numeric payload leaves of ``analyze()`` (``_summarize``): every leaf becomes
#: a variable of the typed product; string leaves stay in payload metadata.
_COHERENCE_MATRIX_FIELDS = (
    "modes",
    "n_traj",
    "n_samples",
    "t0",
    "dt",
    "observation_duration",
    "matrix",
    "matrix_sem",
    "matrix_sem_real",
    "matrix_sem_imag",
    "normalized_matrix",
    "mean_amplitude",
    "connected_matrix",
    "first_order_coherence",
    "eigenvalues",
    "normalized_eigenvalues",
    "trace",
    "purity",
    "purity_sem",
    "purity_ci",
    "purity_jackknife_bias_corrected",
    "effective_rank",
    "spectral_entropy",
    "principal_fraction",
    "minimum_eigenvalue",
    "hermiticity_residual",
    "per_trajectory_matrix",
    "per_trajectory_mean_amplitude",
    "per_trajectory_purity",
    "time_blocks.count",
    "time_blocks.start_index",
    "time_blocks.stop_index",
    "time_blocks.start_time",
    "time_blocks.stop_time",
    "time_blocks.matrix",
    "time_blocks.purity",
    "time_blocks.trace",
    "time_blocks.relative_matrix_distance",
    "time_blocks.first_last_matrix_distance",
    "time_blocks.purity_range",
    "uncertainty.available",
    "uncertainty.n_independent",
    "uncertainty.confidence_level",
    "uncertainty.time_blocks_are_independent",
)


def _build_coherence_matrix_products(
    payload: Any,
    *,
    scan_size: int | None,
    label: str,
) -> dict[str, Dataset] | None:
    """Assemble the typed coherence-matrix product of one analyser payload."""
    leaves = stack_payload_leaves(label, payload, scan_size=scan_size)
    if leaves is None:
        return None
    matrix_dims = ("channel", "channel_2")
    dataset = assemble_typed_product(
        label,
        leaves,
        scan_size=scan_size,
        kind=DataKind.STATISTICS,
        declared_dims={
            "matrix": matrix_dims,
            "matrix_sem": matrix_dims,
            "matrix_sem_real": matrix_dims,
            "matrix_sem_imag": matrix_dims,
            "normalized_matrix": matrix_dims,
            "connected_matrix": matrix_dims,
            "first_order_coherence": matrix_dims,
            "eigenvalues": ("channel",),
            "normalized_eigenvalues": ("channel",),
            "mean_amplitude": ("channel",),
            "per_trajectory_matrix": ("trajectory", "channel", "channel_2"),
            "per_trajectory_mean_amplitude": ("trajectory", "channel"),
            "per_trajectory_purity": ("trajectory",),
        },
        axis_specs={
            "channel": TypedAxisSpec("channel", AxisRole.COMPONENT),
            "channel_2": TypedAxisSpec("channel_2", AxisRole.COMPONENT),
            "trajectory": TypedAxisSpec("trajectory", AxisRole.REALIZATION),
        },
        quantities={"matrix": "coherence_matrix"},
        constraints={"matrix": VariableConstraints(symmetry="hermitian")},
        uncertainties=[
            UncertaintySchema(
                target="matrix",
                kind="sample_std",
                sampling_basis="trajectory",
                covariance="real_imag",
                scope="sampling",
                data_variable="matrix_sem",
            )
        ],
        sampling_bases=[
            SamplingBasisSchema(name="trajectory", source_axis="trajectory")
        ],
        attributes={"graph_ready": True},
    )
    if dataset is None:
        return None
    return {label: dataset}


class CoherenceMatrixResultAccumulator:
    """Merge independent trajectory batches and recompute nonlinear metrics."""

    def __init__(self, analyser: CoherenceMatrixAnalyser) -> None:
        self.analyser = analyser
        self.payloads: list[dict[str, Any]] = []

    def _append_payload(self, payload: dict[str, Any]) -> None:
        if self.payloads:
            first = self.payloads[0]
            if first["modes"] != payload["modes"]:
                raise ValueError("coherence-matrix batches used different modes")
            if first["n_samples"] != payload["n_samples"]:
                raise ValueError("coherence-matrix batches used different time grids")
            for key in ("start_index", "stop_index"):
                if not np.array_equal(
                    first["time_blocks"][key], payload["time_blocks"][key]
                ):
                    raise ValueError(
                        "coherence-matrix batches used different time blocks"
                    )
        self.payloads.append(payload)

    def consume_product(self, product: Dataset) -> None:
        def value(name: str) -> Any:
            return product.handle(name).materialize()

        self._append_payload(
            {
                "modes": [int(mode) for mode in np.asarray(value("modes"))],
                "n_traj": int(value("n_traj")),
                "n_samples": int(value("n_samples")),
                "t0": float(value("t0")),
                "dt": float(value("dt")),
                "per_trajectory_matrix": value("per_trajectory_matrix"),
                "per_trajectory_mean_amplitude": value("per_trajectory_mean_amplitude"),
                "time_blocks": {
                    "start_index": value("time_blocks.start_index"),
                    "stop_index": value("time_blocks.stop_index"),
                    "matrix": value("time_blocks.matrix"),
                },
            }
        )

    def merge(self, other: CoherenceMatrixResultAccumulator) -> None:
        for payload in other.payloads:
            self._append_payload(payload)

    def finalize_product(self, label: str) -> Mapping[str, Dataset] | None:
        return _build_coherence_matrix_products(
            self._finalized_payload(), scan_size=None, label=label
        )

    def checkpoint(self) -> dict[str, Any]:
        return {"payloads": list(self.payloads)}

    def restore(self, checkpoint: dict[str, Any]) -> None:
        payloads = checkpoint.get("payloads")
        if not isinstance(payloads, list):
            raise TypeError("coherence matrix checkpoint is missing payloads")
        for payload in payloads:
            if not isinstance(payload, dict):
                raise TypeError("coherence matrix checkpoint payload is invalid")
            self._append_payload(payload)

    def _finalized_payload(self) -> dict[str, Any]:
        if not self.payloads:
            raise RuntimeError("cannot finalize an empty coherence-matrix accumulator")
        first = self.payloads[0]
        counts = np.asarray([int(item["n_traj"]) for item in self.payloads])
        total = int(np.sum(counts))
        block_matrices = sum(
            np.asarray(item["time_blocks"]["matrix"]) * count
            for item, count in zip(self.payloads, counts, strict=True)
        ) / float(total)
        return self.analyser._summarize(
            per_trajectory=np.concatenate(
                [np.asarray(item["per_trajectory_matrix"]) for item in self.payloads],
                axis=0,
            ),
            per_trajectory_mean=np.concatenate(
                [
                    np.asarray(item["per_trajectory_mean_amplitude"])
                    for item in self.payloads
                ],
                axis=0,
            ),
            block_matrices=block_matrices,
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


def _block_boundaries(n_samples: int, requested: int, minimum: int) -> np.ndarray:
    maximum = max(1, n_samples // minimum)
    count = min(requested, maximum)
    return np.linspace(0, n_samples, count + 1, dtype=int)


def _resolved_channel_count(config: CoherenceMatrixConfig) -> int | None:
    """Channel count of the configured selection, or None when unresolved."""
    if config.modes is None:
        return None
    return len(config.modes)


def _time_streaming_declaration(
    config: CoherenceMatrixConfig,
    *,
    resolved_channels: int | None = None,
) -> TimeStreamingDeclaration:
    """Bounded-state facts of the coherence-matrix time consumer.

    The state is one complex amplitude sum and one complex
    ``n_modes x n_modes`` matrix sum per trajectory, each with its Neumaier
    compensation term and each repeated for the statistical segments of
    ``time_blocks`` (§7.1). The segmentation divides the *valid* record into
    ``floor(k * S / K)`` samples through the existing block boundaries, so it
    needs the final length: a possible early stop is not compatible with it and
    the declaration says so instead of segmenting a truncated record.

    ``modes=None`` has no configuration channel count; the *final* declaration
    resolved against the input schema supplies ``resolved_channels`` (every
    incoming channel) and sizes the ``O(A^2)`` matrix accumulators from it.
    Without a schema the declaration stays unresolved (zero channels), so the
    planner refuses to guess a one-channel state.

    The state is counted array by array from
    :class:`~.coherence_matrix_stream.CoherenceMatrixTimeState`. On the backend
    (complex128): the amplitude sum and its Neumaier partner ``2*A*16``, the
    matrix sum and its partner ``2*A^2*16`` and the per-segment matrix sums and
    their partners ``2*K*A^2*16``, i.e. ``32*(A + (1 + K)*A^2)`` per
    trajectory. On the host: the 64-bit sample count ``8`` per trajectory and
    the per-segment counts and boundaries ``8*(2*K + 1)`` of the point.
    """
    blocks = int(config.time_blocks)
    count_itemsize = int(np.dtype(np.int64).itemsize)
    complex_itemsize = int(np.dtype(np.complex128).itemsize)
    n_modes = _resolved_channel_count(config)
    if n_modes is None:
        n_modes = None if resolved_channels is None else int(resolved_channels)
        if not n_modes:
            return TimeStreamingDeclaration(
                max_lookahead_samples=0,
                real_channels=0,
                statistical_blocks=blocks,
                retains_covariance=True,
                state_bytes_per_trajectory=0,
                state_bytes_per_point=0,
                host_state_bytes_per_trajectory=0,
                host_state_bytes_per_point=0,
                sampling_stride=None,
                supports_early_termination=False,
                requires_known_length=True,
            )
    # Per trajectory: the amplitude sum and the matrix sum with their Neumaier
    # compensation terms (complex128) for the whole record and for every
    # statistical segment.
    per_trajectory = 2 * complex_itemsize * (
        n_modes + (1 + blocks) * n_modes * n_modes
    )
    # Per point: the segment boundaries; the host side adds the per-segment
    # counts and the per-trajectory sample counts.
    return TimeStreamingDeclaration(
        max_lookahead_samples=0,
        real_channels=n_modes,
        statistical_blocks=blocks,
        retains_covariance=True,
        state_bytes_per_trajectory=int(per_trajectory),
        state_bytes_per_point=0,
        host_state_bytes_per_trajectory=count_itemsize,
        host_state_bytes_per_point=count_itemsize * (2 * blocks + 1),
        sampling_stride=None,
        supports_early_termination=False,
        requires_known_length=True,
    )


def _hermitian(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    return (matrix + matrix.conj().T) / 2.0


def _normalized_matrix(matrix: np.ndarray, tolerance: float) -> np.ndarray | None:
    trace = float(np.real(np.trace(matrix)))
    if not np.isfinite(trace) or trace <= tolerance:
        return None
    return matrix / trace


def _matrix_metrics(matrix: np.ndarray, tolerance: float) -> dict[str, Any]:
    raw = np.asarray(matrix, dtype=complex)
    scale = max(float(np.linalg.norm(raw)), tolerance)
    residual = float(np.linalg.norm(raw - raw.conj().T) / scale)
    matrix = _hermitian(raw)
    eigenvalues = np.linalg.eigvalsh(matrix)
    trace = float(np.real(np.sum(eigenvalues)))
    if not np.isfinite(trace) or trace <= tolerance:
        normalized_eigenvalues = np.full(eigenvalues.shape, np.nan)
        purity = effective_rank = entropy = principal = math.nan
    else:
        normalized_eigenvalues = np.clip(eigenvalues / trace, 0.0, None)
        total = float(np.sum(normalized_eigenvalues))
        if total > 0.0:
            normalized_eigenvalues /= total
        purity = float(np.sum(normalized_eigenvalues**2))
        effective_rank = 1.0 / purity if purity > 0.0 else math.nan
        positive = normalized_eigenvalues > 0.0
        entropy = float(
            -np.sum(
                normalized_eigenvalues[positive]
                * np.log(normalized_eigenvalues[positive])
            )
        )
        principal = float(np.max(normalized_eigenvalues))
    return {
        "eigenvalues": eigenvalues,
        "normalized_eigenvalues": normalized_eigenvalues,
        "trace": trace,
        "purity": purity,
        "effective_rank": effective_rank,
        "spectral_entropy": entropy,
        "principal_fraction": principal,
        "minimum_eigenvalue": float(np.min(eigenvalues)),
        "hermiticity_residual": residual,
    }


def _purity_jackknife(
    per_trajectory: np.ndarray,
    matrix: np.ndarray,
    estimate: float,
    tolerance: float,
    confidence_level: float,
) -> dict[str, Any]:
    count = int(per_trajectory.shape[0])
    leave_one_out = (count * matrix[None, :, :] - per_trajectory) / (count - 1)
    values = np.asarray(
        [_matrix_metrics(item, tolerance)["purity"] for item in leave_one_out]
    )
    mean = float(np.mean(values))
    sem = float(math.sqrt((count - 1) / count * np.sum((values - mean) ** 2)))
    corrected = float(count * estimate - (count - 1) * mean)
    z = NormalDist().inv_cdf((1.0 + confidence_level) / 2.0)
    lower_bound = 1.0 / per_trajectory.shape[1]
    interval = np.asarray(
        [max(lower_bound, estimate - z * sem), min(1.0, estimate + z * sem)]
    )
    return {
        "purity_sem": sem,
        "purity_ci": interval,
        "purity_jackknife_bias_corrected": corrected,
    }
