"""Plan-only JSON report of one SDE job.

:func:`build_plan_report` runs the real :func:`~.builder.build_execution_plan`
with an injected resource snapshot and the real plugin declarations, and returns
the manifest of §4.2 of the task book as plain JSON-compatible data;
:func:`plan_json` serializes it. It is a *planning* entry: it never calls the
integrator, never draws a random number, never builds an index of the whole
time axis and never starts a job. The plan it returns is the same object the
engine plans with, so the report cannot drift from the engine's decision.
"""

from __future__ import annotations

import json
from typing import Any

from .builder import (
    DEFAULT_STORAGE_PROVIDER,
    build_execution_plan,
    capability_available,
)
from .memory import _analyzer_capabilities, _backend_name, _real_dtype
from .plans import PLANNER_VERSION, SDEExecutionPlan

__all__ = ["build_plan_report", "plan_json"]


def build_plan_report(
    *,
    config: Any,
    grid: Any | None = None,
    model: Any,
    backend: Any,
    integrator: Any,
    analysers: dict[str, Any],
    observers: dict[str, Any] | None = None,
    resources: Any | None = None,
    device_memory: tuple[int, int] | None = None,
    product_graph: Any | None = None,
    job: str | None = None,
    storage_provider: Any = DEFAULT_STORAGE_PROVIDER,
    checkpoint: Any | None = None,
) -> dict[str, Any]:
    """Return the plan-only JSON report of one SDE job.

    The report is the plan payload plus the capability records it was decided
    from: the backend, integrator and analyser declarations, the RNG recovery
    level of the backend, the writer capability of the storage provider and the
    planner version. Nothing here runs the job.
    """
    plan = build_execution_plan(
        config=config,
        grid=grid,
        model=model,
        backend=backend,
        integrator=integrator,
        analysers=analysers,
        observers=observers,
        resources=resources,
        device_memory=device_memory,
        product_graph=product_graph,
        job=job,
        storage_provider=storage_provider,
        checkpoint=checkpoint,
    )
    return _report_payload(
        plan,
        job=job,
        config=config,
        model=model,
        backend=backend,
        integrator=integrator,
        analysers=analysers,
        observers=observers,
        storage_provider=storage_provider,
    )


def plan_json(
    *,
    config: Any,
    grid: Any | None = None,
    model: Any,
    backend: Any,
    integrator: Any,
    analysers: dict[str, Any],
    observers: dict[str, Any] | None = None,
    resources: Any | None = None,
    device_memory: tuple[int, int] | None = None,
    product_graph: Any | None = None,
    job: str | None = None,
    storage_provider: Any = DEFAULT_STORAGE_PROVIDER,
    checkpoint: Any | None = None,
    indent: int | None = 2,
) -> str:
    """Serialize the plan-only report of one SDE job into JSON."""
    report = build_plan_report(
        config=config,
        grid=grid,
        model=model,
        backend=backend,
        integrator=integrator,
        analysers=analysers,
        observers=observers,
        resources=resources,
        device_memory=device_memory,
        product_graph=product_graph,
        job=job,
        storage_provider=storage_provider,
        checkpoint=checkpoint,
    )
    return json.dumps(report, indent=indent, sort_keys=True, allow_nan=False)


def _report_payload(
    plan: SDEExecutionPlan,
    *,
    job: str | None,
    config: Any,
    model: Any,
    backend: Any,
    integrator: Any,
    analysers: dict[str, Any],
    observers: dict[str, Any] | None,
    storage_provider: Any,
) -> dict[str, Any]:
    """Assemble the §4.2 manifest from one resolved plan and its declarations."""
    time_plan = plan.time_plan
    tile_intervals = plan.tile_intervals
    batch_ranges = plan.trajectory_batch_intervals
    scan_tail = tile_intervals[-1][1] - tile_intervals[-1][0]
    batch_tail = batch_ranges[-1][1] - batch_ranges[-1][0]
    return {
        "planner_version": PLANNER_VERSION,
        "job": job,
        "request": {
            "time_streaming": plan.time_streaming_requested,
            "trajectory_batching": str(getattr(config, "trajectory_batching", "auto")),
            "trajectory_batch_size": getattr(config, "trajectory_batch_size", None),
            "rng_group_size": int(getattr(config, "rng_group_size", 1)),
            "adaptive": bool(getattr(config, "adaptive", False)),
            "analysis_stride": plan.analysis_stride,
            "trajectory_output": (
                None
                if getattr(config, "trajectory_output", None) is None
                else {
                    "stride": int(config.trajectory_output.stride),
                    "modes": getattr(config.trajectory_output, "modes", None),
                }
            ),
            "record_modes": getattr(config, "record_modes", None),
        },
        "strategy": {
            "time_streaming": plan.time_streaming_resolved,
            "analysis_scope": plan.analysis_scope,
            "rng_strategy": plan.rng_strategy,
            "blockers": (
                [] if time_plan is None else [b.to_dict() for b in time_plan.blockers]
            ),
            "missing_capabilities": sorted(
                {
                    blocker.missing_capability
                    for blocker in (() if time_plan is None else time_plan.blockers)
                    if blocker.missing_capability
                }
            ),
            "checkpoint": (
                None if plan.checkpoint_plan is None else plan.checkpoint_plan.to_dict()
            ),
            "blocked_products": sorted(
                {
                    product
                    for blocker in (() if time_plan is None else time_plan.blockers)
                    for product in blocker.products
                }
            ),
        },
        "dimensions": {
            "scan": {
                "scan_size": plan.scan_size,
                "scan_shape": list(plan.scan_shape),
                "tile_size": plan.scan_tile_size,
                "tile_count": plan.tile_count,
                "tail_tile_size": scan_tail,
                "tile_lengths": [
                    int(stop - start) for start, stop in tile_intervals
                ],
                "tile_intervals": [
                    [int(start), int(stop)] for start, stop in tile_intervals
                ],
            },
            "trajectory": {
                "n_traj_per_point": plan.n_traj_per_point,
                "physical_batch_size": plan.trajectory_batch_size,
                "batch_count": plan.trajectory_batch_count,
                "tail_batch_size": batch_tail,
                "logical_rng_group_size": plan.logical_rng_group_size,
                "batch_intervals": [
                    [int(start), int(stop)] for start, stop in batch_ranges
                ],
            },
            "time": {
                "steps": plan.steps,
                "warmup_steps": plan.warmup_steps,
                "observation_steps": plan.observation_steps,
                "analysis_stride": plan.analysis_stride,
                "analysis_samples": plan.saved_samples,
                "trajectory_stride": plan.trajectory_stride,
                "trajectory_samples": plan.trajectory_samples,
                "chunk_steps": plan.chunk_steps,
                "time_chunk_steps": (
                    plan.chunk_steps
                    if time_plan is None
                    else time_plan.time_chunk_steps
                ),
                "time_chunk_count": (
                    None if time_plan is None else time_plan.time_chunk_count
                ),
                "tail_chunk_steps": (
                    None if time_plan is None else time_plan.last_chunk_steps
                ),
                "integration_call_limit": (
                    None if time_plan is None else time_plan.integration_call_limit
                ),
                "max_chunk_samples": (
                    None if time_plan is None else time_plan.max_chunk_samples
                ),
                "record_samples": (
                    None if time_plan is None else time_plan.record_samples
                ),
                "max_lag_samples": (
                    None if time_plan is None else time_plan.max_lag_samples
                ),
                "max_delay_steps": (
                    None if time_plan is None else time_plan.max_delay_steps
                ),
                "max_delay_chunks": (
                    None if time_plan is None else time_plan.max_delay_chunks
                ),
                "statistical_blocks": (
                    None if time_plan is None else time_plan.statistical_blocks
                ),
            },
        },
        "capabilities": {
            "backend": {
                "name": _backend_name(backend),
                "real_dtype": _real_dtype(backend)[0],
                "rng": _rng_capability(backend),
            },
            "integrator": {
                "name": type(integrator).__name__,
                "chunk_steps": plan.chunk_steps,
                "effective_chunk_steps": plan.effective_chunk_steps,
                "adaptive": _adaptive_capability(integrator),
            },
            "writer": _writer_capability_report(storage_provider),
            "model": {
                "name": str(getattr(model, "name", type(model).__name__)),
                "n_modes": int(getattr(model, "n_modes", 0)),
                "noise_dim": int(getattr(model, "noise_dim", 0)),
            },
            "noise": _noise_capability_report(model, integrator, backend),
            "observers": sorted((observers or {}).keys()),
            "analysers": {
                name: _analyser_capability_report(analyser)
                for name, analyser in sorted(analysers.items())
            },
        },
        "plan": plan.to_dict(),
    }


def _rng_capability(backend: Any) -> dict[str, Any]:
    """Return the backend's RNG recovery level as plain data."""
    from qphase.backend.rng_state import rng_capabilities

    capabilities = rng_capabilities(backend)
    return {
        "backend": capabilities.backend,
        "algorithm": capabilities.algorithm,
        "recoverability": capabilities.recoverability.value,
        "device": capabilities.device,
        "device_bound": bool(capabilities.device_bound),
        "state_format": capabilities.state_format,
        "state_version": capabilities.state_version,
        "notes": capabilities.notes,
    }


def _adaptive_capability(integrator: Any) -> bool:
    """Whether the integrator declares adaptive stepping."""
    query = getattr(integrator, "supports_adaptive_step", None)
    return bool(callable(query) and query())


def _noise_capability_report(
    model: Any, integrator: Any, backend: Any
) -> dict[str, Any]:
    """Return the physical noise convention the fused chunk entry declares."""
    from qphase_sde.numerics.noise_layout import (
        LOGICAL_GROUP_BLOCK,
        fused_chunk_noise_resolution,
    )

    layout, applies_scale, reason = fused_chunk_noise_resolution(
        integrator, model, backend
    )
    return {
        "fused_chunk_layout": str(layout),
        "fused_chunk_applies_scale": bool(applies_scale),
        # Where the ``sqrt(dt)`` scale is applied: inside the fused chunk entry
        # when the provider declared it, otherwise by the engine on the noise
        # buffer before the call. A plan says which one, so a change of the
        # multiplication place is visible in the plan rather than only in the
        # numbers it produces.
        "noise_scale_execution": "in_kernel" if applies_scale else "engine",
        "logical_group_block_layout": str(layout) == LOGICAL_GROUP_BLOCK,
        "fused_chunk_layout_reason": reason,
        "logical_stream": "SeedSequence[master_seed, point_index, group_index]/uint64",
    }


def _writer_capability_report(storage_provider: Any) -> dict[str, Any]:
    """Return the storage provider's incremental-write capability as data."""
    from qphase.data import incremental_capabilities

    try:
        capabilities = incremental_capabilities(storage_provider)
    except Exception as exc:  # noqa: BLE001 - a missing adapter is a blocker
        return {
            "provider_id": str(storage_provider),
            "incremental_write": False,
            "production_ready": False,
            "resume_positions": False,
            "available": False,
            "reason": f"capability query failed: {exc}",
        }
    return {
        "provider_id": capabilities.provider_id,
        "incremental_write": bool(capabilities.incremental_write),
        "production_ready": bool(capabilities.production_ready),
        "resume_positions": bool(capabilities.resume_positions),
        "max_open_writers": capabilities.max_open_writers,
        "max_pending_bytes": capabilities.max_pending_bytes,
        "available": capability_available(capabilities),
        "reason": capabilities.reason,
    }


def _analyser_capability_report(analyser: Any) -> dict[str, Any]:
    """Return one analyser's planner-visible declarations as data."""
    capabilities = _analyzer_capabilities(analyser)
    declaration = capabilities.time_streaming
    return {
        "preferred_location": str(capabilities.preferred_location),
        "requires_materialized_time_axis": bool(
            capabilities.requires_materialized_time_axis
        ),
        "supports_trajectory_batching": bool(capabilities.supports_trajectory_batching),
        "supports_time_streaming": bool(capabilities.supports_time_streaming),
        "supports_scan_tiling": bool(capabilities.supports_scan_tiling),
        "supports_masked_or_ragged": bool(capabilities.supports_masked_or_ragged),
        "deterministic_merge": bool(capabilities.deterministic_merge),
        "time_streaming": None
        if declaration is None
        else {
            "max_lookahead_samples": declaration.max_lookahead_samples,
            "real_channels": declaration.real_channels,
            "statistical_blocks": declaration.statistical_blocks,
            "retains_covariance": bool(declaration.retains_covariance),
            "state_bytes_per_trajectory": declaration.state_bytes_per_trajectory,
            "state_bytes_per_point": declaration.state_bytes_per_point,
            "host_state_bytes_per_trajectory": (
                declaration.host_state_bytes_per_trajectory
            ),
            "host_state_bytes_per_point": declaration.host_state_bytes_per_point,
            "sampling_stride": declaration.sampling_stride,
            "supports_early_termination": bool(declaration.supports_early_termination),
            "requires_known_length": bool(declaration.requires_known_length),
        },
    }
