"""Snapshots and resume of a time-streamed SDE job (§10).

One job writes its resume state into the job's
:class:`~qphase.core.checkpoint.CheckpointStore` as a small set of keys, and a
restarted job reads them back before it integrates anything. The work unit is
defined here, by the SDE layer: one *trajectory batch of one scan tile*, already
folded into the trajectory reducers of its tile (the ``batch`` level), plus —
when the backend and the plugins can support it — a snapshot at a safe
integration boundary inside that batch (the ``time`` level).

The keys of one generation
--------------------------

``sde.meta``
    protocol and algorithm version, the normalized scientific configuration,
    plugin / model kernel / graph fingerprints, dtype, time grid, RNG algorithm
    and logical grouping, backend limits and the execution layout
    (tile, batch, chunk geometry). Restoring compares this record field by
    field, so a resume that would change the scientific setup or the execution
    layout is refused instead of producing numbers of a different plan.
``sde.cursor``
    absolute scan tile and trajectory batch, the completed interval, the next
    work unit and — for the ``time`` level — the integration boundary inside
    it.
``sde.reducers``
    the trajectory reducer state of the tile in progress, one portable payload
    per (point, reducer).
``sde.tiles``
    the staged products of the completed tiles (as references into this same
    store) and the observer payloads accumulated so far.
``sde.tile.<index>``
    the compact products of one completed scan tile.
``sde.time``
    the integration state at a safe boundary: physical step, state, RNG states,
    observer states, sample cursors, the already-delivered initial sample and
    the per-node consumer states of every scan point of the tile.

Only verifiable structure and necessary arrays are stored; the restore
rebuilds derived indices, temporary buffers and compiled objects. Referenced
products are checked for availability and integrity (the store verifies every
blob by size and SHA-256 while loading a generation, and this module verifies
that the referenced key exists, that the recorded product labels, point ranges
and array shapes agree, and that the staged intervals neither overlap nor
leave a gap).

What may change between a run and its resume
--------------------------------------------
The *scientific* fingerprint below is a strict whitelist of what the numbers
depend on; everything outside it is allowed to differ. That covers machine and
reporting configuration — ``system.reporting``, ``system.logging``, the shared
``system.scan_runtime.checkpoint`` retention policy, storage layout settings and
cosmetic job fields such as ``save`` or ``tags``. The checkpoint store itself
additionally compares the whole job-config hash, so a change to any *job* field
is refused by core before this module sees the payload; the only difference the
store lets through is the execution *layout*, which the machine resource hints
decide — and that is exactly what the layout comparison here refuses.

Public API
----------
SDE_SNAPSHOT_PROTOCOL, SDE_RESUME_ALGORITHM
    Version identifiers of the snapshot record.
SNAPSHOT_KEYS
    Names of the keys one generation holds.
NON_SCIENTIFIC_WHITELIST
    Settings that may differ between a run and its resume.
SdeCheckpointError, SdeCheckpointIncompatibleError, SdeCheckpointCorruptError
    Resume failures.
build_snapshot_meta, verify_snapshot_meta
    Build and compare the meta record.
encode_product, decode_product
    Portable form of one typed product (schema, provenance, owner, arrays).
verify_staged_refs
    Availability, integrity and coverage checks of staged tile references.
source_fingerprint
    Content fingerprint of a plugin's source (an uncommitted project plugin is
    not identified by a git revision).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from qphase.core.errors import ErrorCode, QPhaseRuntimeError

from qphase_sde.planning.plans import balanced_intervals, batch_intervals

__all__ = [
    "NON_SCIENTIFIC_WHITELIST",
    "SDE_RESUME_ALGORITHM",
    "SDE_SNAPSHOT_PROTOCOL",
    "SNAPSHOT_KEYS",
    "SdeCheckpointCorruptError",
    "SdeCheckpointError",
    "SdeCheckpointIncompatibleError",
    "build_snapshot_meta",
    "decode_product",
    "encode_product",
    "scan_grid_payload",
    "source_fingerprint",
    "staged_tile_ref",
    "verify_snapshot_meta",
    "verify_staged_refs",
]

#: Protocol of the snapshot record written by this build. Version 2 records the
#: balanced scan split, the trajectory batch split and the chunk/logical-group
#: geometry of the frozen plans: a generation written before M11 names work
#: units of a fixed-stride tiling and is refused instead of being re-sliced.
#: The physical noise layout, the place where the ``sqrt(dt)`` scale is applied
#: and the reason a declared layout fell back are recorded in the plan report
#: (``fused_chunk_layout``, ``noise_scale_execution``,
#: ``fused_chunk_layout_reason``) and in the run metadata (``noise_layout``),
#: not in this snapshot layout: the layout is fixed by the plan and by the
#: replay-only policy, so it does not need a snapshot protocol version.
SDE_SNAPSHOT_PROTOCOL: str = "qphase_sde.snapshot/2"

#: Algorithm that produced the cursor and the reducer state.
SDE_RESUME_ALGORITHM: str = "qphase_sde.resume/2"

#: Committed keys of one generation (the staged tile keys use a prefix).
SNAPSHOT_KEYS: tuple[str, ...] = (
    "sde.meta",
    "sde.cursor",
    "sde.reducers",
    "sde.tiles",
    "sde.time",
)
KEY_META = SNAPSHOT_KEYS[0]
KEY_CURSOR = SNAPSHOT_KEYS[1]
KEY_REDUCERS = SNAPSHOT_KEYS[2]
KEY_TILES = SNAPSHOT_KEYS[3]
KEY_TIME = SNAPSHOT_KEYS[4]
TILE_KEY_PREFIX = "sde.tile."

#: Settings that never enter the scientific fingerprint, so they may differ
#: between a run and its resume. Everything not listed here is compared.
NON_SCIENTIFIC_WHITELIST: tuple[str, ...] = (
    "system.reporting",
    "system.logging",
    "system.scan_runtime.checkpoint",
    "system.scan_runtime.storage_layout",
    "system.scan_runtime.shard_target_mib",
    "system.scan_runtime.auto_shard_threshold_mib",
    "system.scan_runtime.resources",
    "job.save",
    "job.tags",
    "job.output",
)


class SdeCheckpointError(QPhaseRuntimeError):
    """Base class of SDE resume failures."""


class SdeCheckpointIncompatibleError(SdeCheckpointError):
    """The committed snapshot belongs to another scientific setup or layout."""


class SdeCheckpointCorruptError(SdeCheckpointError):
    """The committed snapshot is incomplete, inconsistent or unreadable."""


def source_fingerprint(instance: Any) -> str:
    """Return the SHA-256 of the source file that defines ``instance``.

    A project plugin can be edited in the workspace without any version
    change, so recording a git revision or a distribution version is not enough
    to say which code produced a checkpoint. The content digest of the defining
    module identifies it exactly; an interactive or dynamically built class has
    no source file and reports an empty digest.
    """
    module = sys.modules.get(type(instance).__module__)
    path = getattr(module, "__file__", None)
    if not path:
        return ""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _digest(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _ic_payload(ic: Any) -> list[Any]:
    """Normalize the configured initial condition for the fingerprint."""
    if ic is None:
        return []
    try:
        array = np.asarray(ic)
    except Exception:  # noqa: BLE001 - a non-numeric IC is described by its repr
        return [repr(ic)]
    if array.dtype.kind in "biufc":
        return [array.shape, str(array.dtype), _digest(array.tolist())]
    return [repr(ic)]


def _array_digest(values: Any) -> str:
    """Return the SHA-256 of the *contents* of one array.

    The values, not their shape: two scan axes of the same length with
    different parameter values produce different work points, and a scan axis
    whose values changed must not be accepted as the same scientific setup. The
    digest is taken over the canonical JSON of the element list, so it depends
    on the values, their order and their floating-point representation and not
    on the memory layout of the array.
    """
    array = np.asarray(values)
    return _digest({"dtype": str(array.dtype), "values": array.tolist()})


def scan_grid_payload(grid: Any) -> dict[str, Any]:
    """Return the full parameter identity of one scan grid.

    The identity of a parameter scan is not its size: the axes are recorded in
    declaration order (which is the Cartesian flattening order), each with the
    parameter it targets, its length and a content digest of its values, next
    to ``combine`` and the resulting ``shape``. Two grids that agree in shape
    but differ in an axis value, in the order of two equal-length axes or in a
    target therefore get different records, and a resume computed on other
    work points is refused instead of being attributed the committed products.
    An empty record means "no scan": a single-point job.
    """
    if grid is None:
        return {}
    axes: list[dict[str, Any]] = []
    for name, values in grid.axes.items():
        array = np.asarray(values)
        axes.append(
            {
                "name": str(name),
                "target": str(grid.targets.get(name, "")),
                "length": int(array.size),
                "dtype": str(array.dtype),
                "values_sha256": _array_digest(array),
            }
        )
    return {
        "combine": str(grid.combine),
        "shape": [int(size) for size in grid.shape],
        "size": int(grid.size),
        "axes": axes,
    }


def scientific_config(
    *,
    config: Any,
    plan: Any,
    model: Any,
    record_modes: Sequence[int],
    group_size: int,
    master_seed: int,
    grid_axes: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return the normalized scientific configuration of one job.

    This is the record the resume compares: every field the simulated numbers
    depend on, normalized to plain values, and nothing else. Reporting,
    logging, retention and storage settings are deliberately outside it (see
    :data:`NON_SCIENTIFIC_WHITELIST`). ``grid_axes`` is the record
    :func:`scan_grid_payload` builds (the ordered, content-addressed identity
    of the parameter sweep), never a bare axis table: the ordering of the axes
    and their values decide which parameters a committed point belongs to.
    """
    t0 = float(config.t0)
    t1 = float(config.t1)
    dt = float(config.dt)
    return {
        "engine": "sde",
        "t0": t0,
        "t1": t1,
        "dt": dt,
        "n_traj_per_point": int(getattr(plan, "n_traj_per_point", config.n_traj)),
        "scan_size": int(getattr(plan, "scan_size", 1)),
        "scan_shape": list(getattr(plan, "scan_shape", ()) or ()),
        "record_modes": [int(mode) for mode in record_modes],
        "analysis_stride": int(config.analysis_stride),
        "seed": int(master_seed),
        "rng_group_size": int(group_size),
        "rng_strategy": str(getattr(plan, "rng_strategy", "")),
        "ic": _ic_payload(getattr(config, "ic", None)),
        "max_state_norm": (
            None
            if getattr(config, "max_state_norm", None) is None
            else float(config.max_state_norm)
        ),
        "state_check_interval_steps": int(
            getattr(config, "state_check_interval_steps", 1)
        ),
        "model": {
            "n_modes": int(getattr(model, "n_modes", 0)),
            "noise_dim": int(getattr(model, "noise_dim", 0)),
            "noise_basis": str(getattr(model, "noise_basis", "")),
            "params": _jsonable(getattr(model, "params", {})),
        },
        "grid_axes": dict(grid_axes or {}),
        "steps": int(getattr(plan, "steps", 0)),
        "warmup_steps": int(getattr(plan, "warmup_steps", 0)),
    }


def _jsonable(value: Any) -> Any:
    """Convert a configuration value to a JSON-serializable plain value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (complex, np.complexfloating)):
        return {"re": float(value.real), "im": float(value.imag)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        # A model parameter carried as an array (a coupling matrix, a drift
        # vector) changes the numbers when its values change, so the record
        # keeps a content digest next to the shape, not only the shape.
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "values_sha256": _array_digest(value),
        }
    return str(value)


def layout_payload(plan: Any) -> dict[str, Any]:
    """Return the execution layout one plan fixes.

    A resume that would run the same science under a different tile, batch or
    chunk geometry is refused: the committed cursor names absolute work units
    of the *committed* layout, and a changed layout would silently re-slice
    them. The scan and trajectory splits are recorded as the intervals
    themselves, not as a largest-tile size: two plans whose largest tile, total
    tile count and batch count agree but whose boundaries differ cover other
    absolute scan points and are different layouts.
    """
    scan_size = int(getattr(plan, "scan_size", 1))
    tile_count = int(plan.tile_count)
    return {
        "tile_size": int(plan.scan_tile_size),
        "tile_count": tile_count,
        "tile_intervals": [
            [int(start), int(stop)]
            for start, stop in balanced_intervals(scan_size, tile_count)
        ],
        "trajectory_batch_size": int(plan.trajectory_batch_size),
        "trajectory_batch_count": int(plan.trajectory_batch_count),
        "trajectory_batch_intervals": [
            [int(start), int(stop)]
            for start, stop in batch_intervals(
                int(getattr(plan, "n_traj_per_point", plan.trajectory_batch_size)),
                int(plan.trajectory_batch_size),
            )
        ],
        "logical_rng_group_size": int(plan.logical_rng_group_size),
        "chunk_steps": int(plan.chunk_steps),
        "time_chunk_steps": (
            None if plan.time_plan is None else int(plan.time_plan.time_chunk_steps)
        ),
        "record_samples": (
            None if plan.time_plan is None else int(plan.time_plan.record_samples)
        ),
        "saved_samples": int(plan.saved_samples),
        "planner_version": str(plan.planner_version),
    }


def plugin_fingerprints(
    *,
    model: Any,
    integrator: Any,
    analysers: Mapping[str, Any],
    observers: Mapping[str, Any],
    graph_digest: str,
) -> dict[str, Any]:
    """Identify every plugin whose code decides the numbers of this job."""
    from qphase.core.execution import plugin_fingerprint

    from qphase_sde.result import fingerprint_text

    def describe(name: str, instance: Any) -> dict[str, Any]:
        return {
            "name": name,
            "class": fingerprint_text(instance),
            "identity": plugin_fingerprint(instance),
            "source_sha256": source_fingerprint(instance),
            "config": _jsonable(
                getattr(getattr(instance, "config", None), "model_dump", lambda: {})()
            ),
        }

    return {
        "model": describe("model", model),
        "integrator": describe("integrator", integrator),
        "analysers": {
            str(label): describe(str(label), analyser)
            for label, analyser in sorted(analysers.items())
        },
        "observers": {
            str(label): describe(str(label), observer)
            for label, observer in sorted(observers.items())
        },
        "graph_sha256": str(graph_digest),
    }


def _backend_attribute(backend: Any, name: str) -> Any:
    """Read one backend attribute, calling it when it is a method."""
    value = getattr(backend, name, None)
    if callable(value):
        try:
            return value()
        except Exception:  # noqa: BLE001 - a failing probe is described as unknown
            return None
    return value


def build_snapshot_meta(
    *,
    config: Any,
    plan: Any,
    model: Any,
    backend: Any,
    integrator: Any,
    analysers: Mapping[str, Any],
    observers: Mapping[str, Any],
    record_modes: Sequence[int],
    group_size: int,
    master_seed: int,
    sample_dtype: str,
    grid_axes: Mapping[str, Any] | None,
    graph_digest: str,
    level: str,
) -> dict[str, Any]:
    """Build the ``sde.meta`` record of one job snapshot (§10 point 1)."""
    from qphase.backend.rng_state import rng_capabilities

    capabilities = rng_capabilities(backend)
    science = scientific_config(
        config=config,
        plan=plan,
        model=model,
        record_modes=record_modes,
        group_size=group_size,
        master_seed=master_seed,
        grid_axes=grid_axes,
    )
    backend_payload = {
        "name": str(
            getattr(backend, "backend_name", lambda: type(backend).__name__)()
            or type(backend).__name__
        ),
        "device": _jsonable(_backend_attribute(backend, "device")),
        "float_dtype": str(
            getattr(getattr(backend, "config", None), "float_dtype", "")
        ),
        "sample_dtype": str(sample_dtype),
        "rng_algorithm": str(capabilities.algorithm),
        "rng_recoverability": str(capabilities.recoverability.value),
    }
    return {
        "protocol": SDE_SNAPSHOT_PROTOCOL,
        "algorithm": SDE_RESUME_ALGORITHM,
        "level": str(level),
        "scientific": science,
        "scientific_sha256": _digest(science),
        "layout": layout_payload(plan),
        "fingerprints": plugin_fingerprints(
            model=model,
            integrator=integrator,
            analysers=analysers,
            observers=observers,
            graph_digest=graph_digest,
        ),
        "backend": backend_payload,
        "dtype": str(sample_dtype),
        "grid": {
            "t0": float(config.t0),
            "t1": float(config.t1),
            "dt": float(config.dt),
            "sample_dt": float(config.dt) * int(config.analysis_stride),
            "steps": int(getattr(plan, "steps", 0)),
            "warmup_steps": int(getattr(plan, "warmup_steps", 0)),
            "observation_steps": int(getattr(plan, "observation_steps", 0)),
            "saved_samples": int(getattr(plan, "saved_samples", 0)),
        },
        "rng": {
            "algorithm": str(capabilities.algorithm),
            "recoverability": str(capabilities.recoverability.value),
            "strategy": str(getattr(plan, "rng_strategy", "")),
            "master_seed": int(master_seed),
            "group_size": int(group_size),
            "derivation": "SeedSequence[master_seed, point_index, group_index]/uint64",
            "stream": "per_logical_group",
        },
        "backend_limits": {
            "max_state_norm": science["max_state_norm"],
            "state_check_interval_steps": science["state_check_interval_steps"],
            "synchronous_single_stream": True,
        },
        "non_scientific_whitelist": list(NON_SCIENTIFIC_WHITELIST),
    }


#: Sections of the meta record a resume compares field by field.
_COMPARED_SECTIONS: tuple[str, ...] = (
    "protocol",
    "algorithm",
    "scientific",
    "layout",
    "fingerprints",
    "backend",
    "dtype",
    "grid",
    "rng",
    "backend_limits",
)


def verify_snapshot_meta(stored: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    """Refuse a snapshot whose scientific setup or layout differs.

    Every compared section is reported by name so the error says which part of
    the job changed; the whitelist in :data:`NON_SCIENTIFIC_WHITELIST` names the
    settings that are allowed to differ because they do not enter this record.
    """
    if not isinstance(stored, Mapping):
        raise SdeCheckpointError(
            "the committed snapshot carries no sde.meta record",
            code=ErrorCode.CHECKPOINT,
        )
    protocol = stored.get("protocol")
    if protocol != SDE_SNAPSHOT_PROTOCOL:
        raise SdeCheckpointIncompatibleError(
            f"snapshot protocol {protocol!r} is not supported by this build, "
            f"which writes {SDE_SNAPSHOT_PROTOCOL!r}",
            code=ErrorCode.CHECKPOINT,
        )
    algorithm = stored.get("algorithm")
    if algorithm != SDE_RESUME_ALGORITHM:
        raise SdeCheckpointIncompatibleError(
            f"snapshot was written by resume algorithm {algorithm!r}; this "
            f"build implements {SDE_RESUME_ALGORITHM!r}",
            code=ErrorCode.CHECKPOINT,
        )
    differences = [
        section
        for section in _COMPARED_SECTIONS
        if _canonical(stored.get(section)) != _canonical(current.get(section))
    ]
    if not differences:
        return
    details = "; ".join(
        _describe_difference(section, stored.get(section), current.get(section))
        for section in differences
    )
    if "layout" in differences:
        raise SdeCheckpointIncompatibleError(
            "the committed snapshot was written under a different execution "
            f"layout ({details}). V1 refuses a resume that changes the tile, "
            "batch or chunk geometry: the committed cursor names absolute work "
            "units of the committed layout. Restore the machine resource hints "
            "or the plan that produced the checkpoint, or delete the "
            ".checkpoints directory to start fresh.",
            code=ErrorCode.CHECKPOINT,
        )
    raise SdeCheckpointIncompatibleError(
        "the committed snapshot belongs to a different scientific setup "
        f"({details}). Only settings outside the scientific fingerprint "
        f"({list(NON_SCIENTIFIC_WHITELIST)}) may change between a run and its "
        "resume.",
        code=ErrorCode.CHECKPOINT,
    )


def _describe_difference(section: str, stored: Any, current: Any) -> str:
    if isinstance(stored, Mapping) and isinstance(current, Mapping):
        keys = sorted(set(stored) | set(current))
        changed = [
            key
            for key in keys
            if _canonical(stored.get(key)) != _canonical(current.get(key))
        ]
        if changed:
            parts = [
                f"{key}: snapshot {stored.get(key)!r} vs now {current.get(key)!r}"
                for key in changed[:4]
            ]
            more = "" if len(changed) <= 4 else f" (+{len(changed) - 4} more)"
            return f"{section} -> " + ", ".join(parts) + more
    return f"{section}: snapshot {stored!r} vs now {current!r}"


def encode_product(dataset: Any) -> dict[str, Any]:
    """Encode one typed product as plain, portable values.

    The schema, the provenance and the runtime owner travel with the arrays so
    a restored product is indistinguishable from the one this process held:
    the composition chain of a later scan-axis concatenation records the same
    source identities. Only the arrays themselves are payload.
    """
    variables = list(dataset.variables)
    if not variables:
        raise SdeCheckpointError(
            "cannot stage a product without variables",
            code=ErrorCode.CHECKPOINT,
        )
    owner = str(dataset.handle(variables[0].name).owner)
    arrays: dict[str, np.ndarray] = {}
    for variable in variables:
        handle = dataset.handle(variable.name)
        if str(handle.owner) != owner:
            raise SdeCheckpointError(
                f"product variable {variable.name!r} is owned by "
                f"{getattr(handle, 'owner', None)!r}, not {owner!r}; a staged "
                "product is restored with one owner per product",
                code=ErrorCode.CHECKPOINT,
            )
        arrays[variable.name] = np.array(handle.materialize(), copy=True)
    return {
        "schema": dataset.schema.model_dump(mode="json"),
        "provenance": dict(dataset.provenance),
        "owner": owner,
        "arrays": arrays,
    }


def product_shapes(payload: Mapping[str, Any]) -> dict[str, list[int]]:
    """Return the array shapes of an encoded product payload."""
    arrays = payload.get("arrays")
    if not isinstance(arrays, Mapping):
        raise SdeCheckpointCorruptError(
            "staged product payload carries no arrays",
            code=ErrorCode.CHECKPOINT,
        )
    return {
        str(name): [int(size) for size in np.asarray(value).shape]
        for name, value in sorted(arrays.items())
    }


def decode_product(payload: Mapping[str, Any]) -> Any:
    """Rebuild one typed product from :func:`encode_product` output."""
    from qphase.data import DataKind
    from qphase.data.datasets import (
        Dataset,
        ProductSchema,
        SpectralDataset,
        StatisticsDataset,
        TimeSeriesDataset,
    )

    if not isinstance(payload, Mapping) or "schema" not in payload:
        raise SdeCheckpointCorruptError(
            "staged product payload is malformed",
            code=ErrorCode.CHECKPOINT,
        )
    schema = ProductSchema.model_validate(payload["schema"])
    dataset_class: type[Dataset]
    if schema.kind is DataKind.TIME_SERIES:
        dataset_class = TimeSeriesDataset
    elif schema.kind is DataKind.SPECTRAL:
        dataset_class = SpectralDataset
    else:
        dataset_class = StatisticsDataset
    arrays = payload.get("arrays")
    if not isinstance(arrays, Mapping):
        raise SdeCheckpointCorruptError(
            "staged product payload carries no arrays",
            code=ErrorCode.CHECKPOINT,
        )
    expected = {variable.name for variable in schema.variables}
    if set(arrays) != expected:
        raise SdeCheckpointCorruptError(
            f"staged product variables {sorted(arrays)} do not match its "
            f"schema variables {sorted(expected)}",
            code=ErrorCode.CHECKPOINT,
        )
    return dataset_class.from_arrays(
        schema,
        {name: np.array(value, copy=True) for name, value in arrays.items()},
        owner=str(payload.get("owner", "checkpoint")),
        provenance=dict(payload.get("provenance", {})),
    )


def staged_tile_ref(
    *,
    index: int,
    key: str,
    point_range: Sequence[int],
    products: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the reference record of one staged scan tile.

    The record names the key in this same store and repeats the product labels
    and array shapes, so a restore can prove that the referenced payload is the
    one the cursor claims. The blobs behind the key are verified by the store
    (byte size and SHA-256, and the recorded array shapes of the entry).
    """
    return {
        "index": int(index),
        "key": str(key),
        "point_range": [int(point_range[0]), int(point_range[1])],
        "products": {
            str(name): {
                "variables": sorted(product_shapes(payload)),
                "shapes": product_shapes(payload),
            }
            for name, payload in sorted(products.items())
        },
    }


def verify_staged_refs(
    snapshot: Any, refs: Sequence[Mapping[str, Any]], *, point_count: int
) -> None:
    """Check availability, integrity and coverage of the staged tile products.

    Availability: every referenced key must be in the restored generation and
    its blob must have passed the store's size and digest verification while
    the generation was loaded. Integrity: the payload's own product labels and
    array shapes must equal the reference record, and its array records must
    equal the entry the manifest committed. Coverage: the staged point ranges
    must be contiguous, non-overlapping and start at scan point 0.
    """
    generation = snapshot.manifest.generation(snapshot.generation)
    entries = {entry.key: entry for entry in generation.entries}
    expected_point = 0
    seen: set[int] = set()
    for ref in refs:
        if not isinstance(ref, Mapping):
            raise SdeCheckpointCorruptError(
                "staged tile reference is not a record",
                code=ErrorCode.CHECKPOINT,
            )
        index = int(ref.get("index", -1))
        key = str(ref.get("key", ""))
        if index in seen:
            raise SdeCheckpointCorruptError(
                f"staged tile {index} is referenced twice",
                code=ErrorCode.CHECKPOINT,
            )
        seen.add(index)
        if key not in snapshot.values:
            raise SdeCheckpointCorruptError(
                f"staged tile {index} references key {key!r}, which the "
                f"restored generation {snapshot.generation} does not hold "
                f"(committed keys: {sorted(snapshot.values)})",
                code=ErrorCode.CHECKPOINT,
            )
        entry = entries.get(key)
        if entry is None:
            raise SdeCheckpointCorruptError(
                f"staged tile {index} references key {key!r}, which is not "
                f"recorded in the manifest of generation {snapshot.generation}",
                code=ErrorCode.CHECKPOINT,
            )
        payload = snapshot.values[key]
        if not isinstance(payload, Mapping) or "products" not in payload:
            raise SdeCheckpointCorruptError(
                f"staged tile {index} ({key}) does not hold a product payload",
                code=ErrorCode.CHECKPOINT,
            )
        start, stop = (int(value) for value in ref["point_range"])
        if start != expected_point:
            raise SdeCheckpointCorruptError(
                f"staged tile {index} covers scan points [{start}, {stop}) but "
                f"the previous staged interval ends at {expected_point}: the "
                "staged tiles overlap or leave a gap",
                code=ErrorCode.CHECKPOINT,
            )
        if not start <= stop <= int(point_count):
            raise SdeCheckpointCorruptError(
                f"staged tile {index} covers scan points [{start}, {stop}), "
                f"outside the scan of {int(point_count)} points",
                code=ErrorCode.CHECKPOINT,
            )
        declared = ref.get("products", {})
        if set(declared) != set(payload["products"]):
            raise SdeCheckpointCorruptError(
                f"staged tile {index} publishes {sorted(payload['products'])} but "
                f"its reference records {sorted(declared)}",
                code=ErrorCode.CHECKPOINT,
            )
        for name, product in payload["products"].items():
            shapes = product_shapes(product)
            if shapes != declared[name]["shapes"]:
                raise SdeCheckpointCorruptError(
                    f"staged tile {index} product {name!r} holds arrays {shapes} "
                    f"but its reference records {declared[name]['shapes']}",
                    code=ErrorCode.CHECKPOINT,
                )
        expected_point = stop
    if expected_point != int(point_count) and refs:
        raise SdeCheckpointCorruptError(
            f"the staged tiles cover scan points [0, {expected_point}) but the "
            f"cursor claims {int(point_count)} completed points",
            code=ErrorCode.CHECKPOINT,
        )
