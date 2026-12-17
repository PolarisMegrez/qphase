"""Liveness-based device and host budget of one SDE plan.

The budget is a decomposition of the peak working set into the objects that are
alive *at the same time*, per execution stage. Objects that were released
before a stage starts, or that are known to share one underlying buffer, are
counted once; stages are not summed — the peak is the largest stage.
:func:`chunk_working_entries` builds the per-scan-point objects of one
trajectory batch, and :func:`build_memory_budget` lays out every stage of the
run from those entries.

Two orders of magnitude are kept apart on purpose: ``materialized_record_bytes``
is what the full-record reference path would need for the same batch
(``B·N·D`` complex numbers), while the streaming working set is
``B·U·D`` with the chunk sample count ``U`` and stays independent of the total
observed steps. A plan reports both, and never presents the bounded working set
as the measured run-time peak.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "MemoryBudget",
    "MemoryEntry",
    "MemoryStage",
    "build_memory_budget",
    "chunk_working_entries",
]

#: Memory sources of §8.1 of the task book.
INTEGRATION = "integration"
RNG = "rng"
INPUT_HISTORY = "input_history"
CHUNK_ANALYSIS = "chunk_analysis"
STATISTICS = "statistics"
PRODUCTS = "products"
RESERVE = "reserve"

#: Bytes reserved per live generator handle: a NumPy PCG64 bit-generator state
#: is a small dictionary of ints and one buffered 32-bit word.
_GENERATOR_STATE_BYTES = 256


@dataclass(frozen=True)
class MemoryEntry:
    """One simultaneously live object of a stage, at one memory location."""

    source: str
    item: str
    device_bytes: int = 0
    host_bytes: int = 0
    estimated: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible entry metadata."""
        return asdict(self)


@dataclass(frozen=True)
class MemoryStage:
    """The objects alive at one point of the run."""

    name: str
    entries: tuple[MemoryEntry, ...]

    @property
    def device_bytes(self) -> int:
        """Device bytes simultaneously live in this stage."""
        return sum(entry.device_bytes for entry in self.entries)

    @property
    def host_bytes(self) -> int:
        """Host bytes simultaneously live in this stage."""
        return sum(entry.host_bytes for entry in self.entries)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible stage metadata."""
        return {
            "name": self.name,
            "device_bytes": self.device_bytes,
            "host_bytes": self.host_bytes,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class MemoryBudget:
    """Device and host decomposition of one plan's estimated peak.

    ``device_peak_bytes``/``host_peak_bytes`` are the largest simultaneously
    live sums over the stages and equal the peak the planner decided with. The
    cache-pool columns are the part of the configured budget that stays
    unassigned (memory pool, JIT, framework, fragmentation); they are reported
    next to the tables and never added to them.
    """

    backend: str
    stages: tuple[MemoryStage, ...]
    device_peak_bytes: int
    host_peak_bytes: int
    peak_stage: str
    device_budget_bytes: int | None
    host_budget_bytes: int | None
    device_cache_pool_bytes: int | None
    host_cache_pool_bytes: int | None
    bounded_working_bytes: int
    materialized_record_bytes: int
    materialized_scan_bytes: int
    working_set_per_tile_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible budget metadata."""
        return {
            "backend": self.backend,
            "device_peak_bytes": self.device_peak_bytes,
            "host_peak_bytes": self.host_peak_bytes,
            "peak_stage": self.peak_stage,
            "device_budget_bytes": self.device_budget_bytes,
            "host_budget_bytes": self.host_budget_bytes,
            "device_cache_pool_bytes": self.device_cache_pool_bytes,
            "host_cache_pool_bytes": self.host_cache_pool_bytes,
            "device_reserve_bytes": self._reserve("device"),
            "host_reserve_bytes": self._reserve("host"),
            "bounded_working_bytes": self.bounded_working_bytes,
            "materialized_record_bytes": self.materialized_record_bytes,
            "materialized_scan_bytes": self.materialized_scan_bytes,
            "working_set_per_tile_bytes": self.working_set_per_tile_bytes,
            "stages": [stage.to_dict() for stage in self.stages],
        }

    def _reserve(self, location: str) -> int:
        total = 0
        for stage in self.stages:
            for entry in stage.entries:
                if entry.source != RESERVE:
                    continue
                total += (
                    entry.device_bytes if location == "device" else entry.host_bytes
                )
        return total

    def stage(self, name: str) -> MemoryStage:
        """Return one named stage."""
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(f"the budget has no stage named {name!r}")

    def entry(self, item: str) -> MemoryEntry:
        """Return the entry with one item name (from the peak-chunk stage)."""
        for stage in self.stages:
            for entry in stage.entries:
                if entry.item == item:
                    return entry
        raise KeyError(f"the budget has no entry named {item!r}")


def chunk_working_entries(
    *,
    backend_name: str,
    batch_size: int,
    time_chunk_steps: int,
    record_samples: int,
    n_record_modes: int,
    noise_dim: int,
    complex_itemsize: int,
    real_itemsize: int,
    group_size: int,
    streamed: bool,
    history_samples: int = 0,
    chunk_real_channels: int = 0,
    statistics_channels: int = 0,
    statistical_blocks: int = 1,
    retains_covariance: bool = False,
    state_bytes_per_trajectory: int = 0,
    state_bytes_per_point: int = 0,
) -> tuple[MemoryEntry, ...]:
    """Return the simultaneously live working objects of one scan point.

    The entries of one trajectory batch of one scan point: ``B`` is the
    physical batch size, ``C`` the chunk's integration steps, ``U`` the chunk's
    sample count, ``D`` the recorded complex amplitude columns, ``Z`` the noise
    dimension, ``A`` the real observation channels, ``K`` the statistical
    segment count and ``L`` the lookahead history.

    A materialized run reports exactly the three objects the legacy estimate
    counted (state workspace, standard-normal block and the recorded
    amplitude); a time-streamed run itemizes the chunk record, the history and
    the chunk-analysis temporaries it declares, so the bounded working set is
    visible instead of hidden inside one number.
    """
    device = backend_name == "cupy"
    batch = int(batch_size)
    complex_bytes = int(complex_itemsize)
    real_bytes = int(real_itemsize)

    def place(nbytes: int, item: str, source: str, note: str = "") -> MemoryEntry:
        return MemoryEntry(
            source=source,
            item=item,
            device_bytes=nbytes if device else 0,
            host_bytes=0 if device else nbytes,
            note=note,
        )

    entries: list[MemoryEntry] = [
        place(
            2 * batch * n_record_modes * complex_bytes,
            "integration.state_current_next",
            INTEGRATION,
            "current and next amplitude state of the batch",
        ),
        place(
            batch * n_record_modes * complex_bytes,
            "integration.step_workspace",
            INTEGRATION,
            "solver working array and temporary step buffer",
        ),
        place(
            batch * time_chunk_steps * noise_dim * real_bytes,
            "rng.noise_normal",
            RNG,
            "B*C*Z standard-normal deviates of one fused chunk",
        ),
        place(
            batch * record_samples * n_record_modes * complex_bytes,
            "input_history.record",
            INPUT_HISTORY,
            (
                "chunk record B*U*D"
                if streamed
                else "recorded amplitude B*N*D of the whole record"
            ),
        ),
    ]
    if not streamed:
        # The materialized path counts the analyser workspace as one declared
        # number, so the working entries above are exactly the legacy
        # per-point total and the budget decomposes it without new terms.
        return tuple(entries)

    entries.append(
        place(
            batch * n_record_modes * complex_bytes,
            "input_history.tail_protection",
            INPUT_HISTORY,
            "copy of the last state that the next chunk may overwrite",
        )
    )
    if history_samples:
        entries.append(
            place(
                batch * history_samples * n_record_modes * complex_bytes,
                "input_history.lookahead_history",
                INPUT_HISTORY,
                "B*L*D retained lookahead samples",
            )
        )
    groups = max(1, math.ceil(batch / max(1, group_size)))
    entries.append(
        place(
            time_chunk_steps * min(batch, max(1, group_size)) * noise_dim * real_bytes,
            "rng.group_scatter_temp",
            RNG,
            "non-contiguous per-group fill: one temporary of the group shape",
        )
    )
    entries.append(
        place(
            groups * _GENERATOR_STATE_BYTES,
            "rng.generator_state",
            RNG,
            "live logical-group generator handles of one scan point",
        )
    )
    if chunk_real_channels:
        entries.append(
            place(
                batch * record_samples * chunk_real_channels * real_bytes,
                "chunk_analysis.real_channels",
                CHUNK_ANALYSIS,
                "B*U*A real observation channels of one chunk",
            )
        )
        entries.append(
            place(
                batch * record_samples * chunk_real_channels * real_bytes,
                "chunk_analysis.expression_temporaries",
                CHUNK_ANALYSIS,
                "products and conjugates of one real-channel expression",
            )
        )
        entries.append(
            place(
                batch * chunk_real_channels * real_bytes,
                "chunk_analysis.reduction_accumulators",
                CHUNK_ANALYSIS,
                "B*A per-chunk reduction accumulators",
            )
        )
    if statistics_channels:
        entries.append(
            place(
                batch * statistics_channels * statistical_blocks * real_bytes,
                "statistics.per_trajectory_state",
                STATISTICS,
                "O(B*A*K) per-trajectory, per-segment accumulators",
            )
        )
        if retains_covariance:
            entries.append(
                place(
                    batch * statistics_channels * statistics_channels * real_bytes,
                    "statistics.covariance",
                    STATISTICS,
                    "O(B*A*A) covariance accumulator",
                )
            )
    if state_bytes_per_trajectory:
        entries.append(
            place(
                batch * state_bytes_per_trajectory,
                "statistics.declared_trajectory_state",
                STATISTICS,
                "cross-chunk state declared per trajectory",
            )
        )
    if state_bytes_per_point:
        entries.append(
            place(
                state_bytes_per_point,
                "statistics.declared_point_state",
                STATISTICS,
                "cross-chunk state declared per scan point",
            )
        )
    return tuple(entries)


def build_memory_budget(
    *,
    backend_name: str,
    working_entries: tuple[MemoryEntry, ...],
    tile_size: int,
    analyser_device_bytes: int = 0,
    analyser_host_bytes: int = 0,
    deferred_device_bytes: int = 0,
    deferred_host_bytes: int = 0,
    retained_host_trajectory_bytes: int = 0,
    device_reserve_bytes: int = 0,
    host_reserve_bytes: int = 0,
    device_budget_bytes: int | None = None,
    host_budget_bytes: int | None = None,
    materialized_record_bytes: int = 0,
    materialized_scan_bytes: int = 0,
) -> MemoryBudget:
    """Lay out every stage of the run from the per-point working entries.

    ``analyser_*_bytes`` are the per-tile analyser workspace numbers the
    planner decided with, ``deferred_*`` the post-merge products and their
    final-phase workspace, and ``retained_host_trajectory_bytes`` the retained
    trajectory product of a cupy job that is kept on the host.
    """
    tile = max(1, int(tile_size))

    def scaled(entries: tuple[MemoryEntry, ...], factor: int) -> list[MemoryEntry]:
        return [
            MemoryEntry(
                source=entry.source,
                item=entry.item,
                device_bytes=entry.device_bytes * factor,
                host_bytes=entry.host_bytes * factor,
                estimated=entry.estimated,
                note=entry.note,
            )
            for entry in entries
        ]

    reserve = MemoryEntry(
        source=RESERVE,
        item="reserve",
        device_bytes=device_reserve_bytes,
        host_bytes=host_reserve_bytes,
        estimated=True,
        note=(
            "configured reserve of the budget: pool, JIT, framework, "
            "fragmentation and unforeseen temporaries"
        ),
    )
    analyser = MemoryEntry(
        source=CHUNK_ANALYSIS,
        item="analysis.analyser_workspace",
        device_bytes=analyser_device_bytes,
        host_bytes=analyser_host_bytes,
        estimated=True,
        note=(
            "per-tile analyser workspace as declared by the analysers "
            "(includes their retained state)"
        ),
    )
    deferred = MemoryEntry(
        source=PRODUCTS,
        item="products.deferred",
        device_bytes=deferred_device_bytes,
        host_bytes=deferred_host_bytes,
        estimated=True,
        note="merged tile products plus the final-phase analyser workspace",
    )
    retained_trajectory = MemoryEntry(
        source=PRODUCTS,
        item="products.retained_trajectory",
        device_bytes=0,
        host_bytes=retained_host_trajectory_bytes,
        estimated=True,
        note="retained trajectory record kept on the host",
    )

    tile_working = scaled(working_entries, tile)
    advance = [entry for entry in tile_working if entry.source != STATISTICS]
    stages = (
        MemoryStage(
            name="advance",
            entries=tuple(
                [entry for entry in advance if entry.source in {INTEGRATION, RNG}]
                + [reserve]
            ),
        ),
        MemoryStage(
            name="chunk_analysis",
            entries=tuple(
                [
                    *tile_working,
                    analyser,
                    deferred,
                    retained_trajectory,
                    reserve,
                ]
            ),
        ),
        MemoryStage(
            name="batch_finalize",
            entries=tuple(
                [entry for entry in tile_working if entry.source == STATISTICS]
                + [analyser, deferred, retained_trajectory, reserve]
            ),
        ),
        MemoryStage(
            name="scan_finalize",
            entries=tuple([deferred, retained_trajectory, reserve]),
        ),
    )
    device_peak = max(stage.device_bytes for stage in stages)
    host_peak = max(stage.host_bytes for stage in stages)
    peak_stage = max(
        stages, key=lambda stage: max(stage.device_bytes, stage.host_bytes)
    ).name
    return MemoryBudget(
        backend=backend_name,
        stages=stages,
        device_peak_bytes=device_peak,
        host_peak_bytes=host_peak,
        peak_stage=peak_stage,
        device_budget_bytes=device_budget_bytes,
        host_budget_bytes=host_budget_bytes,
        device_cache_pool_bytes=(
            None
            if device_budget_bytes is None
            else max(0, device_budget_bytes - device_peak)
        ),
        host_cache_pool_bytes=(
            None if host_budget_bytes is None else max(0, host_budget_bytes - host_peak)
        ),
        bounded_working_bytes=max(
            stage.device_bytes + stage.host_bytes for stage in stages
        ),
        materialized_record_bytes=materialized_record_bytes,
        materialized_scan_bytes=materialized_scan_bytes,
        working_set_per_tile_bytes=sum(
            entry.device_bytes + entry.host_bytes for entry in working_entries
        )
        * tile,
    )
