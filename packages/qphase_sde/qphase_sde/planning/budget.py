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

#: Multiplier applied on top of a backend's declared RNG handle footprint. The
#: declaration is the backend's own measurement or bound
#: (:meth:`qphase.backend.rng_state.rng_handle_footprint`); the factor covers
#: allocator granularity and driver-side bookkeeping around one generator.
_RNG_HANDLE_SAFETY_FACTOR = 2


@dataclass(frozen=True)
class MemoryEntry:
    """One simultaneously live object of a stage, at one memory location.

    ``per_point`` entries are alive once per scan point of the current tile and
    are therefore multiplied by the tile size in every stage. An entry that is
    allocated once and filled sequentially for the points of the tile — the
    per-group ``randn_into`` fallback temporary, the column-mapping copy of one
    point's chunk — is billed once (``per_point=False``).
    """

    source: str
    item: str
    device_bytes: int = 0
    host_bytes: int = 0
    estimated: bool = True
    note: str = ""
    per_point: bool = True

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
    ``*_budget_headroom_bytes`` columns are planning arithmetic — the part of
    the configured budget that stays unassigned to any planned object (pool,
    JIT, framework, fragmentation). They are **not** a measurement of a cache
    pool: what an allocator really holds is only known from a real run (the
    CuPy measurement in the M3b evidence); they are reported next to the tables
    and never added to them.
    """

    backend: str
    stages: tuple[MemoryStage, ...]
    device_peak_bytes: int
    host_peak_bytes: int
    peak_stage: str
    device_budget_bytes: int | None
    host_budget_bytes: int | None
    device_budget_headroom_bytes: int | None
    host_budget_headroom_bytes: int | None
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
            "device_budget_headroom_bytes": self.device_budget_headroom_bytes,
            "host_budget_headroom_bytes": self.host_budget_headroom_bytes,
            "device_reserve_bytes": self._reserve("device"),
            "host_reserve_bytes": self._reserve("host"),
            "bounded_working_bytes": self.bounded_working_bytes,
            "materialized_record_bytes": self.materialized_record_bytes,
            "materialized_scan_bytes": self.materialized_scan_bytes,
            "working_set_per_tile_bytes": self.working_set_per_tile_bytes,
            "stages": [stage.to_dict() for stage in self.stages],
        }

    def _reserve(self, location: str) -> int:
        """Return the configured reserve at one location, counted once.

        The reserve is one budget of bytes, not one per stage: the same
        ``reserve`` entry is repeated in every stage it is live in, so summing
        over the stages would report it three or four times. Each distinct
        memory location (entry identity) is reported exactly once, and the
        number equals the reserve the planner decided with.
        """
        seen: set[tuple[str, str]] = set()
        total = 0
        for stage in self.stages:
            for entry in stage.entries:
                if entry.source != RESERVE:
                    continue
                identity = (entry.source, entry.item)
                if identity in seen:
                    continue
                seen.add(identity)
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
    n_model_modes: int = 0,
    n_saved_modes: int = 0,
    n_output_modes: int = 0,
    saved_call_samples: int = 0,
    published_samples: int = 0,
    history_tail_bytes: int = 0,
    history_lookahead_bytes: int = 0,
    chunk_real_channels: int = 0,
    statistics_channels: int = 0,
    statistical_blocks: int = 1,
    column_map_channels: int = 0,
    column_map_itemsize: int = 0,
    retains_covariance: bool = False,
    state_bytes_per_trajectory: int = 0,
    state_bytes_per_point: int = 0,
    host_state_bytes_per_trajectory: int = 0,
    host_state_bytes_per_point: int = 0,
    rng_handle_host_bytes: int = 0,
    rng_handle_device_bytes: int = 0,
    rng_handle_note: str = "",
    rng_group_block_layout: bool = False,
) -> tuple[MemoryEntry, ...]:
    """Return the simultaneously live working objects of one scan point.

    The entries of one trajectory batch of one scan point: ``B`` is the
    physical batch size, ``C`` the chunk's integration steps, ``U`` the chunk's
    sample count, ``D`` the recorded complex amplitude columns, ``Z`` the noise
    dimension, ``A`` the real observation channels, ``K`` the statistical
    segment count and ``L`` the lookahead history.

    The **integrator state** is sized by the model dimension (``n_model_modes``
    — the whole state a solver carries), while the record buffers are sized by
    the recorded column count (``n_record_modes``). A job that records one mode
    of a hundred-mode model therefore still pays for a hundred-mode state, and
    a published trajectory on a grid the analysis record cannot be resampled
    onto pays for its own record (``published_samples``) next to the analysis
    record instead of sharing it.

    A materialized run reports exactly the three objects the legacy estimate
    counted (state workspace, standard-normal block and the recorded
    amplitude); a time-streamed run itemizes the chunk record, the history and
    the chunk-analysis temporaries it declares, so the bounded working set is
    visible instead of hidden inside one number.

    ``rng_handle_*_bytes`` are the backend's declared footprint of one live
    generator handle (``qphase.backend.rng_state.rng_handle_footprint``); the
    handles of one scan point are the logical groups of its trajectory batch,
    so the billed amount follows the number of simultaneously live handles and
    lands on the location the backend declares.
    """
    device = backend_name == "cupy"
    batch = int(batch_size)
    complex_bytes = int(complex_itemsize)
    real_bytes = int(real_itemsize)
    groups = max(1, math.ceil(batch / max(1, group_size)))

    def place(
        nbytes: int,
        item: str,
        source: str,
        note: str = "",
        *,
        per_point: bool = True,
    ) -> MemoryEntry:
        return MemoryEntry(
            source=source,
            item=item,
            device_bytes=nbytes if device else 0,
            host_bytes=0 if device else nbytes,
            note=note,
            per_point=per_point,
        )

    state_modes = int(n_model_modes) if int(n_model_modes) > 0 else int(n_record_modes)
    saved_modes = int(n_saved_modes) if int(n_saved_modes) > 0 else int(n_record_modes)
    output_modes = (
        int(n_output_modes) if int(n_output_modes) > 0 else int(n_record_modes)
    )
    entries: list[MemoryEntry] = [
        place(
            2 * batch * state_modes * complex_bytes,
            "integration.state_current_next",
            INTEGRATION,
            "current and next amplitude state of the batch (model dimension)",
        ),
        place(
            batch * state_modes * complex_bytes,
            "integration.step_workspace",
            INTEGRATION,
            "solver working array and temporary step buffer (model dimension)",
        ),
        place(
            batch * time_chunk_steps * noise_dim * real_bytes,
            "rng.noise_normal",
            RNG,
            "B*C*Z standard-normal deviates of one fused chunk",
        ),
    ]
    if streamed:
        # The bounded chunk record is handed back by the fused advance kernel
        # (``step_chunk`` saved states) or written into the non-fused save
        # buffer; it is one block of B*U*D sampled amplitudes per scan point
        # and is owned by the integration, not by an input-history copy.
        entries.append(
            place(
                batch * record_samples * saved_modes * complex_bytes,
                "integration.chunk_sample_block",
                INTEGRATION,
                "fused advance sample block the kernel returns (step_chunk "
                "saved_states) or the non-fused save buffer, B*U*D of one chunk",
            )
        )
    else:
        entries.append(
            place(
                batch * record_samples * n_record_modes * complex_bytes,
                "input_history.record",
                INPUT_HISTORY,
                "recorded amplitude B*N*D of the whole record",
            )
        )
    if not streamed and saved_modes > int(n_record_modes) and int(saved_call_samples):
        entries.append(
            place(
                batch * int(saved_call_samples) * saved_modes * complex_bytes,
                "input_history.saved_union_temporary",
                INPUT_HISTORY,
                "per-call saved sample block of the analysis/output mode union "
                "(B*U*D_union), alive next to both records",
            )
        )
    # One live generator handle per logical RNG group of the batch; the backend
    # declares what a handle costs, and what is billed here is that
    # declaration times a safety factor, at the location the declaration names.
    entries.append(
        MemoryEntry(
            source=RNG,
            item="rng.generator_state",
            device_bytes=(
                groups
                * max(0, int(rng_handle_device_bytes))
                * _RNG_HANDLE_SAFETY_FACTOR
            ),
            host_bytes=(
                groups * max(0, int(rng_handle_host_bytes)) * _RNG_HANDLE_SAFETY_FACTOR
            ),
            note=(
                f"{groups} live logical-group generator handle(s) of one scan "
                f"point x{_RNG_HANDLE_SAFETY_FACTOR} slack"
                + (f": {rng_handle_note}" if rng_handle_note else "")
            ),
        )
    )
    if not streamed:
        if int(published_samples) > 0:
            # The published trajectory either samples a grid the analysis record
            # cannot be resampled onto or selects modes outside the analysis
            # columns, so it is a second record alive at the same time as the
            # first one - never a view of it. Its column count is its own.
            entries.append(
                place(
                    batch * int(published_samples) * output_modes * complex_bytes,
                    "input_history.published_record",
                    INPUT_HISTORY,
                    "published trajectory record B*N_out*D_out of its own grid "
                    "and mode selection",
                )
            )
        # The materialized path counts the analyser workspace as one declared
        # number, so the working entries above are the per-point total the
        # decision is made with, and the budget decomposes it without new terms.
        return tuple(entries)

    if history_tail_bytes:
        entries.append(
            place(
                int(history_tail_bytes),
                "input_history.tail_protection",
                INPUT_HISTORY,
                "one last state per retaining consumer, copied into its owned "
                "history window before the next chunk overwrites the buffer",
            )
        )
    if history_lookahead_bytes:
        entries.append(
            place(
                int(history_lookahead_bytes),
                "input_history.lookahead_history",
                INPUT_HISTORY,
                "declared history L samples per retaining consumer "
                "(B*L*D per instance), never the whole input chunk",
            )
        )
    if history_tail_bytes:
        # A short chunk shifts the surviving tail of the history window to the
        # front of the buffer; that copy is one point's whole window
        # (B * (L + 1) * D) and is alive next to the window itself (M10a P1-2).
        entries.append(
            place(
                int(history_tail_bytes) + int(history_lookahead_bytes),
                "input_history.history_relocation",
                INPUT_HISTORY,
                "temporary copy of the surviving history tail while the window "
                "is shifted for a chunk shorter than its capacity, B*(L+1)*D",
            )
        )
    # One generator's per-handle draw is the unit of the randn temporary: both
    # backends fill a target in place only when it is a contiguous float64
    # array (``randn_into``); any other target materializes the float64 draw
    # and, for a narrower dtype, the cast copy while both are alive. The
    # logical-group block layout hands each generator a contiguous float64 view
    # of the noise buffer, so only a narrower target still pays.
    rng_draw_elements = (
        int(time_chunk_steps) * min(batch, max(1, group_size)) * int(noise_dim)
    )
    rng_write_temp_bytes = rng_draw_elements * (
        8 + (0 if real_bytes == 8 else real_bytes)
    )
    if rng_group_block_layout:
        # The fused provider reads one contiguous block per logical RNG group,
        # so each generator writes its own (C, c_g, Z) block in place: the
        # strided-fill copy, the second noise copy and the offset table do not
        # exist (the addressing is closed-form). The buffer itself is the
        # ``rng.noise_normal`` entry above.
        entries.append(
            place(
                0 if real_bytes == 8 else rng_write_temp_bytes,
                "rng.group_block_layout",
                RNG,
                "the fused chunk entry declared the logical-group block "
                "noise layout: each generator fills its own contiguous "
                "(C, c_g, Z) block, so no layout copy exists; a float64 "
                "target is written in place (no temporary), a narrower "
                "target still pays the float64 draw plus the cast copy "
                "(C*min(B,group)*Z*(8+itemsize))",
                per_point=False,
            )
        )
    else:
        entries.append(
            place(
                rng_write_temp_bytes,
                "rng.randn_fallback_temp",
                RNG,
                "non-contiguous per-group fill: the randn_into fallback "
                "standard_normal(...) temporary of one logical group's shape "
                "(C*min(B,group)*Z) in float64, plus the cast copy for a "
                "narrower target while both are alive; groups are filled one "
                "at a time, so one temporary is shared across the tile",
                per_point=False,
            )
        )
    if int(column_map_channels) > 0 and int(column_map_itemsize) > 0:
        entries.append(
            place(
                batch
                * record_samples
                * int(column_map_channels)
                * int(column_map_itemsize),
                "input_history.column_map_copy",
                INPUT_HISTORY,
                "whole-chunk copy a non-identity column mapping makes for one "
                "point (B*U*D_selected); one node and one point at a time",
                per_point=False,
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
    # The counters and segment boundaries a consumer keeps as host int64
    # arrays stay on the host whatever backend the samples live on.
    if host_state_bytes_per_trajectory:
        entries.append(
            MemoryEntry(
                source=STATISTICS,
                item="statistics.declared_trajectory_counters",
                device_bytes=0,
                host_bytes=batch * host_state_bytes_per_trajectory,
                note="host-resident per-trajectory counters declared by the consumer",
            )
        )
    if host_state_bytes_per_point:
        entries.append(
            MemoryEntry(
                source=STATISTICS,
                item="statistics.declared_point_counters",
                device_bytes=0,
                host_bytes=host_state_bytes_per_point,
                note="host-resident per-point counters and segment boundaries "
                "declared by the consumer",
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
    retained_product_device_bytes: int = 0,
    retained_product_host_bytes: int = 0,
    merge_output_device_bytes: int = 0,
    merge_output_host_bytes: int = 0,
    finalize_device_bytes: int = 0,
    finalize_host_bytes: int = 0,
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
                device_bytes=entry.device_bytes * (factor if entry.per_point else 1),
                host_bytes=entry.host_bytes * (factor if entry.per_point else 1),
                estimated=entry.estimated,
                note=entry.note,
                per_point=entry.per_point,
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
    tile_retained = MemoryEntry(
        source=PRODUCTS,
        item="products.tile_retained",
        device_bytes=retained_product_device_bytes,
        host_bytes=retained_product_host_bytes,
        estimated=True,
        note=(
            "persistent per-point products of every scan point, alive from "
            "their tile's finalize until the scan merge (grows with scan_size, "
            "independent of scan tiling)"
        ),
    )
    merge_output = MemoryEntry(
        source=PRODUCTS,
        item="products.merge_output",
        device_bytes=merge_output_device_bytes,
        host_bytes=merge_output_host_bytes,
        estimated=True,
        note=(
            "concatenated full-scan product alive next to its tile inputs "
            "during the final merge"
        ),
    )
    finalize_workspace = MemoryEntry(
        source=PRODUCTS,
        item="products.finalize_workspace",
        device_bytes=finalize_device_bytes,
        host_bytes=finalize_host_bytes,
        estimated=True,
        note=(
            "temporary finalize/jackknife workspace of the current batch/point "
            "(never multiplied by the whole scan)"
        ),
    )

    tile_working = scaled(working_entries, tile)
    advance = [entry for entry in tile_working if entry.source != STATISTICS]
    stages = (
        MemoryStage(
            name="advance",
            entries=tuple(
                [entry for entry in advance if entry.source in {INTEGRATION, RNG}]
                + [tile_retained, reserve]
            ),
        ),
        MemoryStage(
            name="chunk_analysis",
            entries=tuple(
                [
                    *tile_working,
                    analyser,
                    tile_retained,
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
                + [
                    analyser,
                    tile_retained,
                    finalize_workspace,
                    deferred,
                    retained_trajectory,
                    reserve,
                ]
            ),
        ),
        MemoryStage(
            name="scan_finalize",
            entries=tuple(
                [
                    tile_retained,
                    merge_output,
                    finalize_workspace,
                    deferred,
                    retained_trajectory,
                    reserve,
                ]
            ),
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
        device_budget_headroom_bytes=(
            None
            if device_budget_bytes is None
            else max(0, device_budget_bytes - device_peak)
        ),
        host_budget_headroom_bytes=(
            None if host_budget_bytes is None else max(0, host_budget_bytes - host_peak)
        ),
        bounded_working_bytes=max(
            stage.device_bytes + stage.host_bytes for stage in stages
        ),
        materialized_record_bytes=materialized_record_bytes,
        materialized_scan_bytes=materialized_scan_bytes,
        working_set_per_tile_bytes=sum(
            entry.device_bytes + entry.host_bytes for entry in tile_working
        ),
    )
