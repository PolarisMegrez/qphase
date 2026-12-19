"""qphase_sde: Grouped RNG streams for fused and batched SDE runs.

Every trajectory's random stream derives from (master seed, absolute scan
point, logical group index); these helpers build those streams and draw from
them. Nothing here imports an analyser or the engine class.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from qphase.backend.base import BackendBase

from qphase_sde.numerics.noise_layout import (
    LOGICAL_GROUP_BLOCK,
    FusedNoiseLayout,
)

#: Number of chunk-noise fills that had to fall back to the strided
#: ``(C, B, Z)`` layout because the group structure did not repeat per scan
#: point. A real streamed run keeps this at zero; the counter exists so a test
#: can prove the new addressing really ran instead of silently falling back.
_STRIDED_FALLBACKS: int = 0

#: Number of fills performed with one contiguous block per logical group.
_GROUP_BLOCK_FILLS: int = 0

#: Test hooks: force the historical layout, or force the engine-side
#: ``sqrt(dt)`` scaling even when the provider applies it itself.
_FORCE_STEP_MAJOR: bool = False
_FORCE_ENGINE_SCALE: bool = False


def strided_fallback_count() -> int:
    """Return how many chunk-noise fills used the historical strided layout."""
    return _STRIDED_FALLBACKS


def group_block_fill_count() -> int:
    """Return how many chunk-noise fills used one block per logical group."""
    return _GROUP_BLOCK_FILLS


def reset_noise_layout_counts() -> None:
    """Reset the noise-layout counters (test hook)."""
    global _STRIDED_FALLBACKS, _GROUP_BLOCK_FILLS
    _STRIDED_FALLBACKS = 0
    _GROUP_BLOCK_FILLS = 0


def engine_noise_scale_forced() -> bool:
    """Whether the engine was forced to scale the noise block itself."""
    return _FORCE_ENGINE_SCALE


@contextmanager
def forced_step_major_noise(enabled: bool = True) -> Iterator[None]:
    """Force the historical ``(C, B, Z)`` noise layout (test hook).

    Used as the control arm of the layout comparison and to keep a provider's
    historical input path exercised on a device that declares the new one.
    """
    global _FORCE_STEP_MAJOR
    previous = _FORCE_STEP_MAJOR
    _FORCE_STEP_MAJOR = bool(enabled)
    try:
        yield
    finally:
        _FORCE_STEP_MAJOR = previous


@contextmanager
def forced_engine_noise_scale(enabled: bool = True) -> Iterator[None]:
    """Force the engine to apply ``sqrt(dt)`` itself (test hook)."""
    global _FORCE_ENGINE_SCALE
    previous = _FORCE_ENGINE_SCALE
    _FORCE_ENGINE_SCALE = bool(enabled)
    try:
        yield
    finally:
        _FORCE_ENGINE_SCALE = previous


@dataclass(frozen=True)
class _GroupedRNG:
    """Independent RNG handles, each driving a fixed run of trajectories.

    ``counts`` gives the per-handle trajectory counts when groups are not
    uniform (a short tail group ends a scan point's ensemble); ``None``
    means every handle drives ``group_size`` trajectories. ``points`` is the
    number of scan points whose rows the handles cover, in row order: the same
    group pattern repeats once per point, which is what lets a physical buffer
    be addressed per logical group without a per-row table.
    """

    handles: tuple[Any, ...]
    group_size: int
    counts: tuple[int, ...] | None = None
    points: int = 1

    def resolved_counts(self) -> tuple[int, ...]:
        """Per-handle trajectory counts, uniform when none were given."""
        counts = self.counts
        if counts is None:
            counts = (self.group_size,) * len(self.handles)
        if len(counts) != len(self.handles):
            raise ValueError("grouped RNG counts do not match the handle count")
        return tuple(int(value) for value in counts)

def _rng_group_seed(master_seed: int, point_index: int, group_index: int) -> int:
    """Derive one logical-group stream seed from (master, scan point, group)."""
    sequence = np.random.SeedSequence(
        [int(master_seed), int(point_index), int(group_index)]
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])

def _rng_group_counts(group_size: int, n_traj: int) -> tuple[int, ...]:
    """Per-group trajectory counts covering ``n_traj`` rows, tail group last."""
    group_count = -(-n_traj // group_size)
    return (group_size,) * (group_count - 1) + (
        n_traj - (group_count - 1) * group_size,
    )

def _fused_rng_groups(
    master_seed: int,
    point_start: int,
    point_stop: int,
    group_size: int,
    n_traj_per_point: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Point-major (seeds, counts) for a fused span of scan points.

    Every trajectory's random stream derives from (master seed, absolute
    scan point, logical group index), so fused, tiled, and
    trajectory-batched executions of the same configuration draw identical
    streams.
    """
    point_counts = _rng_group_counts(group_size, n_traj_per_point)
    seeds: list[int] = []
    counts: list[int] = []
    for point in range(point_start, point_stop):
        seeds.extend(
            _rng_group_seed(master_seed, point, group)
            for group in range(len(point_counts))
        )
        counts.extend(point_counts)
    return tuple(seeds), tuple(counts)

class _AdaptiveNoiseRNG:
    """Generator-style facade the engine hands to adaptive integrators.

    Adaptive integrators draw noise internally through the ``normal(size=...)``
    API declared by the integrator contract; this facade routes the draw
    through the engine's grouped-stream machinery so per-group provenance is
    preserved without exposing the private ``_GroupedRNG`` container to
    integrator or backend code.
    """

    def __init__(self, backend: Any, rng: Any) -> None:
        self._backend = backend
        self._rng = rng

    def normal(self, size: Any = None) -> Any:
        shape = tuple(size) if size is not None else ()
        out = self._backend.empty(shape, np.float64)
        draw_standard_normal_into(self._backend, self._rng, out)
        return out

def draw_standard_normal_into(backend: BackendBase, rng: Any, out: Any) -> Any:
    """Fill a cached noise array, including stable grouped RNG slices."""
    if not isinstance(rng, _GroupedRNG):
        fill = getattr(backend, "randn_into", None)
        if callable(fill):
            return fill(rng, out)
        out[...] = backend.randn(rng, out.shape, dtype=out.dtype)
        return out

    trajectory_axis = 1 if out.ndim == 3 else 0
    counts = rng.resolved_counts()
    expected = sum(counts)
    if int(out.shape[trajectory_axis]) != expected:
        raise ValueError("grouped RNG shape does not match the fused scan tile")
    fill = getattr(backend, "randn_into", None)
    start = 0
    for handle, count in zip(rng.handles, counts, strict=True):
        selection = [slice(None)] * out.ndim
        selection[trajectory_axis] = slice(start, start + count)
        start += count
        target = out[tuple(selection)]
        if callable(fill):
            fill(handle, target)
        else:
            target[...] = backend.randn(handle, target.shape, dtype=target.dtype)
    return out


def chunk_noise_layout(
    rng: Any,
    *,
    n_steps: int,
    n_rows: int,
    noise_dim: int,
    points: int,
    record: dict[str, Any] | None = None,
) -> FusedNoiseLayout | None:
    """Return the logical-group block layout one chunk's noise buffer uses.

    ``None`` means the historical ``(C, B, Z)`` block has to be used: the run
    has no grouped stream (one handle covers every row, so the historical fill
    is already contiguous), or the group structure does not repeat per scan
    point and would need a per-row offset table rather than the closed-form
    prefix of one group.
    """
    global _STRIDED_FALLBACKS

    def _fallback(reason: str) -> None:
        global _STRIDED_FALLBACKS
        _STRIDED_FALLBACKS += 1
        if record is not None:
            record["layout"] = "step_trajectory"
            record["reason"] = reason

    if _FORCE_STEP_MAJOR:
        if record is not None:
            record["layout"] = "step_trajectory"
            record["reason"] = "forced_step_major"
        return None
    if not isinstance(rng, _GroupedRNG):
        if record is not None:
            record["layout"] = "step_trajectory"
            record["reason"] = "no_grouped_stream"
        return None
    counts = rng.resolved_counts()
    if sum(counts) != int(n_rows):
        raise ValueError("grouped RNG shape does not match the fused scan tile")
    point_count = int(points)
    if point_count < 1 or len(counts) % point_count:
        _fallback("group_count_not_a_multiple_of_points")
        return None
    groups_per_point = len(counts) // point_count
    pattern = counts[:groups_per_point]
    if counts != pattern * point_count:
        _fallback("group_pattern_not_repeating_per_point")
        return None
    group_size = int(rng.group_size)
    if any(count != group_size for count in pattern[:-1]):
        _fallback("group_shorter_than_group_size")
        return None
    tail = int(pattern[-1])
    if tail > group_size:
        raise ValueError(
            f"logical group {pattern} holds more than {group_size} rows"
        )
    if record is not None:
        record["layout"] = LOGICAL_GROUP_BLOCK
        record["reason"] = "declared"
    return FusedNoiseLayout(
        name=LOGICAL_GROUP_BLOCK,
        n_steps=int(n_steps),
        n_rows=int(n_rows),
        noise_dim=int(noise_dim),
        rows_per_point=sum(pattern),
        group_size=group_size,
        groups_per_point=groups_per_point,
        tail_group_rows=tail,
    )


def fill_logical_group_blocks(
    backend: BackendBase, rng: Any, buffer: Any, layout: FusedNoiseLayout
) -> Any:
    """Fill one contiguous ``(C, c_g, Z)`` block per logical group in place.

    Each generator writes its own block: the draw has the shape the strided
    fill would have used for the same group, so every handle consumes exactly
    as many deviates as before and the stream of every later draw is
    unchanged. No padding is drawn and nothing is copied: a short tail group
    gets its real length at its own prefix offset.
    """
    global _GROUP_BLOCK_FILLS
    counts = rng.resolved_counts()
    if len(counts) != layout.groups:
        raise ValueError("grouped RNG counts do not match the filled layout")
    n_steps = int(layout.n_steps)
    noise_dim = int(layout.noise_dim)
    fill = getattr(backend, "randn_into", None)
    offset = 0
    for index, (handle, count) in enumerate(zip(rng.handles, counts, strict=True)):
        rows = int(count)
        if rows != layout.group_rows(index):
            raise ValueError("logical group rows disagree with the layout")
        extent = n_steps * rows * noise_dim
        target = buffer[offset : offset + extent].reshape(n_steps, rows, noise_dim)
        if callable(fill):
            fill(handle, target)
        else:
            target[...] = backend.randn(handle, target.shape, dtype=target.dtype)
        offset += extent
    if offset != int(layout.n_elements):
        raise ValueError(
            f"filled {offset} deviates but the layout declares {layout.n_elements}"
        )
    _GROUP_BLOCK_FILLS += 1
    return buffer
