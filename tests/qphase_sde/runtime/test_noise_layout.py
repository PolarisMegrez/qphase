"""M11 §6.1: the logical random stream survives the physical noise layout.

The run derives one stream per (master seed, absolute scan point, logical RNG
group). These cases pin the two properties the new physical layout has to keep
and the one it changes:

* the deviates a group draws are the same numbers in both layouts - only their
  place in the buffer moves, and the addressing formula of the layout maps one
  onto the other,
* every generator consumes exactly the same number of deviates, so the next
  draw of every handle is unchanged,
* a short tail group keeps its real length at its own prefix offset: nothing is
  padded and nothing is drawn twice,
* the fused chunk addressing is negotiable: a provider that declares nothing
  keeps the historical convention and its plan still bills the strided-fill
  temporary.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.numerics.noise_layout import (
    LOGICAL_GROUP_BLOCK,
    STEP_TRAJECTORY,
    FusedNoiseLayout,
    fused_chunk_noise_capability,
)
from qphase_sde.planning.budget import chunk_working_entries
from qphase_sde.runtime import rng as rng_module
from qphase_sde.runtime.rng import (
    _GroupedRNG,
    chunk_noise_layout,
    draw_standard_normal_into,
    fill_logical_group_blocks,
    group_block_fill_count,
    reset_noise_layout_counts,
    strided_fallback_count,
)


def _grouped(
    backend: NumpyBackend, pattern: tuple[int, ...], points: int
) -> _GroupedRNG:
    """One grouped stream with the same ``pattern`` repeated per scan point."""
    counts = tuple(pattern) * points
    handles = tuple(backend.rng(1000 + 17 * index) for index in range(len(counts)))
    return _GroupedRNG(handles, max(pattern), counts, points=points)


def _legacy_block(
    backend: NumpyBackend, rng: _GroupedRNG, n_steps: int, noise_dim: int
) -> np.ndarray:
    """Fill the historical ``(C, B, Z)`` block through the strided slices."""
    out = backend.empty((n_steps, sum(rng.resolved_counts()), noise_dim), np.float64)
    draw_standard_normal_into(backend, rng, out)
    return out


@pytest.mark.parametrize(
    ("pattern", "points", "n_steps", "noise_dim"),
    [
        ((4,), 1, 3, 4),
        ((4,), 3, 5, 6),
        ((4, 4, 2), 2, 7, 6),
        ((5, 3), 3, 2, 4),
        ((8, 8, 8, 1), 2, 4, 6),
    ],
)
def test_the_logical_group_block_holds_the_very_same_deviates(
    pattern, points, n_steps, noise_dim
):
    """Every deviate lands at the offset the layout addresses for it."""
    backend = NumpyBackend()
    legacy_rng = _grouped(backend, pattern, points)
    legacy = _legacy_block(backend, legacy_rng, n_steps, noise_dim)

    block_rng = _grouped(backend, pattern, points)
    layout = chunk_noise_layout(
        block_rng,
        n_steps=n_steps,
        n_rows=sum(block_rng.resolved_counts()),
        noise_dim=noise_dim,
        points=points,
    )
    assert layout is not None
    flat = backend.empty((layout.n_elements,), np.float64)
    fill_logical_group_blocks(backend, block_rng, flat, layout)

    for step in range(n_steps):
        for row in range(layout.n_rows):
            for component in range(noise_dim):
                assert (
                    flat[layout.element_offset(step, row, component)]
                    == legacy[step, row, component]
                )

    # The next draw of every handle is unchanged: the same number of deviates
    # was consumed, in the same order, by the same generator.
    for left, right in zip(legacy_rng.handles, block_rng.handles, strict=True):
        np.testing.assert_array_equal(
            left.standard_normal(size=(2, 3)), right.standard_normal(size=(2, 3))
        )


@pytest.mark.parametrize(
    ("pattern", "points"),
    [((4,), 1), ((4, 4, 2), 3), ((5, 3), 2)],
)
def test_a_generator_consumes_the_same_count_whatever_the_calling_shape(
    pattern, points
):
    """Two chunks of one shape consume the same deviates per handle."""
    backend = NumpyBackend()
    rows = sum(pattern) * points
    consumed: list[list[np.ndarray]] = []
    for n_steps, noise_dim in ((3, 4), (3, 4)):
        rng = _grouped(backend, pattern, points)
        layout = chunk_noise_layout(
            rng, n_steps=n_steps, n_rows=rows, noise_dim=noise_dim, points=points
        )
        assert layout is not None
        flat = backend.empty((layout.n_elements,), np.float64)
        fill_logical_group_blocks(backend, rng, flat, layout)
        consumed.append(
            [handle.standard_normal(size=2) for handle in rng.handles]
        )
    for first, second in zip(consumed[0], consumed[1], strict=True):
        np.testing.assert_array_equal(first, second)


def test_a_short_tail_group_keeps_its_length_and_is_never_padded():
    """A group of two rows draws two rows' deviates, not four."""
    backend = NumpyBackend()
    pattern = (4, 4, 2)
    points = 2
    n_steps, noise_dim = 5, 6
    rng = _grouped(backend, pattern, points)
    layout = chunk_noise_layout(
        rng,
        n_steps=n_steps,
        n_rows=sum(rng.resolved_counts()),
        noise_dim=noise_dim,
        points=points,
    )
    assert layout is not None
    assert layout.tail_group_rows == 2
    assert layout.groups == 6
    assert layout.group_rows(2) == 2 and layout.group_rows(0) == 4
    # The buffer holds exactly the deviates the groups draw: no padding row.
    assert layout.n_elements == n_steps * (4 + 4 + 2) * points * noise_dim
    flat = backend.empty((layout.n_elements,), np.float64)
    fill_logical_group_blocks(backend, rng, flat, layout)
    # The short group's block starts at its prefix offset: the two full groups
    # of the first point (and nothing else) precede it.
    assert layout.block_offset(2) == 8 * n_steps * noise_dim
    assert layout.block_offset(3) == 10 * n_steps * noise_dim
    assert layout.row_addressing(9) == (2, 1, 2)


def test_the_layout_refuses_a_group_structure_that_does_not_repeat():
    """An uneven structure keeps the historical layout instead of guessing."""
    backend = NumpyBackend()
    reset_noise_layout_counts()
    counts = (4, 2, 4, 4)
    rng = _GroupedRNG(
        tuple(backend.rng(700 + index) for index in range(4)), 4, counts, points=2
    )
    assert (
        chunk_noise_layout(rng, n_steps=2, n_rows=14, noise_dim=4, points=2) is None
    )
    assert strided_fallback_count() == 1
    # A plain single-handle stream has no group structure to address.
    assert chunk_noise_layout(
        backend.rng(1), n_steps=2, n_rows=8, noise_dim=4, points=1
    ) is None
    # The forced control arm neither fills nor counts a fallback.
    reset_noise_layout_counts()
    rng = _grouped(backend, (4, 4), 2)
    with rng_module.forced_step_major_noise():
        assert (
            chunk_noise_layout(rng, n_steps=2, n_rows=16, noise_dim=4, points=2)
            is None
        )
    assert strided_fallback_count() == 0
    assert group_block_fill_count() == 0


def test_the_layout_matches_its_documented_prefix_formula():
    """Hand-checked addressing of a two-point, three-group tile."""
    layout = FusedNoiseLayout(
        name=LOGICAL_GROUP_BLOCK,
        n_steps=3,
        n_rows=20,
        noise_dim=6,
        rows_per_point=10,
        group_size=4,
        groups_per_point=3,
        tail_group_rows=2,
    )
    # Rows per point 10 = 4 + 4 + 2 (one real short tail group).
    assert layout.points == 2 and layout.groups == 6 and layout.n_elements == 360
    # Row 9 is the second row of point 0's short group (group 2, 2 rows).
    assert layout.row_addressing(9) == (2, 1, 2)
    # Point 1's first row starts its own group block after 10 rows.
    assert layout.row_addressing(10) == (3, 0, 4)
    # Element (step 2, row 9, component 5): the block starts at its group's
    # first row (8) times the 3 steps, the step stride is the group's real row
    # count (2) and the row sits second inside the group (1).
    assert layout.element_offset(2, 9, 5) == ((8 * 3 + 2 * 2 + 1) * 6) + 5
    with pytest.raises(IndexError):
        layout.element_offset(0, 20)
    with pytest.raises(IndexError):
        layout.element_offset(0, 0, 6)
    with pytest.raises(ValueError):
        replace(layout, tail_group_rows=4, rows_per_point=9)


def test_an_undeclared_provider_keeps_the_historical_convention():
    """Without a declaration neither layout nor in-kernel scaling is assumed."""

    class _PlainModel:
        def fused_chunk_noise(self, scheme, backend):  # pragma: no cover - absent
            raise AssertionError("must not be consulted without a chunk entry")  # noqa: D401

    class _ChunkIntegrator:
        def __init__(self, declared):
            self.declared = declared

        def supports_chunk_step(self, model, backend):
            return True

        def chunk_noise_capability(self, model, backend):
            return self.declared

    layout, scale = fused_chunk_noise_capability(
        _ChunkIntegrator((STEP_TRAJECTORY, False)), object(), object()
    )
    assert (layout, scale) == (STEP_TRAJECTORY, False)
    layout, scale = fused_chunk_noise_capability(
        _ChunkIntegrator((LOGICAL_GROUP_BLOCK, True)), object(), object()
    )
    assert (layout, scale) == (LOGICAL_GROUP_BLOCK, True)

    class _NoChunk:
        def supports_chunk_step(self, model, backend):
            return False

    assert fused_chunk_noise_capability(_NoChunk(), object(), object()) == (
        STEP_TRAJECTORY,
        False,
    )

    class _NoDeclaration:
        def supports_chunk_step(self, model, backend):
            return True

    assert fused_chunk_noise_capability(_NoDeclaration(), object(), object()) == (
        STEP_TRAJECTORY,
        False,
    )


def _entries(**overrides):
    base = dict(
        backend_name="cupy",
        batch_size=128,
        time_chunk_steps=2048,
        record_samples=2048,
        n_record_modes=3,
        noise_dim=6,
        complex_itemsize=16,
        real_itemsize=8,
        group_size=128,
        streamed=True,
    )
    base.update(overrides)
    return {entry.item: entry for entry in chunk_working_entries(**base)}


def test_the_plan_bills_the_strided_temporary_only_without_the_declaration():
    """The declared layout replaces the per-group temporary by a statement."""
    historical = _entries()
    temporary = historical["rng.randn_fallback_temp"]
    assert temporary.device_bytes == 2048 * 128 * 6 * 8
    assert temporary.per_point is False
    declared = _entries(rng_group_block_layout=True)
    assert "rng.randn_fallback_temp" not in declared
    note = declared["rng.group_block_layout"]
    # The buffer itself is still billed once, as rng.noise_normal.
    assert note.device_bytes == 0 and note.host_bytes == 0
    assert declared["rng.noise_normal"].device_bytes == 128 * 2048 * 6 * 8


def test_a_float32_target_bills_the_float64_draw_and_the_cast_copy():
    """M12a B3: ``randn_into`` writes in place only a contiguous float64 target.

    A float32 noise buffer is still drawn in float64 and then cast, so the
    float64 draw and the float32 cast copy are alive at the same time in both
    noise layouts; only the float64 buffer of the declared layout is free.
    """
    elements = 2048 * 128 * 6
    declared = _entries(
        real_itemsize=4, complex_itemsize=8, rng_group_block_layout=True
    )
    assert declared["rng.noise_normal"].device_bytes == elements * 4
    assert declared["rng.group_block_layout"].device_bytes == elements * (8 + 4)
    historical = _entries(real_itemsize=4, complex_itemsize=8)
    assert historical["rng.randn_fallback_temp"].device_bytes == elements * (8 + 4)
    assert "rng.group_block_layout" not in historical
    # A float64 target keeps the historical billing: the declared layout is
    # written in place, the strided layout pays the float64 draw only.
    float64_declared = _entries(rng_group_block_layout=True)
    assert float64_declared["rng.group_block_layout"].device_bytes == 0
    float64_historical = _entries()
    assert float64_historical["rng.randn_fallback_temp"].device_bytes == elements * 8


def test_a_host_backend_bills_the_float32_temporaries_on_the_host():
    """The same temporary lands where the backend executes: the host."""
    host = _entries(
        backend_name="numpy",
        real_itemsize=4,
        complex_itemsize=8,
        rng_group_block_layout=True,
    )
    elements = 2048 * 128 * 6
    assert host["rng.noise_normal"].device_bytes == 0
    assert host["rng.group_block_layout"].host_bytes == elements * (8 + 4)


def test_the_plan_report_names_the_layout_reason_and_the_scale_place():
    """M12a C1: the plan says why a layout was resolved and where it scales."""
    from qphase_sde.numerics.noise_layout import (
        LOGICAL_GROUP_BLOCK,
        fused_chunk_noise_resolution,
    )
    from qphase_sde.planning.report import _noise_capability_report

    class _Plain:
        def supports_chunk_step(self, model, backend):
            return False

    layout, scale, reason = fused_chunk_noise_resolution(_Plain(), object(), object())
    assert (layout, scale, reason) == ("step_trajectory", False, "no_fused_chunk_entry")
    report = _noise_capability_report(object(), _Plain(), object())
    assert report["fused_chunk_layout"] == "step_trajectory"
    assert report["noise_scale_execution"] == "engine"
    assert report["logical_group_block_layout"] is False
    assert report["fused_chunk_layout_reason"] == "no_fused_chunk_entry"

    class _Declared:
        def supports_chunk_step(self, model, backend):
            return True

        def chunk_noise_capability(self, model, backend):
            return LOGICAL_GROUP_BLOCK, True

    report = _noise_capability_report(object(), _Declared(), object())
    assert report["fused_chunk_layout"] == LOGICAL_GROUP_BLOCK
    assert report["noise_scale_execution"] == "in_kernel"
    assert report["logical_group_block_layout"] is True
    assert report["fused_chunk_layout_reason"] == "declared"


def test_the_run_metadata_reports_the_resolved_layout_and_fallback_reason():
    """M12a C1: a run records what it really read and why it fell back."""
    from types import SimpleNamespace

    from qphase_sde.runtime.simulation_loop import _noise_layout_meta

    assert _noise_layout_meta(SimpleNamespace(noise_layout_resolved=None)) is None
    advancer = SimpleNamespace(
        chunk_noise_capability=("logical_group_block", True),
        noise_layout_resolved="step_trajectory",
        noise_layout_reason="group_pattern_not_repeating_per_point",
        noise_scale_execution="engine",
    )
    meta = _noise_layout_meta(advancer)
    assert meta == {
        "declared": "logical_group_block",
        "declared_scale_in_kernel": True,
        "resolved": "step_trajectory",
        "reason": "group_pattern_not_repeating_per_point",
        "scale_execution": "engine",
    }


def test_a_chunk_fallback_records_its_reason():
    """The fallback record names the cause instead of only returning None."""
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.runtime.rng import _GroupedRNG, chunk_noise_layout

    backend = NumpyBackend()
    record: dict[str, object] = {}
    counts = (4, 2, 4, 4)
    rng = _GroupedRNG(
        tuple(backend.rng(700 + index) for index in range(4)), 4, counts, points=2
    )
    assert (
        chunk_noise_layout(
            rng, n_steps=2, n_rows=14, noise_dim=4, points=2, record=record
        )
        is None
    )
    assert record == {
        "layout": "step_trajectory",
        "reason": "group_pattern_not_repeating_per_point",
    }
    record = {}
    assert (
        chunk_noise_layout(
            backend.rng(1), n_steps=2, n_rows=8, noise_dim=4, points=1, record=record
        )
        is None
    )
    assert record["reason"] == "no_grouped_stream"
