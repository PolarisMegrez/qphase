"""Physical addressing of the noise buffer of one fused fixed-step chunk.

The *logical* random stream of a run is derived per (master seed, absolute scan
point, logical RNG group): one generator handle per logical group, and one
group draws its deviates in the order (step, trajectory-in-group, noise
component). The *physical* placement of those deviates in the device buffer is
a separate question, stated once here for the runtime, the planner and the
model providers.

``step_trajectory``
    the historical layout: one ``(C, B, Z)`` block whose element
    ``(step, row, z)`` sits at ``(step * B + row) * Z``. A logical group is a
    slice of the middle axis, so a group's target is a strided view and a
    backend that can only fill contiguous memory has to materialize a
    temporary of the group's shape before copying it in.
``logical_group_block``
    one contiguous ``(C, c, Z)`` block per logical group, groups in row order:
    element ``(step, row, z)`` sits at
    ``((base_row(row) * C + step * c(row) + row_in_group(row)) * Z)``, where
    ``base_row`` is the first row of the row's group and ``c`` that group's
    row count. Every generator writes its own block in place.

Neither layout changes a value a generator produces: group ``g`` draws the
same ``(C, c_g, Z)`` shape either way, so per-handle consumption - and with it
the stream of every later draw - is identical. What changes is only where the
drawn numbers land, which the fused chunk entry has to agree on before it can
read them.

Public API
----------
FusedNoiseLayout
    Addressing of one chunk's noise buffer, plus the optional ``sqrt(dt)``
    scale a fused entry applies itself.
STEP_TRAJECTORY, LOGICAL_GROUP_BLOCK
    The two layout names.
fused_chunk_noise_capability
    Resolve what the integrator/model/backend triple accepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "LOGICAL_GROUP_BLOCK",
    "STEP_TRAJECTORY",
    "FusedNoiseLayout",
    "fused_chunk_noise_capability",
    "fused_chunk_noise_resolution",
]

#: Historical layout: one ``(C, B, Z)`` block, trajectory axis in the middle.
STEP_TRAJECTORY = "step_trajectory"

#: One contiguous ``(C, c_g, Z)`` block per logical RNG group.
LOGICAL_GROUP_BLOCK = "logical_group_block"


@dataclass(frozen=True)
class FusedNoiseLayout:
    """Addressing of the noise buffer one fused chunk call reads.

    ``n_steps`` is the chunk's integration step count ``C``, ``n_rows`` its
    trajectory rows ``B`` (all scan points of the tile together), ``noise_dim``
    the model's real noise dimension ``Z``. The rows of one scan point are
    ``rows_per_point``; a point's rows split into ``groups_per_point`` logical
    groups of ``group_size`` rows, except that the point's last group carries
    ``tail_group_rows`` rows (a real short group, never padding).

    ``scale`` is the ``sqrt(dt)`` the fused entry multiplies into every
    deviate, or ``None`` when the caller already scaled the buffer with the
    same value. Both forms compute ``sigma * (raw * sqrt_dt)`` in that order,
    so the Wiener increment of every row, component and step is bit-identical.
    """

    name: str = LOGICAL_GROUP_BLOCK
    n_steps: int = 0
    n_rows: int = 0
    noise_dim: int = 0
    rows_per_point: int = 0
    group_size: int = 0
    groups_per_point: int = 0
    tail_group_rows: int = 0
    scale: float | None = None

    def __post_init__(self) -> None:
        """Reject a layout whose geometry contradicts itself."""
        if self.name not in (STEP_TRAJECTORY, LOGICAL_GROUP_BLOCK):
            raise ValueError(f"unknown fused noise layout {self.name!r}")
        for name in ("n_steps", "n_rows", "noise_dim", "rows_per_point"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"FusedNoiseLayout.{name} must be positive")
        if self.name == STEP_TRAJECTORY:
            return
        if int(self.group_size) < 1 or int(self.groups_per_point) < 1:
            raise ValueError(
                "a logical-group block layout needs a positive group size and "
                "group count"
            )
        if not 0 < int(self.tail_group_rows) <= int(self.group_size):
            raise ValueError(
                "tail_group_rows must lie in [1, group_size]; a short group is "
                "never padded"
            )
        expected = int(self.groups_per_point - 1) * int(self.group_size) + int(
            self.tail_group_rows
        )
        if int(self.rows_per_point) != expected:
            raise ValueError(
                f"{self.rows_per_point} rows per point do not equal "
                f"{self.groups_per_point - 1} full group(s) of {self.group_size} "
                f"plus a tail of {self.tail_group_rows}"
            )
        if int(self.n_rows) % int(self.rows_per_point):
            raise ValueError(
                f"{self.n_rows} rows do not divide into {self.rows_per_point} "
                "rows per scan point"
            )

    @property
    def points(self) -> int:
        """Number of scan points the chunk advances together."""
        return int(self.n_rows) // int(self.rows_per_point)

    @property
    def groups(self) -> int:
        """Total number of logical groups over the whole tile."""
        return self.points * int(self.groups_per_point)

    @property
    def n_elements(self) -> int:
        """Number of deviates the buffer holds (never padding)."""
        return int(self.n_steps) * int(self.n_rows) * int(self.noise_dim)

    def group_rows(self, group: int) -> int:
        """Row count of one logical group (its real length, never padded)."""
        index = int(group)
        if not 0 <= index < self.groups:
            raise IndexError(f"logical group {index} outside [0, {self.groups})")
        return (
            int(self.tail_group_rows)
            if index % int(self.groups_per_point) == int(self.groups_per_point) - 1
            else int(self.group_size)
        )

    def block_offset(self, group: int) -> int:
        """Element offset of one logical group's block inside the buffer."""
        index = int(group)
        if not 0 <= index < self.groups:
            raise IndexError(f"logical group {index} outside [0, {self.groups})")
        point, local = divmod(index, int(self.groups_per_point))
        base_row = point * int(self.rows_per_point) + local * int(self.group_size)
        return base_row * int(self.n_steps) * int(self.noise_dim)

    def row_addressing(self, row: int) -> tuple[int, int, int]:
        """Return ``(group, row_in_group, group_rows)`` of one trajectory row."""
        index = int(row)
        if not 0 <= index < int(self.n_rows):
            raise IndexError(f"trajectory row {index} outside [0, {self.n_rows})")
        point, within = divmod(index, int(self.rows_per_point))
        local, in_group = divmod(within, int(self.group_size))
        group = point * int(self.groups_per_point) + local
        return group, in_group, self.group_rows(group)

    def element_offset(self, step: int, row: int, component: int = 0) -> int:
        """Element offset of one deviate in a ``logical_group_block`` buffer."""
        origin, in_group, rows = self.row_addressing(row)
        if int(step) < 0 or int(step) >= int(self.n_steps):
            raise IndexError(f"step {step} outside the chunk of {self.n_steps}")
        if int(component) < 0 or int(component) >= int(self.noise_dim):
            raise IndexError(
                f"noise component {component} outside [0, {self.noise_dim})"
            )
        base = self.block_offset(origin)
        return (
            base
            + (int(step) * rows + in_group) * int(self.noise_dim)
            + int(component)
        )


def fused_chunk_noise_resolution(
    integrator: Any, model: Any, backend: Any
) -> tuple[str, bool, str]:
    """Return ``(layout, applies_scale, reason)`` of one integrator/model/backend.

    The answer is the greedy default (``step_trajectory``, no in-kernel scale)
    whenever the triple cannot run a fused chunk at all or declares nothing:
    an integrator without a fused chunk entry, a model whose provider does not
    implement the new addressing, and any backend whose provider is not the one
    that declared it all keep the historical input convention.  ``reason`` names
    which of those fallbacks decided the layout, or ``"declared"`` when the
    provider's own declaration was used, so a plan and a run can say *why* the
    historical convention applies instead of only that it does.
    """
    supports = getattr(integrator, "supports_chunk_step", None)
    if not (callable(supports) and bool(supports(model, backend))):
        return STEP_TRAJECTORY, False, "no_fused_chunk_entry"
    query = getattr(integrator, "chunk_noise_capability", None)
    if not callable(query):
        return STEP_TRAJECTORY, False, "no_noise_capability_declaration"
    layout, applies_scale = query(model, backend)
    name = str(layout)
    if name not in (STEP_TRAJECTORY, LOGICAL_GROUP_BLOCK):
        raise ValueError(f"integrator declared unknown fused noise layout {name!r}")
    reason = "declared" if name == LOGICAL_GROUP_BLOCK else "declared_step_trajectory"
    return name, bool(applies_scale), reason


def fused_chunk_noise_capability(
    integrator: Any, model: Any, backend: Any
) -> tuple[str, bool]:
    """Return ``(layout, applies_scale)`` of one integrator/model/backend triple."""
    layout, applies_scale, _reason = fused_chunk_noise_resolution(
        integrator, model, backend
    )
    return layout, applies_scale
