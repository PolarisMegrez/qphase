"""qphase_sde: Bind one reduction description to a runnable implementation (2.0)
---------------------------------------------------------
The planner resolves a reduction description from declarations alone
(:mod:`qphase_sde.contracts.reduction`). This module turns the same description
into the implementation a consumer state runs during a real job, once, at
``prepare`` time:

* the declared input must match what the runtime is about to deliver (a
  reduction that reads ``n`` channels cannot run on a chunk carrying another
  number of columns);
* the selected implementation is built — which compiles its generated kernel on
  first use — or the generic streaming fold stays selected and the reason is
  recorded on the state.

Both implementations write the same accumulators, so a fallback here never
changes a product: it only chooses which code folds the next chunk. The
choice is made before the first sample of the stream is consumed and is never
revisited mid-stream, so a chunk is never folded twice and a mid-run failure
cannot switch to a materialized record.

Public API
----------
``prepare_reduction`` : Build the implementation of one description, or the
reason the generic fold stays selected.
"""

from __future__ import annotations

from typing import Any

from ..contracts.reduction import ReductionSpec
from ..numerics.reduction_cuda import FusedReduction, prepare_fused_reduction

__all__ = ["prepare_reduction"]


def prepare_reduction(
    spec: ReductionSpec | None,
    *,
    backend: Any,
    delivered_columns: int | None = None,
) -> tuple[FusedReduction | None, str]:
    """Return ``(reduction, reason)`` for one prepared consumer state.

    ``reduction is None`` with a reason means the generic streaming fold keeps
    folding this state's chunks. A description that is absent (a plugin without
    ``reduction_spec``) is simply the generic path: nothing about a plain time
    consumer changed.

    ``delivered_columns`` is the number of columns the runtime is about to
    deliver to this node. The description must be readable on exactly that
    chunk: a reduction of occupation moments reads every delivered column in
    order, a delayed-product or channel reduction indexes the columns it
    resolved.
    """
    if spec is None:
        return None, "no_reduction_description"
    if delivered_columns is not None:
        columns = tuple(int(column) for column in spec.input.columns)
        if spec.facts.get("template") == "moment":
            readable = int(delivered_columns) == len(columns) and columns == tuple(
                range(len(columns))
            )
        else:
            readable = all(0 <= column < int(delivered_columns) for column in columns)
        if not readable:
            return None, (
                "delivered_column_count_mismatch:"
                f"description reads {list(columns)} of {int(delivered_columns)} "
                "delivered column(s)"
            )
    return prepare_fused_reduction(spec, backend=backend)
