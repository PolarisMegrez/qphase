"""qphase_sde: Compensated Accumulation (2.0)
---------------------------------------------------------
One compensated-summation primitive for every streaming accumulator of the
package. A long record is summed chunk by chunk, so the running total can drift
by ``O(chunks * eps)`` relative to the exact sum; Neumaier's algorithm keeps a
second array holding the rounding error the running total lost and pays one
extra addition per term (§7.3: long sequences and large offsets use pairwise
reduction or a numerically stable online algorithm).

The helper is expressed entirely in backend operations and updates the
accumulator arrays in place, so a chunk is folded on the device its samples
live on and no host transfer leaves the loop (§8.2). Real and complex
accumulators share it: the comparison uses the modulus and every term of the
error update is algebraic, so a complex accumulator keeps one complex
compensation array next to its complex sum.

Public API
----------
``neumaier_add`` : Add one contribution to an in-place compensated total.
"""

from __future__ import annotations

from typing import Any

from qphase.backend.xputil import get_xp

__all__ = ["neumaier_add"]


def neumaier_add(total: Any, error: Any, addition: Any, *, xp: Any = None) -> None:
    """Add ``addition`` to ``total`` with Neumaier compensation, in place.

    ``total`` and ``error`` are the running sum and its compensation term; both
    are updated in place and must have the same shape (``addition`` broadcasts
    into it). The array namespace is inferred from ``addition`` when it is not
    given.
    """
    namespace = get_xp(addition) if xp is None else xp
    updated = total + addition
    bigger = namespace.abs(total) >= namespace.abs(addition)
    error += namespace.where(
        bigger, (total - updated) + addition, (addition - updated) + total
    )
    total[...] = updated
