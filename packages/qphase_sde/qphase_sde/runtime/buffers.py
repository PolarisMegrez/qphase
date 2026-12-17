"""qphase_sde: Buffer cache for SDE simulation.
---------------------------------------------------------
Lightweight, backend-agnostic buffer reuse inside the SDE engine. Keeping a
small pool of pre-allocated arrays reduces the number of ``empty``/``zeros``
calls per integration step, which is especially beneficial for GPU backends
where frequent CUDA allocations can become a bottleneck.

Buffers are pooled by **capacity**, not by exact shape: one dtype keeps at most
``max_entries_per_key`` buffers and a request is served by the smallest pooled
buffer that is large enough (a view of it is returned). A run that produces a
long tail of slightly different shapes — the last chunk, an observer-clamped
chunk, a per-point view — therefore reuses the same few buffers instead of
growing the pool with every shape it ever saw (task book §8.2.4).

Public API
----------
``SDEBufferCache`` : Capacity-bounded buffer pool keyed by dtype.
"""

from typing import Any

from qphase.backend.base import BackendBase

__all__ = ["SDEBufferCache"]


class SDEBufferCache:
    """Capacity-bounded pool of reusable temporary arrays.

    The pool is keyed by dtype only; a request takes the smallest pooled buffer
    whose capacity covers it and receives a reshaped view. Buffers returned by
    ``get`` are not zeroed; callers must overwrite the entire array before use.

    Parameters
    ----------
    backend : BackendBase
        Backend used to allocate new buffers when the cache misses.
    max_entries_per_key : int
        Maximum number of buffers kept for each dtype.
    max_buffers : int
        Maximum number of buffers kept in total; the least recently returned
        buffer is dropped when the limit would be exceeded.

    """

    def __init__(
        self,
        backend: BackendBase,
        max_entries_per_key: int = 2,
        *,
        max_buffers: int = 4,
    ) -> None:
        self.backend = backend
        self.max_entries_per_key = max(max_entries_per_key, 1)
        self.max_buffers = max(max_buffers, 1)
        #: dtype name -> list of ``(buffer, capacity)`` pairs
        self._pools: dict[str, list[tuple[Any, int]]] = {}
        #: insertion order of the pooled entries, for bounded eviction
        self._order: list[tuple[str, Any]] = []

    @staticmethod
    def _capacity(buf: Any) -> int:
        """Return the element capacity of the buffer that owns ``buf``."""
        base = getattr(buf, "base", None)
        owner = buf if base is None else base
        size = getattr(owner, "size", None)
        if size is not None:
            return int(size)
        shape = getattr(owner, "shape", ())
        total = 1
        for extent in shape:
            total *= int(extent)
        return total

    @staticmethod
    def _dtype_key(dtype: Any) -> str:
        """Normalise a requested dtype (type object or dtype) to its name."""
        name = getattr(dtype, "name", None)
        if isinstance(name, str):
            return name
        try:
            import numpy as np

            return str(np.dtype(dtype).name)
        except Exception:  # noqa: BLE001 - exotic backend dtype names
            return str(dtype)

    def get(self, shape: tuple[int, ...], dtype: Any) -> Any:
        """Return a buffer of the requested shape and dtype.

        A pooled buffer with sufficient capacity is reused through a view;
        otherwise a new buffer is allocated with ``backend.empty``.
        """
        need = 1
        for extent in shape:
            need *= int(extent)
        if need == 0:
            return self.backend.empty(shape, dtype=dtype)
        key = self._dtype_key(dtype)
        pool = self._pools.get(key)
        choice: tuple[Any, int] | None = None
        if pool is not None:
            for entry in pool:
                if entry[1] >= need and (choice is None or entry[1] < choice[1]):
                    choice = entry
        if choice is None or pool is None:
            return self.backend.empty(shape, dtype=dtype)
        pool.remove(choice)
        self._forget(key, choice[0])
        buffer, _capacity = choice
        return buffer.reshape(-1)[:need].reshape(shape)

    def put(self, buf: Any) -> None:
        """Return a buffer to the pool for reuse by capacity.

        The buffer is retained only while its dtype pool and the total pool
        have room; the oldest entries are dropped first so a long tail of
        shapes can never grow the pool without bound.
        """
        if buf is None:
            return
        base = getattr(buf, "base", None)
        owner = buf if base is None else base
        dtype = getattr(owner, "dtype", None)
        if dtype is None:
            return
        key = self._dtype_key(dtype)
        capacity = self._capacity(owner)
        if capacity <= 0:
            return
        pool = self._pools.setdefault(key, [])
        pool.append((owner, capacity))
        self._order.append((key, owner))
        while len(pool) > self.max_entries_per_key:
            dropped = pool.pop(0)
            self._forget(key, dropped[0])
        while sum(len(item) for item in self._pools.values()) > self.max_buffers:
            oldest_key, oldest = self._order.pop(0)
            entries = self._pools.get(oldest_key, [])
            for index, entry in enumerate(entries):
                if entry[0] is oldest:
                    entries.pop(index)
                    break

    def _forget(self, key: str, buf: Any) -> None:
        """Remove one buffer from the recency order."""
        for index, (entry_key, entry) in enumerate(self._order):
            if entry_key == key and entry is buf:
                self._order.pop(index)
                return

    def clear(self) -> None:
        """Drop all pooled buffers."""
        self._pools.clear()
        self._order.clear()

    def retained_bytes(self) -> int:
        """Total element capacity currently pooled."""
        return sum(capacity for pool in self._pools.values() for _, capacity in pool)
