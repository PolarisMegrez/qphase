"""Shared CuPy helpers for model-local kernels."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

_BufferT = TypeVar("_BufferT")
_CUPY_KERNEL_CACHE: dict[tuple[str, str, str, tuple[str, ...]], Any] = {}


def synchronize_current_stream(*, device_active: bool | None = None) -> None:
    """Wait for queued device work, and report the failure of that work.

    The CUDA API is asynchronous: a launch or a computation reports its error
    at the next synchronization, not at the call that queued it. Swallowing the
    error here would let a caller drop the buffers a failing kernel is still
    reading and report the batch as finished, so a real synchronization failure
    is raised to the caller.

    Whether there is anything to wait for is decided by a fact, never by
    swallowing a failure:

    * ``device_active=True`` — the caller queued device work through its own
      CuPy buffers in this process; it is synchronized without any device query;
    * ``device_active=False`` — the caller proved it submitted no device work
      (a CPU-only run, or a provider that never launched); there is nothing to
      wait for;
    * ``device_active=None`` — the caller has no such fact. A process without
      CuPy has no CUDA stream at all, so that is the no-op; a query or a
      synchronization that fails is raised, because neither proves that nothing
      was queued.
    """
    if device_active is False:
        return
    try:
        import cupy as cp
    except ImportError:
        if device_active is True:
            raise
        return
    if device_active is None and not bool(cp.cuda.runtime.getDeviceCount() > 0):
        return
    cp.cuda.get_current_stream().synchronize()


def compile_cached_kernel(
    name: str, dtype: str, code: str, *, options: tuple[str, ...] = ()
) -> Any:
    """Compile and process-cache a model-owned CuPy RawKernel."""
    import cupy as cp

    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    key = (name, dtype, digest, options)
    if key in _CUPY_KERNEL_CACHE:
        return _CUPY_KERNEL_CACHE[key]
    slug = dtype.replace("<", "_").replace(">", "_").replace(",", "_").replace(" ", "_")
    function_name = f"{name}_{slug}"
    source = code.replace(f"__{name}_func__", function_name)
    kernel = cp.RawKernel(source, function_name, options=options)
    kernel.compile()
    _CUPY_KERNEL_CACHE[key] = kernel
    return kernel


def broadcast_param(value: Any, n: int, dtype: Any = None) -> Any:
    """Return a CuPy parameter array with shape ``(n,)``."""
    import cupy as cp

    dtype = cp.float64 if dtype is None else dtype
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        arr = cp.asarray(value)
        if arr.shape == (n,):
            return arr.astype(dtype, copy=False)
        if arr.size == 1:
            return cp.full((n,), float(arr.item()), dtype=dtype)
    return cp.full((n,), float(value), dtype=dtype)


#: Physical noise layouts a fused chunk entry may declare (see
#: :mod:`qphase_sde.numerics.noise_layout`).
CHUNK_NOISE_STEP_TRAJECTORY = "step_trajectory"
CHUNK_NOISE_LOGICAL_GROUP_BLOCK = "logical_group_block"


def resolve_chunk_noise(
    noise: Any,
    *,
    label: str,
    n_steps: int,
    n_rows: int,
    noise_dim: int,
    noise_layout: Any | None,
) -> tuple[int, tuple[int, int, int, int], float]:
    """Validate one fused chunk's noise buffer against its declared layout.

    Returns ``(layout_code, addressing, scale)``: the kernel's layout code
    (``0`` for the historical ``(C, rows, Z)`` block, ``1`` for one contiguous
    block per logical RNG group), the four addressing scalars
    ``(rows_per_point, group_size, groups_per_point, tail_group_rows)`` — unused
    by the historical layout — and the ``sqrt(dt)`` the entry applies to every
    deviate itself (``1.0`` when the caller already scaled the buffer, which
    multiplies each value by exactly one and therefore keeps it bit-identical).
    """
    if noise_layout is None:
        expected = (int(n_steps), int(n_rows), int(noise_dim))
        if tuple(noise.shape) != expected:
            raise ValueError(
                f"{label} noise must have shape {expected}; got {noise.shape}"
            )
        return 0, (1, 1, 1, 1), 1.0
    name = str(noise_layout.name)
    if name != CHUNK_NOISE_LOGICAL_GROUP_BLOCK:
        raise ValueError(
            f"{label} cannot read noise layout {name!r}; it implements "
            f"{CHUNK_NOISE_LOGICAL_GROUP_BLOCK!r}"
        )
    declared = (
        int(noise_layout.n_steps),
        int(noise_layout.n_rows),
        int(noise_layout.noise_dim),
    )
    advanced = (int(n_steps), int(n_rows), int(noise_dim))
    if declared != advanced:
        raise ValueError(
            f"{label} noise layout declares {declared} but this call advances "
            f"{advanced}"
        )
    elements = int(noise_layout.n_elements)
    if tuple(noise.shape) != (elements,):
        raise ValueError(
            f"{label} noise layout needs one flat buffer of {elements} deviates; "
            f"got shape {tuple(noise.shape)}"
        )
    addressing = (
        int(noise_layout.rows_per_point),
        int(noise_layout.group_size),
        int(noise_layout.groups_per_point),
        int(noise_layout.tail_group_rows),
    )
    scale = noise_layout.scale
    return 1, addressing, 1.0 if scale is None else float(scale)


def get_lru_buffer(
    cache: dict[Any, _BufferT],
    keys: list[Any],
    key: Any,
    factory: Callable[[], _BufferT],
    *,
    max_entries: int = 2,
) -> _BufferT:
    """Return a cached device buffer while bounding retained shape variants.

    The oldest entry is dropped *before* the replacement is allocated, so a
    shape transition never holds the old and the new buffer at the same time.
    """
    if key in cache:
        keys.remove(key)
        keys.append(key)
        return cache[key]
    while keys and len(keys) >= max_entries:
        del cache[keys.pop(0)]
    value = factory()
    cache[key] = value
    keys.append(key)
    return value
