"""Shared CuPy helpers for model-local kernels."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

_BufferT = TypeVar("_BufferT")
_CUPY_KERNEL_CACHE: dict[tuple[str, str, str, tuple[str, ...]], Any] = {}


def _cupy_runtime_ready() -> bool:
    """Whether a CUDA device can be driven at all in this process.

    Only this question is answered by swallowing an error: a process without
    CuPy, or one whose driver exposes no device, never queued device work, so
    there is nothing to wait for. Anything that fails later is a real failure.
    """
    try:
        import cupy as cp
    except ImportError:
        return False
    try:
        return bool(cp.cuda.runtime.getDeviceCount() > 0)
    except Exception:  # noqa: BLE001 - no driver means nothing was queued
        return False


def synchronize_current_stream() -> None:
    """Wait for queued device work, and report the failure of that work.

    The CUDA API is asynchronous: a launch or a computation reports its error
    at the next synchronization, not at the call that queued it. Swallowing the
    error here would let a caller drop the buffers a failing kernel is still
    reading and report the batch as finished, so a real synchronization failure
    is raised to the caller. Only the absence of a CuPy runtime with a device
    is a no-op.
    """
    if not _cupy_runtime_ready():
        return
    import cupy as cp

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
