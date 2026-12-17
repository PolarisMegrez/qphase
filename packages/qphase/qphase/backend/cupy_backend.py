"""qphase: CuPy GPU Backend (Experimental)
---------------------------------------------------------
Implements the experimental GPU-only backend using CuPy for NVIDIA CUDA acceleration.
It provides a NumPy-compatible interface for array operations directly on the GPU,
implementing the full ``BackendBase`` protocol to enable high-performance simulations
on CUDA-capable hardware.

Public API
----------
``CuPyBackend`` : GPU backend with CuPy array operations
``CuPyConfig`` : Backend configuration (inherits device/dtype settings)
``_CuPyRNG`` : Internal RNG handle for CuPy RandomState

Notes
-----
- GPU-only backend with NumPy-like API via CuPy
- Full backend protocol with GPU-optimized operations
- Requires CUDA-capable GPU and 'cupy' package

"""

from typing import Any, ClassVar, Literal, cast

try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _CUPY_AVAILABLE = False

    # Create a tiny shim so import errors are explicit when used
    class _CPShim:  # pragma: no cover
        def __getattr__(self, name):
            raise ImportError("cupy is required for the CuPy backend")

    cp = _CPShim()

import numpy as np

from qphase.backend.base import BackendBase as Backend
from qphase.backend.base import BackendConfigBase
from qphase.backend.rng_state import (
    RngCapabilities,
    RngHandleFootprint,
    RngRecoverability,
    RngState,
    RngStateUnavailableError,
)

__all__ = [
    "CuPyBackend",
]

_CUPY_VERSION: str = (
    getattr(cp, "__version__", "unknown") if _CUPY_AVAILABLE else "unavailable"
)
_CUPY_DEFAULT_BIT_GENERATOR: str = "xorwow"

#: Declared device bytes of one live cuRAND generator handle of this backend.
#: The XORWOW state buffer of the verified CuPy build is 1,376,256 B (1.3 MiB)
#: — three orders of magnitude above the few hundred bytes a host generator
#: needs — so a plan that bills handles as "a small dictionary" under-counts a
#: device ensemble outright. This is *this backend's* declaration, read from the
#: live state buffer when a handle exists
#: (:meth:`CuPyBackend.rng_handle_footprint`), never a generic constant for all
#: backends; callers add their own safety factor on top.
_CUPY_HANDLE_BYTES: int = 1_376_256

#: Evidence behind ``CuPyBackend.rng_capabilities().recoverability``; verified
#: against the installed CuPy, never assumed.
_CUPY_STATE_EVIDENCE = (
    "cupy {version} cupy.random.Generator exposes no documented serializable "
    "state: bit_generator.state is a method returning an opaque cuRAND handle "
    "pointer, cupy.random.RandomState has no get_state(), and pickling a "
    "Generator raises TypeError; only the private _state device buffer "
    "round-trips, which is an undocumented blob and not a versioned state "
    "contract. Recovery replays from the last committed batch boundary instead "
    "of restoring an arbitrary time point."
)


class CuPyConfig(BackendConfigBase):
    """Configuration for CuPy backend."""

    pass  # device 和 float_dtype 来自 BackendConfigBase


class _CuPyRNG:
    """CuPy-backed random number generator handle (internal).

    Lightweight wrapper used by CuPyBackend to provide RNGBase-compatible
    seeding and stream spawning semantics using the modern Generator API.
    """

    def __init__(self, seed: int | None):
        # Use modern Generator API (CuPy >= 9.0)
        if seed is None:
            self._gen = cp.random.default_rng()
        else:
            self._gen = cp.random.default_rng(int(seed))

    @classmethod
    def from_generator(cls, gen: Any) -> "_CuPyRNG":
        """Wrap an existing CuPy Generator."""
        instance = cls.__new__(cls)
        instance._gen = gen
        return instance

    def generator(self):
        return self._gen

    def seed(self, value: int | None) -> None:
        if value is None:
            self._gen = cp.random.default_rng()
        else:
            self._gen = cp.random.default_rng(int(value))

    def spawn(self, n: int) -> list["_CuPyRNG"]:
        # Prefer CuPy's native Generator.spawn() when available (cupy >= 13).
        # Otherwise fall back to NumPy SeedSequence for stable integer seeds.
        if hasattr(self._gen, "spawn"):
            try:
                return [_CuPyRNG.from_generator(g) for g in self._gen.spawn(n)]
            except Exception:
                pass

        import numpy as _np

        # Extract current state or seed if possible, but for simplicity and robustness
        # we create a new SeedSequence. In a rigorous implementation, we should
        # track the SeedSequence.
        ss = _np.random.SeedSequence()
        children = ss.spawn(n)
        result: list[_CuPyRNG] = []
        for child in children:
            s = int(child.generate_state(1, dtype=_np.uint64)[0])
            r = _CuPyRNG(s)
            result.append(r)
        return result


class CuPyBackend(Backend):
    """CuPy implementation of the Backend protocol (experimental).

    Provides minimal, NumPy-like array/RNG operations on the GPU via CuPy so
    the engine and domains can remain backend-agnostic. Designed to satisfy
    the BackendBase contract; some optional helpers are provided when useful.

    Methods
    -------
    backend_name() -> str
        Return backend identifier ("cupy").
    device() -> Optional[str]
        Return device string (e.g., "cuda:0" when detectable).
    asarray(obj, dtype=None) -> Any
        Convert input to a CuPy array.
    array(obj, dtype=None) -> Any
        Alias of asarray.
    zeros(shape, dtype) / empty(shape, dtype) / empty_like(x)
        Array creation helpers on device.
    copy(x) -> Any
        Deep copy on device.
    einsum(subscripts, *operands) -> Any
        Contract arrays with optional optimization.
    cholesky(a) -> Any
        Cholesky factorization via cupy.linalg.
    rng(seed) -> Any
        Create a RNG handle; spawn_rngs(master_seed, n) -> list[Any].
    randn(rng, shape, dtype) -> Any
        Standard normal samples on device.
    real(x)/imag(x)/abs(x)
        Complex helpers.
    concatenate(arrays, axis=-1)/stack(arrays, axis=0)
        Joining helpers on device.
    to_device(x, device)
        No-op; arrays already on device.
    capabilities() -> dict
        Report capabilities and flags for feature detection.

    Examples
    --------
    >>> be = CuPyBackend()
    >>> r = be.rng(1234)
    >>> z = be.randn(r, (2, 3), dtype=None)
    >>> z.shape
    (2, 3)

    """

    name: ClassVar[str] = "cupy"
    description: ClassVar[str] = (
        "CuPy implementation of the Backend protocol (GPU only)."
    )
    config_schema: ClassVar[type[CuPyConfig]] = CuPyConfig

    def __init__(self, config: CuPyConfig | None = None, **kwargs: Any) -> None:
        """Initialize CuPy backend with configuration.

        Reuses CuPy's process-default memory pool and stores a stream handle
        for explicit synchronization. A backend instance must not replace the
        process-global allocator while arrays owned by another instance remain
        alive. Device selection is intentionally left to the environment
        (single-GPU setups); multi-GPU switching is out of scope here.
        """
        self.config = config or CuPyConfig()
        _ = kwargs

        # The default pool already provides allocation reuse. Installing one
        # global allocator per backend breaks ownership when backend instances
        # coexist with arrays allocated by an earlier pool.
        self._memory_pool: Any = None
        if _CUPY_AVAILABLE:
            try:
                self._memory_pool = cp.get_default_memory_pool()
            except Exception:
                self._memory_pool = None

        # Stream handle for synchronization. Operations use CuPy's default
        # stream semantics; this handle is exposed for explicit sync calls.
        self._stream: Any = None
        if _CUPY_AVAILABLE:
            try:
                self._stream = cp.cuda.get_current_stream()
            except Exception:
                self._stream = None

    # Identification
    def backend_name(self) -> str:
        return "cupy"

    def runtime_resources(self) -> dict[str, int]:
        """Return current device-memory facts for execution planning."""
        free, total = cp.cuda.runtime.memGetInfo()
        return {
            "available_memory_bytes": int(free),
            "total_memory_bytes": int(total),
        }

    def device(self) -> str | None:
        # Return configured device if set, otherwise current device
        if self.config.device:
            return self.config.device
        try:
            dev = cp.cuda.runtime.getDevice()
            return f"cuda:{dev}"
        except Exception:
            return "cuda"

    # Array creation / conversion
    def asarray(self, x: Any, dtype: Any | None = None) -> Any:
        return cp.asarray(x, dtype=dtype) if dtype is not None else cp.asarray(x)

    def array(self, x: Any, dtype: Any | None = None) -> Any:
        return self.asarray(x, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: Any) -> Any:
        return cp.zeros(shape, dtype=dtype)

    def empty(self, shape: tuple[int, ...], dtype: Any) -> Any:
        return cp.empty(shape, dtype=dtype)

    def empty_like(self, x: Any) -> Any:
        return cp.empty_like(x)

    def copy(self, x: Any) -> Any:
        return cp.array(x, copy=True)

    # Ops / linalg
    def einsum(self, subscripts: str, *operands: Any) -> Any:
        return cp.einsum(subscripts, *operands, optimize=True)

    def cholesky(self, a: Any) -> Any:
        return cp.linalg.cholesky(a)

    def solve(self, a: Any, b: Any) -> Any:
        return cp.linalg.solve(a, b)

    def rng(self, seed: int | None) -> Any:
        return _CuPyRNG(seed)

    def spawn_rngs(self, master_seed: int, n: int) -> list[Any]:
        # Prefer CuPy's native spawn when available (cupy >= 13). Otherwise
        # fall back to NumPy SeedSequence to derive independent integer seeds.
        root = _CuPyRNG(master_seed)
        gen = root.generator()
        if hasattr(gen, "spawn"):
            try:
                return [_CuPyRNG.from_generator(g) for g in gen.spawn(n)]
            except Exception:
                pass

        ss = np.random.SeedSequence(master_seed)
        children = ss.spawn(n)
        rngs: list[Any] = []
        for child in children:
            s = int(child.generate_state(1, dtype=np.uint64)[0])
            rngs.append(_CuPyRNG(s))
        return rngs

    def normal(self, rng: Any, shape: tuple[int, ...], dtype: Any) -> Any:
        rr = cast(_CuPyRNG, rng)
        out = rr._gen.standard_normal(size=shape)
        # Cast on device if needed
        return out.astype(dtype if dtype is not None else cp.float64, copy=False)

    def randn(self, rng: Any, shape: tuple[int, ...], dtype: Any) -> Any:
        return self.normal(rng, shape, dtype)

    def randn_into(self, rng: Any, out: Any) -> Any:
        """Fill a reusable device buffer without a float64 temporary when safe."""
        rr = cast(_CuPyRNG, rng)
        if out.dtype == cp.dtype(cp.float64) and out.flags.c_contiguous:
            rr._gen.standard_normal(size=out.shape, dtype=cp.float64, out=out)
        else:
            out[...] = rr._gen.standard_normal(size=out.shape).astype(
                out.dtype, copy=False
            )
        return out

    # -------------------------------------------------------------------------
    # RNG state capability (replay only: cuRAND state is not exportable)
    # -------------------------------------------------------------------------

    def rng_handle_footprint(self, rng: Any | None = None) -> RngHandleFootprint:
        """Declare the device bytes one live cuRAND generator handle occupies.

        A CuPy generator keeps its whole cuRAND state in a device buffer, so the
        handle is billed on the device, not the host. The live state buffer is
        read when a handle is at hand; a plan, which runs before any generator
        exists, is billed this backend's declared state size.
        """
        measured = 0
        # The handle is either a bare cupy Generator or this backend's wrapper
        # around one; the private state buffer hangs off its bit generator.
        generator = getattr(rng, "_gen", rng)
        bit_generator = getattr(generator, "bit_generator", generator)
        state = getattr(bit_generator, "_state", None)
        nbytes = getattr(state, "nbytes", None)
        if isinstance(nbytes, int) and nbytes > 0:
            measured = int(nbytes)
        return RngHandleFootprint(
            device_bytes=measured or _CUPY_HANDLE_BYTES,
            measured=measured > 0,
            note=(
                f"cupy {_CUPY_VERSION} cuRAND {_CUPY_DEFAULT_BIT_GENERATOR} keeps "
                f"its state in a device buffer ({_CUPY_HANDLE_BYTES} B declared "
                "by this backend)"
            ),
        )

    def rng_capabilities(self) -> RngCapabilities:
        """Report the replay-only RNG state recoverability of CuPy generators.

        The device generator has no supported arbitrary-time-point state export,
        so the backend never claims exact restoration; see
        ``_CUPY_STATE_EVIDENCE`` for the verified facts.
        """
        return RngCapabilities(
            backend="cupy",
            algorithm=f"cupy.{_CUPY_DEFAULT_BIT_GENERATOR}",
            recoverability=RngRecoverability.REPLAY_ONLY,
            device=self.device(),
            device_bound=True,
            notes=_CUPY_STATE_EVIDENCE.format(version=_CUPY_VERSION),
        )

    def export_rng_state(self, rng: Any) -> RngState:
        """Refuse: a CuPy generator has no supported exact state export."""
        raise RngStateUnavailableError(
            f"CuPy backend cannot export an exact RNG state "
            f"({_CUPY_STATE_EVIDENCE.format(version=_CUPY_VERSION)})",
            hint=(
                "Recover by replaying the interrupted work unit from the last "
                "committed batch boundary; do not reseed the stream."
            ),
        )

    def restore_rng_state(self, rng: Any, state: RngState) -> Any:
        """Refuse: a CuPy generator has no supported exact state restore."""
        raise RngStateUnavailableError(
            f"CuPy backend cannot restore an exact RNG state "
            f"({_CUPY_STATE_EVIDENCE.format(version=_CUPY_VERSION)})",
            hint=(
                "Recover by replaying the interrupted work unit from the last "
                "committed batch boundary; do not reseed the stream."
            ),
        )

    def real(self, x: Any) -> Any:
        return cp.real(x)

    def imag(self, x: Any) -> Any:
        return cp.imag(x)

    def abs(self, x: Any) -> Any:
        return cp.abs(x)

    def mean(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
        return cp.mean(x, axis=axis)

    def fft(
        self,
        x: Any,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] | None = None,
    ) -> Any:
        return cp.fft.fft(x, axis=axis, norm=norm)

    def fftfreq(self, n: int, d: float = 1.0) -> Any:
        return cp.fft.fftfreq(n, d=d)

    def concatenate(self, arrays: tuple[Any, ...], axis: int = -1) -> Any:
        return cp.concatenate(arrays, axis=axis)

    # Optional helpers
    def stack(self, arrays: tuple[Any, ...], axis: int = 0) -> Any:
        return cp.stack(arrays, axis=axis)

    def to_device(self, x: Any, device: str | None) -> Any:
        return x  # cp arrays already on device

    def expand_dims(self, x: Any, axis: int) -> Any:
        return cp.expand_dims(x, axis=axis)

    def repeat(self, x: Any, repeats: int, axis: int | None = None) -> Any:
        return cp.repeat(x, repeats, axis=axis)

    def isnan(self, x: Any) -> Any:
        return cp.isnan(x)

    def arange(
        self,
        start: int,
        stop: int | None = None,
        step: int = 1,
        dtype: Any | None = None,
    ) -> Any:
        return cp.arange(start, stop, step, dtype=dtype)

    # Additional math / stats helpers
    def matmul(self, a: Any, b: Any) -> Any:
        return cp.matmul(a, b)

    def tensordot(
        self, a: Any, b: Any, axes: int | tuple[Any, ...] | None = None
    ) -> Any:
        return cp.tensordot(a, b, axes=axes if axes is not None else 2)

    def std(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any:
        return cp.std(x, axis=axis)

    def clip(self, x: Any, a_min: Any | None, a_max: Any | None) -> Any:
        return cp.clip(x, a_min, a_max)

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        return cp.where(condition, x, y)

    def sqrt(self, x: Any) -> Any:
        return cp.sqrt(x)

    def histogram(
        self,
        x: Any,
        bins: int,
        range: tuple[float, float] | None = None,
        density: bool = False,
    ) -> tuple[Any, Any]:
        return cp.histogram(x, bins=bins, range=range, density=density)

    def histogram2d(
        self,
        x: Any,
        y: Any,
        bins: int,
        range: Any | None = None,
        density: bool = False,
    ) -> tuple[Any, Any, Any]:
        return cp.histogram2d(x, y, bins=bins, range=range, density=density)

    def fftshift(self, x: Any, axes: int | tuple[int, ...] | None = None) -> Any:
        return cp.fft.fftshift(x, axes=axes)

    @property
    def pi(self) -> float:
        return cp.pi

    # Stream / memory management
    def synchronize(self) -> None:
        """Synchronize the CuPy stream."""
        if self._stream is not None:
            self._stream.synchronize()
        elif _CUPY_AVAILABLE:
            cp.cuda.Device().synchronize()

    def free_all_blocks(self) -> None:
        """Release free blocks held by CuPy's process-default memory pool.

        The pool is shared by every CuPyBackend instance in this process.
        Live device arrays remain valid, but cached free blocks used by other
        instances are also released.
        """
        if self._memory_pool is not None:
            self._memory_pool.free_all_blocks()

    # Capabilities
    def capabilities(self) -> dict:
        return {
            "device": self.device(),
            "optimized_contractions": True,
            "supports_complex_view": False,
            "real_imag_split": True,
            "stack": True,
            "to_device": True,
            "cupy": _CUPY_AVAILABLE,
        }
