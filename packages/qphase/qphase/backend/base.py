"""qphase: Backend Protocol Definitions
---------------------------------------------------------
Defines the core interfaces and configuration models for backend implementations.
It establishes the ``BackendBase`` protocol, a comprehensive contract that all
backends must satisfy, covering array operations, linear algebra, random number
generation, FFT, and device management, ensuring uniform behavior across different
computational engines.

Public API
----------
``BackendConfigBase`` : Base configuration class for all backend plugins
``BackendBase`` : Protocol defining the complete backend interface

Notes
-----
This module is dependency-free and must not import numpy, torch, or similar
libraries. Concrete implementations in backend/*.py must implement all methods.

"""

from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from qphase.core.errors import QPhaseRuntimeError
from qphase.core.protocols import PluginBase, PluginConfigBase

from .rng_state import RngCapabilities, RngHandleFootprint, RngState
from .xputil import convert_to_numpy, get_xp

__all__ = [
    "BackendConfigBase",
    "BackendBase",
    "ArrayBase",
]


@dataclass
class ArrayBase:
    """Backend-agnostic array container.

    Attributes
    ----------
    data : Any
        The underlying data array (numpy.ndarray, torch.Tensor, cupy.ndarray).
    meta : dict
        Metadata dictionary.

    """

    data: Any
    meta: dict = field(default_factory=dict)

    @property
    def xp(self):
        """Get the array namespace (numpy/cupy/torch-shim) for this state."""
        return get_xp(self.data)

    def to_numpy(self) -> np.ndarray:
        """Convert data to a NumPy array."""
        return convert_to_numpy(self.data)

    def copy(self) -> "ArrayBase":
        """Return a deep copy of the object."""
        # Try standard copy/clone methods
        if hasattr(self.data, "clone"):  # Torch
            new_data = self.data.clone()
        elif hasattr(self.data, "copy"):  # NumPy/CuPy
            new_data = self.data.copy()
        else:
            # Fallback
            import copy

            new_data = copy.deepcopy(self.data)

        # Use replace to handle subclasses with extra fields automatically
        return replace(self, data=new_data, meta=self.meta.copy())

    def to_backend(self, target_backend: Any) -> "ArrayBase":
        """Convert data to the target backend.

        Parameters
        ----------
        target_backend : BackendBase
            The target backend instance.

        Returns
        -------
        ArrayBase
            A new instance with data on the target backend.

        """
        try:
            # Try direct conversion if backend supports it
            if hasattr(target_backend, "asarray"):
                new_data = target_backend.asarray(self.data)
            else:
                # Fallback: convert to numpy first
                np_data = self.to_numpy()
                new_data = target_backend.asarray(np_data)

            # Use replace to preserve other fields (like t, t0, dt in subclasses)
            return replace(self, data=new_data, meta=self.meta.copy())
        except Exception as e:
            raise QPhaseRuntimeError(
                f"Failed to convert to backend '{target_backend}': {e}"
            ) from e


class BackendConfigBase(PluginConfigBase):
    """Base configuration class for all Backend plugins.

    Provides common fields for all backend configurations:
    - device: Optional device identifier (e.g., "cpu", "cuda:0")
    - float_dtype: Default floating-point dtype
    """

    device: str | None = Field(
        default=None, description="Device identifier (e.g., 'cpu', 'cuda:0')"
    )
    float_dtype: str = Field(
        default="float64", description="Default floating-point dtype"
    )


@runtime_checkable
class BackendBase(PluginBase, Protocol):
    """Backend protocol that extends PluginBase.

    Concrete backends live under this subpackage and must implement the methods
    below. Core layers rely only on this interface; additional methods may be
    provided but must be guarded by capability checks.

    Backend classes must also define:
    - name: ClassVar[str] - Unique identifier for the backend
    - description: ClassVar[str] - Human-readable description
    - config_schema: ClassVar[type[BackendConfigBase]] - Configuration schema

    Methods
    -------
    backend_name() -> str
        Return backend identifier.
    device() -> Optional[str]
        Return device string when applicable (e.g., "cuda:0"), else None.
    capabilities() -> Dict[str, Any]
        Report unified, backend-agnostic features for discovery.
    array/asarray/zeros/empty/empty_like/copy
        Array creation and conversion helpers.
    einsum(subscripts, *operands) -> Any
        General tensor contraction.
    concatenate(arrays, axis=-1) -> Any
        Concatenate along a given axis.
    cholesky(a) -> Any
        Cholesky factorization.
    solve(a, b) -> Any
        Solve batched or unbatched linear systems.
    real(x)/imag(x) -> Any
        Complex helpers to access views of real/imag parts.
    rng(seed) -> Any
        Create an RNG handle.
    randn(rng, shape, dtype) -> Any
        Standard normal sampling.
    spawn_rngs(master_seed, n) -> list[Any]
        Spawn independent RNG streams deterministically.
    rng_capabilities() -> RngCapabilities
        Declare the RNG algorithm and its state recoverability level.
    rng_handle_footprint(rng=None) -> RngHandleFootprint
        Declare the host/device bytes one live generator handle of this
        backend occupies (a device generator keeps its whole cuRAND state
        on the device).
    export_rng_state(rng) -> RngState
        Optional: export an exact state snapshot (only when recoverability is
        'exact').
    restore_rng_state(rng, state) -> Any
        Optional: restore an exported state and return the RNG handle to use.
    fft(x, axis=-1, norm=None) -> Any
        Compute the 1D FFT along the specified axis.
    fftfreq(n, d=1.0) -> Any
        Return the Discrete Fourier Transform sample frequencies.
    mean(x, axis=None) -> Any
        Compute the arithmetic mean along the specified axis.
    abs(x) -> Any
        Calculate the absolute value element-wise.
    stack(arrays, axis=0) -> Any
        Optional helper to stack arrays along a new axis.
    to_device(x, device) -> Any
        Optional helper to move/adapt arrays to a device.

    """

    # Plugin metadata (inherited from PluginBase via implementation)
    # These must be defined as class variables in concrete implementations
    name: ClassVar[str]
    description: ClassVar[str]
    config_schema: ClassVar[type[BackendConfigBase]]

    # Backend operations
    def backend_name(self) -> str: ...
    def device(self) -> str | None: ...
    def capabilities(self) -> dict[str, Any]: ...  # minimal, unified capability keys

    # Array creation / conversion
    def array(self, obj: Any, dtype: Any | None = None) -> Any: ...
    def asarray(self, obj: Any, dtype: Any | None = None) -> Any: ...
    def zeros(self, shape: tuple[int, ...], dtype: Any) -> Any: ...
    def empty(self, shape: tuple[int, ...], dtype: Any) -> Any: ...
    def empty_like(self, x: Any) -> Any: ...
    def copy(self, x: Any) -> Any: ...

    # Basic ops / linalg
    def einsum(self, subscripts: str, *operands: Any) -> Any: ...
    def concatenate(self, arrays: tuple[Any, ...], axis: int = -1) -> Any: ...
    def cholesky(self, a: Any) -> Any: ...
    def solve(self, a: Any, b: Any) -> Any: ...

    # Complex helpers
    def real(self, x: Any) -> Any: ...
    def imag(self, x: Any) -> Any: ...
    def abs(self, x: Any) -> Any: ...
    def mean(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any: ...

    # FFT
    def fft(
        self,
        x: Any,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] | None = None,
    ) -> Any: ...
    def fftfreq(self, n: int, d: float = 1.0) -> Any: ...

    # RNG
    def rng(self, seed: int | None) -> Any: ...
    def randn(self, rng: Any, shape: tuple[int, ...], dtype: Any) -> Any: ...
    def spawn_rngs(self, master_seed: int, n: int) -> list[Any]: ...

    # RNG state (optional; callers must query rng_capabilities() first and go
    # through qphase.backend.rng_state, which never guesses a capability)
    def rng_capabilities(self) -> RngCapabilities: ...
    def rng_handle_footprint(self, rng: Any | None = None) -> RngHandleFootprint: ...
    def export_rng_state(self, rng: Any) -> RngState: ...
    def restore_rng_state(self, rng: Any, state: RngState) -> Any: ...

    # Optional convenience (not required by core, but used opportunistically)
    # Implementers may raise AttributeError if not supported; callers must guard.
    def stack(self, arrays: tuple[Any, ...], axis: int = 0) -> Any: ...
    def to_device(self, x: Any, device: str | None) -> Any: ...  # optional
    def expand_dims(self, x: Any, axis: int) -> Any: ...
    def repeat(self, x: Any, repeats: int, axis: int | None = None) -> Any: ...
    def isnan(self, x: Any) -> Any: ...
    def arange(
        self,
        start: int,
        stop: int | None = None,
        step: int = 1,
        dtype: Any | None = None,
    ) -> Any: ...

    # Additional math / stats helpers (optional expansion for backend-native
    # performance). Callers should fall back to convert_to_numpy + numpy when
    # a backend does not implement these.
    def matmul(self, a: Any, b: Any) -> Any: ...
    def tensordot(
        self, a: Any, b: Any, axes: int | tuple[Any, ...] | None = None
    ) -> Any: ...
    def std(self, x: Any, axis: int | tuple[int, ...] | None = None) -> Any: ...
    def clip(self, x: Any, a_min: Any | None, a_max: Any | None) -> Any: ...
    def where(self, condition: Any, x: Any, y: Any) -> Any: ...
    def sqrt(self, x: Any) -> Any: ...
    def histogram(
        self,
        x: Any,
        bins: int,
        range: tuple[float, float] | None = None,
        density: bool = False,
    ) -> tuple[Any, Any]: ...
    def histogram2d(
        self,
        x: Any,
        y: Any,
        bins: int,
        range: Any | None = None,
        density: bool = False,
    ) -> tuple[Any, Any, Any]: ...
    def fftshift(self, x: Any, axes: int | tuple[int, ...] | None = None) -> Any: ...

    @property
    def pi(self) -> float: ...
