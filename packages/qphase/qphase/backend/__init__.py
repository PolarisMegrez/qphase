"""qphase: backend subpackage
---------------------------------------------------------
This subpackage defines the abstract computation layer that decouples high-level
algorithms from specific numerical libraries. It provides a unified ``BackendBase``
protocol for array manipulation, linear algebra, random number generation, and FFT
operations, allowing simulations to run seamlessly on different hardware and
software stacks.

Public API
----------
``BackendBase`` : Protocol defining the backend interface contract
``NumpyBackend`` : Reference CPU backend using NumPy
``NumbaBackend`` : JIT-accelerated CPU backend using Numba
``TorchBackend`` : PyTorch backend with CPU/CUDA support
``CuPyBackend`` : GPU-only backend using CuPy for CUDA acceleration
``RngCapabilities``, ``RngRecoverability``, ``RngState``, ``rng_capabilities``,
``export_rng_state``, ``restore_rng_state`` : backend-neutral RNG state contract

Only ``BackendBase``, ``NumpyBackend`` and the RNG state contract are imported
eagerly. The optional backends are resolved on first attribute access
(module-level ``__getattr__``), so ``import qphase`` and ``import qphase.data``
never load CuPy, Numba or PyTorch on a machine where they happen to be
installed; the entry-point registry discovers them from the submodules
regardless.
"""

from typing import Any

from .base import BackendBase
from .numpy_backend import NumpyBackend
from .rng_state import (
    RNG_STATE_FORMAT,
    RNG_STATE_VERSION,
    RngCapabilities,
    RngRecoverability,
    RngState,
    RngStateError,
    RngStateIncompatibleError,
    RngStateUnavailableError,
    export_rng_state,
    require_exact_rng_state,
    restore_rng_state,
    rng_capabilities,
)

__all__ = [
    # Base protocols
    "BackendBase",
    # RNG state contract
    "RNG_STATE_FORMAT",
    "RNG_STATE_VERSION",
    "RngCapabilities",
    "RngRecoverability",
    "RngState",
    "RngStateError",
    "RngStateIncompatibleError",
    "RngStateUnavailableError",
    "export_rng_state",
    "require_exact_rng_state",
    "restore_rng_state",
    "rng_capabilities",
    # Implementations
    "NumpyBackend",
]

#: Optional backends, resolved on first attribute access. Importing them here
#: would load their third-party library (CuPy, Numba, PyTorch) — and, for CuPy,
#: initialize CUDA — for every process that merely touches ``qphase.data``.
_LAZY_BACKEND_EXPORTS = {
    "CuPyBackend": ".cupy_backend",
    "NumbaBackend": ".numba_backend",
    "TorchBackend": ".torch_backend",
}


def __getattr__(name: str) -> Any:
    """Resolve one optional backend class on first access.

    An unavailable optional dependency raises :class:`AttributeError` (chained
    to the import error), so ``hasattr`` keeps reporting the class as absent and
    ``from qphase.backend import CuPyBackend`` still fails with ``ImportError``
    when the library is missing.
    """
    module_name = _LAZY_BACKEND_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    try:
        module = importlib.import_module(module_name, __name__)
    except ImportError as error:  # pragma: no cover - optional dep absent
        raise AttributeError(
            f"qphase.backend.{name} is unavailable: {error}"
        ) from error
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names, including the lazily resolved backends."""
    return sorted({*globals(), *_LAZY_BACKEND_EXPORTS})
