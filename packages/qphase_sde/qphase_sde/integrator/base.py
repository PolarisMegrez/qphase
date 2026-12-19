"""qphase_sde: Integrator Base Protocols
---------------------------------------------------------
Minimal contracts for single-step SDE integrators.
These protocols define the core integration interface for
stochastic differential equations.

This module is dependency-light and safe to import in any environment.

Public API
----------
``Integrator`` : Protocol for SDE integrators.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from qphase.backend.base import BackendBase

    from qphase_sde.model import NoiseSpec, SDEModel

__all__ = [
    "ChunkIntegrator",
    "ChunkStepResult",
    "Integrator",
    "draw_standard_normal",
]


@dataclass(frozen=True)
class ChunkStepResult:
    """Result of advancing multiple fixed steps in one operation."""

    final_state: Any
    saved_states: Any


def draw_standard_normal(
    rng: Any, shape: tuple[int, ...], dtype: Any, backend: Any
) -> Any:
    """Draw standard-normal noise through the integrator-facing RNG contract.

    ``rng`` is either ``None``, a backend-native RNG handle (drawn via
    ``backend.randn``), or a facade exposing the standard Generator
    ``normal(size=...)`` API — for example the engine's grouped-stream
    facade, which keeps per-group stream provenance without exposing any
    engine-private container to integrators or backends. The draw is cast
    to ``dtype`` on the backend.
    """
    draw = getattr(rng, "normal", None)
    if callable(draw):
        return backend.asarray(draw(size=shape), dtype=dtype)
    return backend.randn(rng, shape, dtype=dtype)


@runtime_checkable
class ChunkIntegrator(Protocol):
    """Optional capability for fused multi-step fixed integration.

    ``save_offsets`` may be empty when a chunk lies entirely inside a warm-up
    interval. Implementations must still advance the final state and return a
    saved-state array with a zero-length sample axis.

    ``noise_layout`` is passed only when the model's fused chunk entry declared
    the physical noise addressing it reads (see
    :mod:`qphase_sde.numerics.noise_layout`); an integrator that does not
    implement ``chunk_noise_capability`` receives the historical convention,
    which is one ``(C, B, Z)`` standard-normal block already scaled by
    ``sqrt(dt)``.
    """

    def supports_chunk_step(self, model: Any, backend: Any) -> bool: ...

    def chunk_noise_capability(self, model: Any, backend: Any) -> tuple[str, bool]:
        """Return ``(layout, applies_scale)`` of this fused chunk entry."""
        ...

    def step_chunk(
        self,
        y: Any,
        t: float,
        dt: float,
        model: Any,
        noise: Any,
        backend: Any,
        *,
        n_steps: int,
        save_offsets: tuple[int, ...],
        record_modes: tuple[int, ...],
        noise_layout: Any | None = None,
    ) -> ChunkStepResult: ...


@runtime_checkable
class Integrator(Protocol):
    """Protocol for single-step SDE integrators returning an increment ``dy``.

    Implementations advance the solution by producing an increment ``dy`` such
    that ``y_next = y + dy``. Integrators MUST NOT mutate the input ``y`` and
    MUST return an array with the same shape as ``y``. Advanced schemes may
    optionally expose capabilities like adaptive stepping or strided-state
    handling, which callers should feature-detect at runtime.

    Methods
    -------
    step(y, t, dt, model, noise, backend)
      Compute one-step increment ``dy`` without mutating inputs.

    Parameters
    ----------
        y : Any
          State array with shape ``(n_traj, n_modes)``.
        t : float
          Current simulation time.
        dt : float
          Time step size (positive).
        model : SDEModel
          SDE model providing drift and diffusion functions.
        noise : NoiseSpec
          Noise specification for the integration.
        backend : BackendBase
          Active backend providing array operations.

    Returns
    -------
        Any
          Increment ``dy`` with the same shape as ``y``.

    reset()
      Optional. Reset any internal caches or stateful buffers.

    supports_adaptive_step()
      Optional. Return True if the integrator can adapt ``dt`` internally.

    supports_strided_state()
      Optional. Return True if the integrator supports strided or partitioned
      state layouts.

    Examples
    --------
    >>> from qphase_sde.integrator import EulerMaruyama
    >>> integrator = EulerMaruyama()
    >>> dy = integrator.step(y, t, dt, model, noise, backend)

    """

    def step(
        self,
        y: Any,
        t: float,
        dt: float,
        model: "SDEModel",
        noise: Any,
        backend: "BackendBase",
    ) -> Any:
        """Compute one-step increment ``dy`` without mutating inputs.

        Parameters
        ----------
        y : Any
            State array with shape ``(n_traj, n_modes)``.
        t : float
            Current simulation time.
        dt : float
            Time step size (positive).
        model : SDEModel
            SDE model providing drift and diffusion.
        noise : Any
            Noise specification or increment (dW) for the integration.
        backend : BackendBase
            Active backend providing array operations.

        Returns
        -------
        Any
            Increment ``dy`` with the same shape as ``y``.

        """
        ...

    def step_adaptive(
        self,
        y: Any,
        t: float,
        dt: float,
        tol: float,
        model: "SDEModel",
        noise: "NoiseSpec",
        backend: "BackendBase",
        rng: Any = None,
    ) -> tuple[Any, float, float, float]:
        """Perform one adaptive step (optional).

        Parameters
        ----------
        y : Any
            State array.
        t : float
            Current time.
        dt : float
            Proposed step size.
        tol : float
            Error tolerance.
        model : SDEModel
            Model definition.
        noise : NoiseSpec
            Noise specification.
        backend : BackendBase
            Backend for array ops.
        rng : Any, optional
            Random number generator state/object: a backend-native RNG
            handle or a facade exposing the standard Generator
            ``normal(size=...)`` API. Implementations should draw through
            ``draw_standard_normal`` so grouped-stream facades work without
            backend knowledge of engine-private types.

        Returns
        -------
        tuple[Any, float, float, float]
            (y_next, t_next, dt_next, error)

        """
        ...

    # Optional capabilities
    def reset(self) -> None:
        """Reset any internal caches or stateful buffers (optional)."""
        ...

    def supports_adaptive_step(self) -> bool:
        """Return True if the integrator supports adaptive ``dt`` (optional)."""
        ...

    def supports_strided_state(self) -> bool:
        """Return True if strided/partitioned state layouts are supported (optional)."""
        ...
