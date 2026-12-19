"""Public contracts and shared utilities for local SDE model plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from functools import cache, lru_cache
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict
from qphase.backend.xputil import get_xp
from qphase_sde.model import FunctionalSDEModel

from .kernels.base import ModelKernelPlugin, ModelKernelRegistry

__all__ = ["QPSGenBackedSDEModel", "ModelConfig", "SDEModelPlugin"]


class ModelConfig(BaseModel):
    """Strict base schema for model plugin configuration."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


class SDEModelPlugin(ABC):
    """Base class for local diffusive SDE model plugins."""

    name: ClassVar[str]
    description: ClassVar[str]
    config_schema: ClassVar[type[ModelConfig]]
    mode_count: ClassVar[int]
    noise_basis_name: ClassVar[str] = "complex"

    #: Whether :meth:`cam_hamiltonian` and :meth:`cam_diffusion` accept a *stack* of
    #: state matrices ``(..., modes, modes)`` and answer one matrix per state. A CAM
    #: reconstruction samples thousands of states along a manifold; this flag is how
    #: it knows it may ask once instead of per state. The shipped models build their
    #: matrices with ``...`` indexing only, so the flag is on by default — a model
    #: whose primitives handle exactly one matrix must set it to ``False``, and a
    #: consumer falls back to the single-matrix call rather than guessing.
    supports_batched_matrices: ClassVar[bool] = True

    def __init__(self, config: ModelConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise TypeError("provide either config or keyword parameters, not both")
        source: Any = kwargs if config is None else config.model_dump()
        self.config = self.config_schema.model_validate(source)
        self._params = self.config.model_dump()
        self._kernel_registry = ModelKernelRegistry()
        for provider in self.kernel_plugins():
            self._kernel_registry.register(provider)

    def kernel_plugins(self) -> Iterable[ModelKernelPlugin]:
        """Return accelerated implementations owned by this model."""
        return ()

    def release_kernel_buffers(self) -> None:
        """Ask every model kernel provider to drop its retained device buffers.

        Invoked by the streamed driver at a batch boundary, before the consumer
        states are released so each provider orders its own stream first; a
        failure of that ordering propagates and the consumer states are still
        released, so a buffer cached by one batch is never carried into the
        next one and the batch is never reported as finished.
        """
        for provider in self._kernel_registry.providers():
            release = getattr(provider, "release_device_buffers", None)
            if callable(release):
                release()

    @property
    def n_modes(self) -> int:
        return self.mode_count

    @property
    def noise_basis(self) -> str:
        return self.noise_basis_name

    @property
    def noise_dim(self) -> int:
        return 2 * self.mode_count if self.noise_basis == "complex" else self.mode_count

    @property
    def params(self) -> dict[str, Any]:
        return self._params

    @staticmethod
    def parameter(params: dict[str, Any], name: str, xp: Any) -> Any:
        """Move an array-valued scan parameter to the active backend."""
        value = params[name]
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            return xp.asarray(value)
        return value

    def diagonal_complex_diffusion(self, y: Any, diagonal: Iterable[Any]) -> Any:
        """Factor a non-negative diagonal complex covariance matrix."""
        xp = get_xp(y)
        diffusion = xp.zeros((y.shape[0], self.n_modes, self.n_modes), dtype=y.dtype)
        for mode, value in enumerate(diagonal):
            value = xp.asarray(value, dtype=y.real.dtype)
            diffusion[:, mode, mode] = xp.sqrt(xp.clip(value, 0.0, None))
        return diffusion

    def cam_solution_sort_key(self, state: Any, params: dict[str, Any]) -> float:
        """Return the default per-point ordering key for CAM steady states."""
        del params
        value = get_xp(state).real(state[..., 0, 0])
        return float(value.item() if hasattr(value, "item") else value)

    @abstractmethod
    def drift(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        """Return the Ito drift vector."""

    @abstractmethod
    def drift_matrix(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        """Return ``A(y,t)`` satisfying ``drift=A@y``."""

    @abstractmethod
    def diffusion(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        """Return a factor of the complex diffusion covariance."""

    def has_kernelized_terms(self, backend: Any) -> bool:
        return self._kernel_registry.supports(
            "euler_maruyama", backend, operation="terms"
        )

    def kernelized_terms(
        self, y: Any, t: float, params: dict[str, Any], backend: Any
    ) -> tuple[Any, Any]:
        del t
        terms = self._kernel_registry.resolve(
            "euler_maruyama", backend, operation="terms"
        )
        return terms(y, params, backend)

    def supports_fused_step(self, scheme: str, backend: Any) -> bool:
        return self._kernel_registry.supports(scheme, backend, operation="step")

    def fused_step(
        self,
        scheme: str,
        y: Any,
        t: float,
        dt: float,
        params: dict[str, Any],
        noise: Any,
        backend: Any,
    ) -> Any:
        step = self._kernel_registry.resolve(scheme, backend, operation="step")
        return step(y, t, dt, params, noise, backend)

    def supports_fused_chunk(self, scheme: str, backend: Any) -> bool:
        return self._kernel_registry.supports(scheme, backend, operation="step_chunk")

    def fused_chunk_noise(self, scheme: str, backend: Any) -> tuple[str, bool]:
        """Return the noise convention this model's fused chunk entry reads.

        ``(layout, applies_scale)`` of the provider registered for the scheme
        and backend; a model without such a provider answers the historical
        ``("step_trajectory", False)``, which is the input convention the
        engine has always used.
        """
        return self._kernel_registry.noise_capability(
            scheme, backend, operation="step_chunk"
        )

    def fused_step_chunk(
        self,
        scheme: str,
        y: Any,
        t: float,
        dt: float,
        params: dict[str, Any],
        noise: Any,
        backend: Any,
        *,
        n_steps: int,
        save_offsets: tuple[int, ...],
        record_modes: tuple[int, ...],
        noise_layout: Any | None = None,
    ) -> tuple[Any, Any]:
        step_chunk = self._kernel_registry.resolve(
            scheme, backend, operation="step_chunk"
        )
        extra = {} if noise_layout is None else {"noise_layout": noise_layout}
        return step_chunk(
            y,
            t,
            dt,
            params,
            noise,
            backend,
            n_steps=n_steps,
            save_offsets=save_offsets,
            record_modes=record_modes,
            **extra,
        )

    def to_diffusive_sde_model(self) -> FunctionalSDEModel:
        return FunctionalSDEModel(
            name=self.name,
            n_modes=self.n_modes,
            noise_basis=self.noise_basis,
            noise_dim=self.noise_dim,
            params=self.params,
            drift=self.drift,
            diffusion=self.diffusion,
            drift_matrix=self.drift_matrix,
        )


def _canonical_hermitian_vector(state: Any, xp: Any) -> Any:
    n_modes = int(state.shape[-1])
    pairs = tuple((i, j) for i in range(n_modes) for j in range(i + 1, n_modes))
    values = [xp.real(state[..., index, index]) for index in range(n_modes)]
    values.extend(xp.real(state[..., i, j]) for i, j in pairs)
    values.extend(xp.imag(state[..., i, j]) for i, j in pairs)
    return xp.stack(values, axis=-1)


def _positive_semidefinite_factor(covariance: Any, xp: Any) -> Any:
    """Return a deterministic lower factor for a small Hermitian PSD matrix."""
    n_modes = int(covariance.shape[-1])
    factor = xp.zeros_like(covariance)
    tolerance = xp.finfo(covariance.real.dtype).eps
    for column in range(n_modes):
        diagonal = xp.real(covariance[..., column, column])
        if column:
            previous = factor[..., column, :column]
            diagonal = diagonal - xp.sum(previous * xp.conj(previous), axis=-1).real
        pivot = xp.sqrt(xp.clip(diagonal, 0.0, None))
        factor[..., column, column] = pivot
        usable = pivot > tolerance
        denominator = xp.where(usable, pivot, 1.0)
        for row in range(column + 1, n_modes):
            residual = covariance[..., row, column]
            if column:
                residual = residual - xp.sum(
                    factor[..., row, :column] * xp.conj(factor[..., column, :column]),
                    axis=-1,
                )
            factor[..., row, column] = xp.where(usable, residual / denominator, 0.0)
    return factor


class _CompiledQPSGenMatrix:
    """Backend-aware scalar compilation of one qpsgen symbolic matrix."""

    def __init__(self, expression: Any, arguments: tuple[Any, ...], modules: Any):
        import sympy as sp

        matrix = sp.Matrix(expression)
        self.shape = matrix.shape
        self._functions = tuple(
            sp.lambdify(arguments, value, modules=modules) for value in matrix
        )

    def __call__(
        self,
        state_vector: Any,
        params: dict[str, Any],
        parameter_names: tuple[str, ...],
        xp: Any,
    ) -> Any:
        arguments = [
            state_vector[..., index] for index in range(state_vector.shape[-1])
        ]
        arguments.extend(xp.asarray(params[name]) for name in parameter_names)
        entries = [xp.asarray(function(*arguments)) for function in self._functions]
        batch_shape = tuple(state_vector.shape[:-1])
        if entries:
            batch_shape = np.broadcast_shapes(
                batch_shape, *(tuple(entry.shape) for entry in entries)
            )
        broadcast = [xp.broadcast_to(entry, batch_shape) for entry in entries]
        stacked = xp.stack(broadcast, axis=-1)
        return stacked.reshape(batch_shape + self.shape)


class QPSGenBackedSDEModel(SDEModelPlugin):
    """Model whose numerical equations are compiled from qpsgen output."""

    @classmethod
    def cam_qpsgen_dynamics(cls) -> Any:
        """Return the authoritative qpsgen second-moment dynamics."""
        raise NotImplementedError

    @classmethod
    @cache
    def _qpsgen_expression(cls, name: str) -> Any:
        dynamics = cls.cam_qpsgen_dynamics()
        if name == "jacobian":
            return dynamics.jacobian()
        return getattr(dynamics, name)

    @classmethod
    @cache
    def _qpsgen_parameter_names(cls) -> tuple[str, ...]:
        dynamics = cls.cam_qpsgen_dynamics()
        return tuple(item.symbol.name for item in dynamics.parameter_spec)

    @classmethod
    @cache
    def _compiled_qpsgen_matrix(
        cls, name: str, backend_name: str
    ) -> _CompiledQPSGenMatrix:
        dynamics = cls.cam_qpsgen_dynamics()
        if backend_name == "cupy":
            import cupy as modules
        else:
            modules = "numpy"
        arguments = tuple(dynamics.coordinates) + tuple(
            item.symbol for item in dynamics.parameter_spec
        )
        return _CompiledQPSGenMatrix(cls._qpsgen_expression(name), arguments, modules)

    @staticmethod
    def _backend_name(xp: Any) -> str:
        return "cupy" if xp.__name__.split(".", 1)[0] == "cupy" else "numpy"

    def _evaluate_qpsgen_matrix(
        self, name: str, state_vector: Any, params: dict[str, Any], xp: Any
    ) -> Any:
        compiled = self._compiled_qpsgen_matrix(name, self._backend_name(xp))
        return compiled(state_vector, params, self._qpsgen_parameter_names(), xp)

    def drift(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        del t
        xp = get_xp(y)
        return xp.einsum("...ij,...j->...i", self.drift_matrix(y, 0.0, params), y)

    def drift_matrix(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        del t
        xp = get_xp(y)
        state = xp.einsum("...i,...j->...ij", y, xp.conj(y))
        return -1j * self.cam_hamiltonian(state, params)

    def diffusion(self, y: Any, t: float, params: dict[str, Any]) -> Any:
        del t
        xp = get_xp(y)
        state = xp.einsum("...i,...j->...ij", y, xp.conj(y))
        covariance = self.cam_diffusion(state, params)
        covariance = (covariance + xp.swapaxes(xp.conj(covariance), -1, -2)) / 2.0
        return _positive_semidefinite_factor(covariance, xp)

    def cam_hamiltonian(self, state: Any, params: dict[str, Any]) -> Any:
        xp = get_xp(state)
        state = xp.asarray(state)
        vector = _canonical_hermitian_vector(state, xp)
        value = self._evaluate_qpsgen_matrix("hamiltonian", vector, params, xp)
        return xp.asarray(value, dtype=state.dtype)

    def cam_diffusion(self, state: Any, params: dict[str, Any]) -> Any:
        xp = get_xp(state)
        state = xp.asarray(state)
        vector = _canonical_hermitian_vector(state, xp)
        value = self._evaluate_qpsgen_matrix("diffusion", vector, params, xp)
        return xp.asarray(value, dtype=state.dtype)

    def cam_residual_vector(self, vector: Any, params: dict[str, Any]) -> Any:
        xp = get_xp(vector)
        vector = xp.asarray(vector)
        value = self._evaluate_qpsgen_matrix("rhs", vector, params, xp)
        return xp.asarray(value[..., 0], dtype=vector.dtype)

    def cam_jacobian_vector(self, vector: Any, params: dict[str, Any]) -> Any:
        xp = get_xp(vector)
        vector = xp.asarray(vector)
        value = self._evaluate_qpsgen_matrix("jacobian", vector, params, xp)
        return xp.asarray(value, dtype=vector.dtype)

    def cam_jacobian(self, state: Any, params: dict[str, Any]) -> Any:
        xp = get_xp(state)
        state = xp.asarray(state)
        return self.cam_jacobian_vector(_canonical_hermitian_vector(state, xp), params)

    @classmethod
    @lru_cache(maxsize=1)
    def cam_symbolic_matrices(cls) -> Any:
        from qphase_cam.model import CAMSymbolicSpec

        dynamics = cls.cam_qpsgen_dynamics()
        spec = dynamics.to_model_spec(name=cls.name)
        return CAMSymbolicSpec(
            dynamics.hamiltonian,
            dynamics.diffusion,
            dynamics.covariance,
            tuple(dynamics.coordinates),
            tuple(item.symbol for item in dynamics.parameter_spec),
            version=f"qpsgen:{spec.fingerprint}",
        )
