"""Public base classes and registry for model-owned kernels."""

from __future__ import annotations

from abc import ABC
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

__all__ = ["ModelKernelConfig", "ModelKernelPlugin", "ModelKernelRegistry"]


class ModelKernelConfig(BaseModel):
    """Strict base schema for an accelerated model implementation."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


class ModelKernelPlugin(ABC):
    """Base class for kernels specialized by integration scheme and backend."""

    scheme: ClassVar[str]
    backend_name: ClassVar[str]
    operations: ClassVar[frozenset[str]]
    config_schema: ClassVar[type[ModelKernelConfig]] = ModelKernelConfig
    #: Physical addressing the fused chunk entry reads out of its noise input.
    #: ``step_trajectory`` is the historical ``(C, B, Z)`` block; a provider
    #: that declares ``logical_group_block`` reads one contiguous
    #: ``(C, c_g, Z)`` block per logical RNG group instead and accepts the
    #: addressing descriptor the runtime hands it. Providers that declare
    #: nothing keep the historical convention; the runtime never sends a
    #: descriptor they did not ask for.
    chunk_noise_layout: ClassVar[str] = "step_trajectory"
    #: Whether the fused chunk entry applies the ``sqrt(dt)`` scale itself.
    #: It must multiply the raw deviate before the diffusion factor, in the
    #: same order the engine used, so the Wiener increment stays bit-identical.
    chunk_noise_scale: ClassVar[bool] = False

    def __init__(self, config: ModelKernelConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise TypeError("provide either config or keyword parameters, not both")
        source: Any = kwargs if config is None else config.model_dump()
        self.config = self.config_schema.model_validate(source)
        if not self.scheme or not self.backend_name or not self.operations:
            raise TypeError(
                "kernel plugins must declare scheme, backend, and operations"
            )

    def chunk_noise_capability(self) -> tuple[str, bool]:
        """Return the declared ``(layout, applies_scale)`` of this provider."""
        return str(self.chunk_noise_layout), bool(self.chunk_noise_scale)

    def release_device_buffers(self) -> None:
        """Drop device buffers this provider retains between calls.

        A backend kernel may cache output or parameter buffers to avoid
        reallocating them on every call. Such a cache must not outlive the
        tile/batch that filled it: the runtime calls this hook after the batch
        released its consumers, so a cached sample or noise block is never held
        next to the next batch's own allocation. Providers without caches keep
        the no-op default.
        """
        return None


class ModelKernelRegistry:
    """Resolve model-local kernels by scheme, backend, and operation."""

    def __init__(self) -> None:
        self._providers: dict[tuple[str, str], ModelKernelPlugin] = {}

    def register(self, provider: ModelKernelPlugin) -> None:
        if not isinstance(provider, ModelKernelPlugin):
            raise TypeError("model kernels must inherit ModelKernelPlugin")
        key = (provider.scheme.lower(), provider.backend_name.lower())
        if key in self._providers:
            raise ValueError(f"duplicate model kernel provider for {key}")
        self._providers[key] = provider

    def providers(self) -> tuple[ModelKernelPlugin, ...]:
        """Return every registered provider of this model."""
        return tuple(self._providers.values())

    def resolve(self, scheme: str, backend: Any, operation: str) -> Any:
        backend_name = str(backend.backend_name()).lower()
        provider = self._providers.get((scheme.lower(), backend_name))
        if provider is None or operation not in provider.operations:
            raise LookupError(
                f"no model kernel for scheme={scheme!r}, backend={backend_name!r}, "
                f"operation={operation!r}"
            )
        method = getattr(provider, operation, None)
        if not callable(method):
            raise TypeError(
                f"kernel {type(provider).__name__} declares operation "
                f"{operation!r} without implementing it"
            )
        return method

    def supports(self, scheme: str, backend: Any, operation: str) -> bool:
        try:
            self.resolve(scheme, backend, operation)
        except (AttributeError, LookupError, TypeError):
            return False
        return True

    def noise_capability(
        self, scheme: str, backend: Any, operation: str
    ) -> tuple[str, bool]:
        """Return the provider's declared noise convention for one operation.

        An operation no provider implements, or a provider that declares
        nothing, answers the historical convention.
        """
        try:
            provider = self.resolve(scheme, backend, operation)
        except (AttributeError, LookupError, TypeError):
            return "step_trajectory", False
        owner = getattr(provider, "__self__", None)
        query = getattr(owner, "chunk_noise_capability", None)
        if not callable(query):
            return "step_trajectory", False
        layout, applies_scale = query()
        return str(layout), bool(applies_scale)
