"""Execution context and workstation runtime services passed to engines."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import os
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .checkpoint import CheckpointStore
from .errors import ErrorCode, QPhaseRuntimeError
from .progress import ProgressEvent, ProgressReporter
from .scan import ParameterGrid
from .utils import canonical_json

__all__ = [
    "CancellationController",
    "CancellationToken",
    "CheckpointStore",
    "BackendRuntimeSnapshot",
    "ExecutionContext",
    "HardwareSnapshot",
    "ProgressEvent",
    "ProgressReporter",
    "ResourceSnapshot",
    "execution_fingerprint",
    "plugin_fingerprint",
]


class CancellationToken:
    """Thread-safe cooperative cancellation token."""

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._event = threading.Event()
        self._parent = parent

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or (
            self._parent is not None and self._parent.cancelled
        )

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise QPhaseRuntimeError(
                "execution cancelled",
                code=ErrorCode.CANCELLATION,
                hint="The job was cancelled by the user or the scheduler.",
            )


class CancellationController:
    """Own execution- and job-scoped cooperative cancellation tokens."""

    def __init__(self) -> None:
        self.execution = CancellationToken()
        self._jobs: dict[str, CancellationToken] = {}
        self._lock = threading.Lock()

    def token_for(self, job_name: str) -> CancellationToken:
        with self._lock:
            return self._jobs.setdefault(
                job_name, CancellationToken(parent=self.execution)
            )

    def cancel_execution(self) -> None:
        self.execution.cancel()

    def cancel_job(self, job_name: str) -> None:
        self.token_for(job_name).cancel()


@dataclass(frozen=True)
class HardwareSnapshot:
    """Dynamic host facts sampled near the start of a logical job."""

    logical_cpu_count: int | None
    total_memory_mib: int | None
    available_memory_mib: int | None

    @classmethod
    def collect(cls) -> HardwareSnapshot:
        total, available = _host_memory_bytes()
        return cls(
            logical_cpu_count=os.cpu_count(),
            total_memory_mib=_bytes_to_mib(total),
            available_memory_mib=_bytes_to_mib(available),
        )


@dataclass(frozen=True)
class BackendRuntimeSnapshot:
    """Optional device facts supplied by the selected backend instance."""

    name: str
    device: str | None
    total_memory_mib: int | None = None
    available_memory_mib: int | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def collect(cls, backend: Any | None) -> BackendRuntimeSnapshot | None:
        if backend is None:
            return None
        name = _safe_backend_call(backend, "backend_name") or type(backend).__name__
        device = _safe_backend_call(backend, "device")
        payload: dict[str, Any] = {}
        provider = getattr(backend, "runtime_resources", None)
        if callable(provider):
            try:
                payload = dict(provider() or {})
            except Exception:
                payload = {}
        capabilities = _safe_backend_call(backend, "capabilities")
        return cls(
            name=str(name),
            device=None if device is None else str(device),
            total_memory_mib=_memory_value_mib(payload, "total"),
            available_memory_mib=_memory_value_mib(payload, "available"),
            capabilities=(dict(capabilities) if isinstance(capabilities, dict) else {}),
        )


@dataclass(frozen=True)
class ResourceSnapshot:
    """Core-collected workstation hints; engines decide how to use them."""

    cpu_worker_limit: int | None
    memory_limit_mib: int | None
    gpu_device: int | str | None
    gpu_memory_fraction: float | None
    hardware: HardwareSnapshot = field(default_factory=HardwareSnapshot.collect)
    backend: BackendRuntimeSnapshot | None = None

    @classmethod
    def from_system_config(
        cls, config: Any, *, backend: Any | None = None
    ) -> ResourceSnapshot:
        resources = config.scan_runtime.resources
        return cls(
            resources.cpu_worker_limit,
            resources.memory_limit_mib,
            resources.gpu_device,
            resources.gpu_memory_fraction,
            HardwareSnapshot.collect(),
            BackendRuntimeSnapshot.collect(backend),
        )


def _safe_backend_call(backend: Any, name: str) -> Any | None:
    value = getattr(backend, name, None)
    if not callable(value):
        return None
    try:
        return value()
    except Exception:
        return None


def _memory_value_mib(payload: dict[str, Any], prefix: str) -> int | None:
    mib = payload.get(f"{prefix}_memory_mib")
    if mib is not None:
        return int(mib)
    byte_count = payload.get(f"{prefix}_memory_bytes")
    return _bytes_to_mib(byte_count)


def _bytes_to_mib(value: Any | None) -> int | None:
    if value is None:
        return None
    return max(0, int(value) // (1024**2))


def _host_memory_bytes() -> tuple[int | None, int | None]:
    """Collect total and currently available physical memory without psutil."""
    if sys.platform == "win32":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total_physical), int(status.available_physical)
        except Exception:
            return None, None
    if sys.platform.startswith("linux"):
        try:
            values: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                name, raw = line.split(":", 1)
                values[name] = int(raw.strip().split()[0]) * 1024
            return values.get("MemTotal"), values.get("MemAvailable")
        except Exception:
            pass
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None, None
    try:
        page_size = int(sysconf("SC_PAGE_SIZE"))
        total = page_size * int(sysconf("SC_PHYS_PAGES"))
        available = page_size * int(sysconf("SC_AVPHYS_PAGES"))
        return total, available
    except (AttributeError, OSError, ValueError):
        return None, None


@dataclass
class ExecutionContext:
    """Runtime services supplied by the scheduler to one logical engine job."""

    parameter_grid: ParameterGrid | None
    resources: ResourceSnapshot
    progress: ProgressReporter
    cancellation: CancellationToken
    artifacts: Any
    checkpoints: CheckpointStore
    job_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_resolver: Any | None = None
    product_graph: Any | None = None


def execution_fingerprint(
    job_config: dict[str, Any],
    *,
    plugins: dict[str, Any],
    backend: str | None,
    dtype: str | None,
) -> dict[str, Any]:
    """Build the compatibility fingerprint stored beside checkpoints."""
    encoded = canonical_json(job_config).encode("utf-8")
    return {
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "plugins": plugins,
        "backend": backend,
        "dtype": dtype,
    }


@functools.lru_cache(maxsize=1)
def _packages_distributions() -> Mapping[str, list[str]]:
    """Return the installed top-level-module → distributions map, once.

    ``importlib.metadata.packages_distributions()`` walks the file list of
    every installed distribution, which costs seconds on some platforms and
    was paid once per plugin fingerprint.  The installed package set is taken
    as constant for the lifetime of the process; call ``cache_clear()`` to
    force a rescan (tests do this around monkeypatched metadata).
    """
    return importlib.metadata.packages_distributions()


def plugin_fingerprint(instance: Any) -> dict[str, str | None]:
    """Describe an installed or workspace plugin for checkpoint validation.

    The distribution scan behind :func:`_packages_distributions` is cached for
    the lifetime of the process (the installed package set is treated as
    constant while the process runs); the fingerprint itself is rebuilt on
    every call so callers never share a mutable dict.
    """
    plugin_type = type(instance)
    module_name = plugin_type.__module__
    distribution_version = None
    top_level = module_name.partition(".")[0]
    for distribution in _packages_distributions().get(top_level, []):
        try:
            distribution_version = importlib.metadata.version(distribution)
            break
        except importlib.metadata.PackageNotFoundError:
            continue

    return {
        "class": f"{module_name}:{plugin_type.__qualname__}",
        "distribution_version": distribution_version,
    }
