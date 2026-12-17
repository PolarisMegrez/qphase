"""qphase: Backend-Neutral RNG Capabilities and State Exchange
---------------------------------------------------------
Defines how a backend reports what it can do about random-number-generator state
and how an exact state snapshot is handed across the checkpoint boundary. The
SDE layer owns *which* stream belongs to which master seed, scan point, logical
group and position inside the group; this module only answers, per backend:

- which algorithm the handles are (``algorithm``),
- whether an arbitrary-time-point state snapshot can be exported and restored
  (``recoverability``),
- the versioned, JSON-serializable state format used when it can,
- and any device restriction of the state (a device RNG state usually belongs
  to the device it was taken from).

Recoverability levels
---------------------
``exact``
    ``export_rng_state`` returns a portable, versioned :class:`RngState` and
    ``restore_rng_state`` resumes the identical stream at the exact position the
    snapshot was taken from — including when the sequence of draw shapes or the
    call order changes after the restore.
``replay_only``
    No arbitrary-time-point state exists. Recovery restarts the stream from a
    previously committed work-unit boundary and replays it; the stream must
    never be silently replaced by a freshly seeded one. ``export_rng_state``
    raises :class:`RngStateUnavailableError`.
``unsupported``
    The backend does not even declare a recovery contract.

A seed, a draw count or a pickled opaque generator object are **not** exact
states: restoring them cannot reproduce the position inside the stream. Only
:class:`RngState` snapshots produced by ``export_rng_state`` of an ``exact``
backend may be checkpointed.

Verified backend facts (2026-12, this workspace)
------------------------------------------------
NumPy (``numpy.random.Generator``, PCG64 by default) exposes its complete
bit-generator state as a plain dictionary (``Generator.bit_generator.state``)
and accepts it back through the same attribute, so NumPy is ``exact``.

CuPy 14.2.0 (``cupy.random.Generator``, cuRAND XORWOW by default) exposes **no**
documented serializable state: ``bit_generator.state`` is a *method* returning an
opaque integer handle, ``cupy.random.RandomState`` has no ``get_state()``, and
pickling a ``Generator`` fails with ``TypeError: cannot pickle '_thread.lock'
object``. Only the private ``_state`` device buffer round-trips, which is an
undocumented 1.3 MiB blob — not a stable, versioned contract. CuPy therefore
reports ``replay_only``; the GPU package stays optional and is never imported by
this module.

Public API
----------
RNG_STATE_FORMAT, RNG_STATE_VERSION
    Versioned envelope of an exported RNG state.
RngRecoverability
    ``exact`` / ``replay_only`` / ``unsupported``.
RngCapabilities
    Backend-neutral capability record of one RNG algorithm.
RngHandleFootprint
    Backend-declared host/device bytes one live generator handle occupies.
RngState
    Portable snapshot of one RNG handle at one exact stream position.
rng_capabilities, rng_handle_footprint, export_rng_state, restore_rng_state,
require_exact_rng_state
    Capability-gated helper functions callers use so a backend that cannot
    export state fails clearly instead of returning ``None``.
encode_state_payload, decode_state_payload
    JSON-safe conversion of a backend state payload (arrays are base64-encoded).
RngStateError, RngStateUnavailableError, RngStateIncompatibleError
    Errors of the state exchange.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from qphase.core.errors import QPhaseError

__all__ = [
    "RNG_STATE_FORMAT",
    "RNG_STATE_VERSION",
    "RngCapabilities",
    "RngHandleFootprint",
    "RngRecoverability",
    "RngState",
    "RngStateError",
    "RngStateIncompatibleError",
    "RngStateUnavailableError",
    "decode_state_payload",
    "encode_state_payload",
    "export_rng_state",
    "require_exact_rng_state",
    "restore_rng_state",
    "rng_capabilities",
    "rng_handle_footprint",
]

#: Envelope identifier of an exported RNG state.
RNG_STATE_FORMAT: str = "qphase.rng_state/1"

#: Envelope version understood by this build.
RNG_STATE_VERSION: int = 1

_SUPPORTED_VERSIONS = frozenset({RNG_STATE_VERSION})


class RngStateError(QPhaseError):
    """Base class of RNG state-exchange failures."""


class RngStateUnavailableError(RngStateError):
    """The backend cannot export (or restore) an exact RNG state."""


class RngStateIncompatibleError(RngStateError):
    """A state snapshot does not match this build, backend, algorithm or device."""


class RngRecoverability(str, Enum):
    """How precisely a backend can resume an interrupted random stream."""

    EXACT = "exact"
    REPLAY_ONLY = "replay_only"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class RngCapabilities:
    """Backend-neutral capability record of one RNG algorithm.

    ``algorithm`` is a stable identifier including the library prefix (e.g.
    ``numpy.pcg64``, ``cupy.xorwow``). ``state_format``/``state_version`` say
    which envelope :meth:`RngState.to_bytes` produces for this backend.
    ``device_bound`` marks a state that is only valid on ``device`` (device
    RNG state cannot be restored on another device or on the host).
    """

    backend: str
    algorithm: str
    recoverability: RngRecoverability
    state_format: str = RNG_STATE_FORMAT
    state_version: int = RNG_STATE_VERSION
    device: str | None = None
    device_bound: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        """Coerce the recoverability level and validate identifiers."""
        if not isinstance(self.recoverability, RngRecoverability):
            object.__setattr__(
                self,
                "recoverability",
                RngRecoverability(str(self.recoverability)),
            )
        if not self.backend:
            raise ValueError("RNG capabilities require a backend name")
        if not self.algorithm:
            raise ValueError("RNG capabilities require an algorithm identifier")

    @property
    def exports_state(self) -> bool:
        """Whether an exact, restorable state snapshot can be exported."""
        return self.recoverability is RngRecoverability.EXACT


@dataclass(frozen=True)
class RngHandleFootprint:
    """Backend-declared memory footprint of one *live* generator handle.

    A generator handle is not a few bytes: a NumPy ``Generator`` carries a
    boxed bit-generator state, and a device generator keeps its whole cuRAND
    state on the device (the XORWOW state buffer is 1.3 MiB on the verified
    CuPy build). A memory plan that bills a fixed constant for every handle
    therefore under-counts a device ensemble by orders of magnitude.

    ``host_bytes``/``device_bytes`` are the backend's own declaration at one
    memory location; ``measured`` marks a declaration the backend measured or
    read from the live handle rather than a rounded-up bound; ``note`` carries
    the provenance of the number. Callers apply their own safety factor on top.
    """

    host_bytes: int = 0
    device_bytes: int = 0
    measured: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        """Reject negative sizes."""
        if self.host_bytes < 0 or self.device_bytes < 0:
            raise ValueError("RNG handle footprint sizes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible footprint metadata."""
        return {
            "host_bytes": self.host_bytes,
            "device_bytes": self.device_bytes,
            "measured": self.measured,
            "note": self.note,
        }


#: Billed for one handle of a backend that declares no footprint at all. It is
#: deliberately larger than every shipped backend's declaration, so an unknown
#: backend is over-billed rather than under-billed.
_UNDECLARED_HANDLE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class RngState:
    """Portable snapshot of one RNG handle at one exact stream position.

    The envelope records its format, version, backend, algorithm and device
    restriction next to a JSON-serializable payload, so a snapshot taken on one
    process can be validated before it is restored somewhere else. Validation
    happens both when the envelope is decoded and when a backend restores it:
    a state of a different format, version, backend, algorithm or device is
    rejected with :class:`RngStateIncompatibleError` instead of silently seeding
    a new stream.
    """

    format: str
    version: int
    backend: str
    algorithm: str
    recoverability: RngRecoverability
    device: str | None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and freeze the envelope."""
        if self.format != RNG_STATE_FORMAT:
            raise RngStateIncompatibleError(
                f"unknown RNG state format {self.format!r}; expected "
                f"{RNG_STATE_FORMAT!r}"
            )
        if self.version not in _SUPPORTED_VERSIONS:
            raise RngStateIncompatibleError(
                f"RNG state version {self.version} is not supported by this build "
                f"(supported: {sorted(_SUPPORTED_VERSIONS)})"
            )
        if not self.backend or not self.algorithm:
            raise RngStateIncompatibleError(
                "RNG state must name its backend and algorithm"
            )
        if not isinstance(self.recoverability, RngRecoverability):
            object.__setattr__(
                self,
                "recoverability",
                RngRecoverability(str(self.recoverability)),
            )
        if not isinstance(self.payload, Mapping):
            raise RngStateIncompatibleError("RNG state payload must be a mapping")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable envelope of this state."""
        return {
            "format": self.format,
            "version": self.version,
            "backend": self.backend,
            "algorithm": self.algorithm,
            "recoverability": self.recoverability.value,
            "device": self.device,
            "payload": _thaw(self.payload),
        }

    def to_bytes(self) -> bytes:
        """Serialize the state into its stable byte envelope."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RngState:
        """Parse and validate a state envelope from its dictionary form."""
        expected = {
            "format",
            "version",
            "backend",
            "algorithm",
            "recoverability",
            "device",
            "payload",
        }
        if not isinstance(payload, Mapping):
            raise RngStateIncompatibleError(
                f"RNG state envelope must be a mapping, got {type(payload).__name__}"
            )
        missing = sorted(expected - set(payload))
        extra = sorted(set(payload) - expected)
        if missing or extra:
            raise RngStateIncompatibleError(
                f"RNG state envelope fields mismatch: missing {missing}, "
                f"unexpected {extra}"
            )
        return cls(
            format=str(payload["format"]),
            version=int(payload["version"]),
            backend=str(payload["backend"]),
            algorithm=str(payload["algorithm"]),
            recoverability=RngRecoverability(str(payload["recoverability"])),
            device=None if payload["device"] is None else str(payload["device"]),
            payload=payload["payload"],
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> RngState:
        """Parse and validate a state envelope from its byte form."""
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RngStateIncompatibleError(
                f"RNG state envelope is not valid UTF-8 JSON: {exc}"
            ) from exc
        return cls.from_dict(payload)


def require_exact_rng_state(backend: Any) -> RngCapabilities:
    """Return the backend's RNG capabilities or raise if state is not exact."""
    capabilities = rng_capabilities(backend)
    if not capabilities.exports_state:
        detail = f" {capabilities.notes}" if capabilities.notes else ""
        raise RngStateUnavailableError(
            f"backend {capabilities.backend!r} ({capabilities.algorithm}) reports "
            f"recoverability {capabilities.recoverability.value!r}: an exact "
            f"arbitrary-time-point RNG state is not available.{detail}",
            code=None,
            hint=(
                "Replay the interrupted work unit from the last committed batch "
                "boundary instead of restoring an exact RNG position, or select a "
                "backend whose RNG state recoverability is 'exact'."
            ),
        )
    return capabilities


def rng_capabilities(backend: Any) -> RngCapabilities:
    """Query the RNG capability record of a backend without raising.

    A backend that does not implement ``rng_capabilities()`` — or inherits the
    protocol stub returning ``None`` — reports ``unsupported``; the query never
    guesses a capability from a method being present.
    """
    name = str(
        getattr(backend, "backend_name", lambda: None)() or type(backend).__name__
    )
    query = getattr(backend, "rng_capabilities", None)
    capabilities = query() if callable(query) else None
    if isinstance(capabilities, RngCapabilities):
        return capabilities
    return RngCapabilities(
        backend=name,
        algorithm="unknown",
        recoverability=RngRecoverability.UNSUPPORTED,
        notes=f"{type(backend).__name__} does not declare an RNG state contract",
    )


def rng_handle_footprint(backend: Any, rng: Any | None = None) -> RngHandleFootprint:
    """Return the memory footprint one live generator handle of a backend uses.

    The backend's own declaration (:meth:`BackendBase.rng_handle_footprint`) is
    authoritative: it knows which generator it creates and where the state
    lives. A backend that declares nothing is billed
    :data:`_UNDECLARED_HANDLE_BYTES` at *both* locations, because nothing says
    where an unknown backend keeps its generator state: over-billing an unknown
    backend is safe, under-billing one is not. ``rng`` is an optional live
    handle a backend may use to refine its declaration.
    """
    query = getattr(backend, "rng_handle_footprint", None)
    footprint = query(rng) if callable(query) else None
    if isinstance(footprint, RngHandleFootprint):
        return footprint
    name = str(
        getattr(backend, "backend_name", lambda: None)() or type(backend).__name__
    )
    return RngHandleFootprint(
        host_bytes=_UNDECLARED_HANDLE_BYTES,
        device_bytes=_UNDECLARED_HANDLE_BYTES,
        measured=False,
        note=(
            f"{name} declares no RNG handle footprint; billed conservatively at "
            "both host and device because the location of its generator state "
            "is unknown"
        ),
    )


def export_rng_state(backend: Any, rng: Any) -> RngState:
    """Export an exact state snapshot of one RNG handle.

    The backend's declared recoverability is checked first, so a backend that
    can only replay fails with :class:`RngStateUnavailableError` instead of
    returning an opaque object or ``None``.
    """
    capabilities = require_exact_rng_state(backend)
    exporter = getattr(backend, "export_rng_state", None)
    if not callable(exporter):
        raise RngStateUnavailableError(
            f"backend {capabilities.backend!r} declares exact RNG state "
            "recoverability but does not implement export_rng_state()"
        )
    state = exporter(rng)
    if not isinstance(state, RngState):
        raise RngStateIncompatibleError(
            f"{type(backend).__name__}.export_rng_state() must return an RngState, "
            f"got {type(state).__name__}"
        )
    return state


def restore_rng_state(backend: Any, rng: Any, state: RngState) -> Any:
    """Restore an exported state onto an RNG handle and return the handle.

    Most backends restore in place and return ``rng``; a backend that must
    rebuild its handle returns the new one. Callers must use the returned
    handle. The state envelope is validated against the backend's declared
    capabilities before the backend is asked to restore it.
    """
    capabilities = require_exact_rng_state(backend)
    if not isinstance(state, RngState):
        raise RngStateIncompatibleError(
            f"restore_rng_state() expects an RngState, got {type(state).__name__}"
        )
    if state.backend != capabilities.backend:
        raise RngStateIncompatibleError(
            f"RNG state was exported by backend {state.backend!r}, not "
            f"{capabilities.backend!r}"
        )
    if capabilities.device_bound and state.device != capabilities.device:
        raise RngStateIncompatibleError(
            f"RNG state belongs to device {state.device!r}, but the backend runs "
            f"on {capabilities.device!r}"
        )
    restorer = getattr(backend, "restore_rng_state", None)
    if not callable(restorer):
        raise RngStateUnavailableError(
            f"backend {capabilities.backend!r} declares exact RNG state "
            "recoverability but does not implement restore_rng_state()"
        )
    return restorer(rng, state)


# -- JSON-safe payload encoding --------------------------------------------------


def encode_state_payload(value: Any) -> Any:
    """Convert a backend state payload into JSON-serializable plain data."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": {
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "data": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode(
                    "ascii"
                ),
            }
        }
    if isinstance(value, Mapping):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise RngStateIncompatibleError(
                    f"RNG state keys must be strings, got {type(key).__name__}"
                )
            encoded[key] = encode_state_payload(item)
        return encoded
    if isinstance(value, (list, tuple)):
        return [encode_state_payload(item) for item in value]
    raise RngStateIncompatibleError(
        f"RNG state payload holds a non-portable value of type {type(value).__name__}"
    )


def decode_state_payload(value: Any) -> Any:
    """Invert :func:`encode_state_payload`."""
    if isinstance(value, Mapping):
        if set(value) == {"__ndarray__"}:
            encoded = value["__ndarray__"]
            try:
                raw = base64.b64decode(encoded["data"].encode("ascii"))
                array = np.frombuffer(raw, dtype=np.dtype(encoded["dtype"]))
                return array.reshape(tuple(encoded["shape"])).copy()
            except (KeyError, TypeError, ValueError) as exc:
                raise RngStateIncompatibleError(
                    f"RNG state payload holds a malformed array record: {exc}"
                ) from exc
        return {str(key): decode_state_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [decode_state_payload(item) for item in value]
    return value


def _thaw(value: Any) -> Any:
    """Recursively copy read-only mappings into plain dictionaries."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value
