"""Portability of an SDE snapshot at the checkpoint boundary.

A checkpoint payload crosses processes and machines, so device state has to be
materialized before it is committed. This contract module is the single entry
point of that boundary: :func:`portable_snapshot_payload` copies every backend
array to the host and then validates the whole payload against the core rule
set, so a device handle is either converted or refused, never committed. It
lives in the bottom layer because both halves of the contract use it: a
consumer calls it when it serializes its state
(``analyser/moment_statistics_stream.py:checkpoint``) and the runtime calls it
when it hands a snapshot to a store.

The core store re-validates the payload on its own (``_check_payload`` in
:mod:`qphase.core.checkpoint`); this boundary is the layer that *converts*, core
is the layer that *refuses*. Neither of them guess: an object that is neither a
plain Python value nor a backend array fails with a located error.

Public API
----------
portable_snapshot_payload
    Convert backend arrays to host NumPy and validate the payload.
SnapshotPortabilityError
    A payload value cannot be made portable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from qphase.backend.xputil import convert_to_numpy

__all__ = [
    "SnapshotPortabilityError",
    "portable_snapshot_payload",
]

#: Payload values that are already plain data and stay untouched.
_PLAIN = (type(None), bool, int, float, complex, str, bytes)


class SnapshotPortabilityError(ValueError):
    """A snapshot payload holds a value that cannot cross a process boundary."""


def _is_backend_array(value: Any) -> bool:
    """Whether a value is an array of a backend this layer can materialize."""
    if isinstance(value, np.ndarray):
        return False
    return (
        hasattr(value, "__dlpack__")
        or hasattr(value, "__cuda_array_interface__")
        or (hasattr(value, "detach") and hasattr(value, "cpu"))
    )


def _materialize(value: Any, path: str) -> Any:
    """Recursively copy backend arrays to the host and validate the rest."""
    if isinstance(value, _PLAIN):
        return value
    if isinstance(value, np.generic):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise SnapshotPortabilityError(
                f"snapshot value {path} is an object-dtype array ({value.dtype}); "
                "object arrays are not portable"
            )
        return value
    if _is_backend_array(value):
        return convert_to_numpy(value).copy()
    if isinstance(value, (list, tuple)):
        materialized = [
            _materialize(item, f"{path}[{index}]") for index, item in enumerate(value)
        ]
        return type(value)(materialized) if isinstance(value, tuple) else materialized
    if isinstance(value, Mapping):
        return {key: _materialize(item, f"{path}.{key}") for key, item in value.items()}
    raise SnapshotPortabilityError(
        f"snapshot value {path} of type {type(value).__name__} is not a plain "
        "Python/NumPy value and cannot be made portable"
    )


def portable_snapshot_payload(payload: Any) -> Any:
    """Return a host-only, portable copy of one snapshot payload.

    Device arrays are materialized through :func:`convert_to_numpy`; a value
    that cannot be made portable raises :class:`SnapshotPortabilityError` with
    the path of the offending entry. The result is checked against the core
    rule set as well, so this function never returns something a
    :class:`~qphase.core.checkpoint.CheckpointStore` would refuse.
    """
    portable = _materialize(payload, "$")
    from qphase.core.checkpoint import _check_portable

    _check_portable(portable)
    return portable
