"""qphase: Consistent Checkpoint Commit
---------------------------------------------------------
One job's checkpoint store. Multiple pieces of state — an engine cursor, array
state, reducer state, observer state, RNG state, an optional writer position —
are committed together through a :class:`CheckpointTransaction`; the component
that owns a piece of state decides which keys to publish, core never fixes a
domain-specific key set.

Commit protocol (write data, verify, then atomically switch the manifest)
-------------------------------------------------------------------------
``.checkpoints/`` holds exactly one atomic commit manifest
(``checkpoint_manifest.json``) and a content-addressed blob directory
(``blobs/<sha256[:2]>/<sha256>``):

1. ``tx.put(key, payload)`` serializes the payload immediately into an
   independent byte snapshot. The caller may keep mutating its accumulator: the
   transaction never holds a live reference, so an uncommitted value cannot
   change behind its back (immutable snapshot / copy-on-write).
2. ``tx.commit()`` writes every new payload to its blob file (name = SHA-256 of
   the bytes, written through a temporary file and an atomic rename, so an
   existing blob is never overwritten), then builds the next generation record.
3. The manifest — which names every retained generation and its complete entry
   list — is written to a temporary file, flushed, and swapped in with one
   ``os.replace``. That swap is the only publication point: a crash before it
   leaves the previous generation fully restorable, a crash after it leaves the
   new generation fully restorable.
4. Generations older than ``retain_generations`` and blobs no retained
   generation references are reclaimed *after* the swap. Reclamation is bounded
   and never deletes the latest generation; a long job therefore commits per
   work unit and reclaims intermediate generations instead of appending a full
   snapshot forever.

Generation numbers and the recovery base
----------------------------------------
A generation that is retained is not necessarily every generation that is
restorable, and a commit must never inherit its entry set from a damaged
record. The two are therefore kept apart:

* the **generation number** continues the manifest's numbering
  (``latest_generation + 1``), so numbers stay monotonic even when the newest
  record is damaged;
* the **recovery base** is the newest retained generation that verifies
  completely (every blob present with its recorded byte size and SHA-256, known
  codec, decodable payload, recorded array shapes and dtypes equal). Only that
  generation's entries are carried forward into the new one; generations newer
  than the base are damaged by definition and are dropped from the retained set
  during the commit that replaces them, so a damaged record can never consume
  the retention slot of the last valid one;
* a blob file that already exists under the content address is reused only
  after its bytes were checked against the payload being committed. A mismatch
  means the file was damaged, and the commit repairs it atomically (write to a
  temporary file, then ``os.replace``) instead of publishing a generation that
  references the damaged content.

Nothing of this depends on in-process state: the base and the blob contents are
re-derived from the directory on every commit, so a rollback followed by a
restart in a fresh process is exactly as safe as one in the same process. An
interrupted repair (or any failure before the manifest swap) leaves the manifest
untouched, and the last verified generation stays restorable.

Restore semantics
-----------------
``load_latest()`` restores only complete commits. The newest generation is
validated entry by entry — blob present, byte size and SHA-256 equal, codec
known, pickle decodable, recorded array shapes and dtypes equal — and, if it is
damaged, the store either falls back to the previous retained generation
(``fallback=True``) or raises :class:`CheckpointCorruptError`
(``fallback=False``). A truncated file, a missing blob, a wrong shape or a
tampered byte pattern is therefore reported or rolled back, never silently
accepted. A fingerprint mismatch or an unsupported manifest schema raises
:class:`CheckpointIncompatibleError` and no generation is restored. Old
generations stay restorable through ``load_generation(n)`` while retained, and
nothing is deleted because of a failed commit, an abort or a mismatch.

Byte budget and reference lifetime
----------------------------------
``tx.nbytes`` is the serialized size a transaction holds in host memory while it
is open. After a commit the same payload bytes live as new blobs on disk; blobs
shared with earlier generations are reused by content address, so a commit adds
at most ``tx.nbytes`` of new disk data. Retained generations share blobs, so the
store holds at most the union of their payloads; ``retained_bytes`` reports it.
Decoded payloads returned by ``load_latest``/``load_generation`` are fresh
objects (an independent unpickle), while ``load_chunk`` returns a fresh decode of
a per-store cached validated blob.

Keeping the existing per-key chunk cache
----------------------------------------
``save_chunk``/``load_chunk``/``flush`` remain the scan-chunk cache used by
:func:`qphase.core.scan.execute_pointwise`: each chunk is an independent key,
buffered until ``interval_chunks`` writes and flushed as one generation. They
share the same manifest and blobs, so a chunk flush is atomic too and a job may
mix both interfaces without losing state.

What is *not* automatic
-----------------------
Nothing is deleted when a job cancels or fails: the scheduler only calls
:meth:`CheckpointStore.complete` after the job's outputs were handled
successfully, and with ``keep_on_success=False`` that removes the whole
``.checkpoints`` tree. The store is a trusted local job directory (payloads are
pickled); it is not a security boundary.

Portability of a payload
------------------------
A checkpoint is a durable artifact, so a payload must consist of plain Python
and NumPy values. Being picklable is **not** enough: an accelerator array
pickles successfully and still carries a device handle that means nothing in
another process, and a backend generator pickles into a lock or a private
buffer. :func:`_check_portable` therefore rejects, with the path of the offending
value:

* device buffers — anything exposing ``__cuda_array_interface__`` or ``__dlpack__``
  and any object of an accelerator namespace (cupy, torch, jax, ...);
* object-dtype NumPy arrays, which would smuggle arbitrary objects past the
  check;
* modules, classes, functions and other callables, file objects, generators and
  iterators, locks and threads.

Converting device state to a portable form is the job of the layer that owns it:
the SDE snapshot boundary materializes its accumulators on the host
(``qphase_sde.contracts.snapshot.portable_snapshot_payload``) and validates them
before they ever reach a transaction. Core then re-validates, so a payload that
skipped the conversion is refused rather than quietly committed.

Public API
----------
CheckpointManifest, CheckpointGeneration, CheckpointEntry, CheckpointArrayShape
    Validated, JSON-serializable commit record.
CheckpointCommit
    Result of one commit: new generation, entries, reclaimed generations.
CheckpointSnapshot
    A restored complete commit (values plus the manifest it came from).
CheckpointTransaction
    ``put``/``commit``/``abort`` for one consistent snapshot.
CheckpointStore
    Job-scoped checkpoint storage with the consistent commit protocol.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import shutil
import types
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .errors import ErrorCode, QPhaseConfigError, QPhaseError

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointArrayShape",
    "CheckpointCommit",
    "CheckpointCorruptError",
    "CheckpointEntry",
    "CheckpointError",
    "CheckpointGeneration",
    "CheckpointIncompatibleError",
    "CheckpointManifest",
    "CheckpointSnapshot",
    "CheckpointStore",
    "CheckpointTransaction",
]

#: Schema id of the commit manifest written by this build.
CHECKPOINT_SCHEMA_VERSION: str = "qphase.checkpoint/2"

_MANIFEST_FILE = "checkpoint_manifest.json"
_BLOB_DIRECTORY = "blobs"
_PICKLE_CODEC = "pickle"
_MAX_SHAPE_ENTRIES = 64
_MAX_SHAPE_DEPTH = 4
_MAX_SEQUENCE_ITEMS = 8


class CheckpointError(QPhaseError):
    """Base class of checkpoint storage failures."""


class CheckpointIncompatibleError(CheckpointError, QPhaseConfigError):
    """The stored checkpoint belongs to another config, plugin set or schema."""


class CheckpointCorruptError(CheckpointError):
    """A checkpoint generation is incomplete, truncated, tampered or unreadable."""


@dataclass(frozen=True)
class CheckpointArrayShape:
    """Recorded shape and dtype of one NumPy array inside a payload."""

    path: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable form of this record."""
        return {"path": self.path, "shape": list(self.shape), "dtype": self.dtype}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CheckpointArrayShape:
        """Parse one record from its JSON form."""
        try:
            return cls(
                path=str(payload["path"]),
                shape=tuple(int(size) for size in payload["shape"]),
                dtype=str(payload["dtype"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptError(
                f"malformed checkpoint array record: {exc}"
            ) from exc


@dataclass(frozen=True)
class CheckpointEntry:
    """One committed state slot: a content-addressed blob plus its identity."""

    key: str
    sha256: str
    nbytes: int
    codec: str = _PICKLE_CODEC
    arrays: tuple[CheckpointArrayShape, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable form of this entry."""
        return {
            "key": self.key,
            "sha256": self.sha256,
            "nbytes": self.nbytes,
            "codec": self.codec,
            "arrays": [record.to_dict() for record in self.arrays],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CheckpointEntry:
        """Parse one entry, rejecting malformed or unsafe structure."""
        if not isinstance(payload, Mapping):
            raise CheckpointCorruptError("checkpoint entry must be a mapping")
        try:
            key = str(payload["key"])
            sha256 = str(payload["sha256"])
            nbytes = int(payload["nbytes"])
            codec = str(payload.get("codec", _PICKLE_CODEC))
            arrays = tuple(
                CheckpointArrayShape.from_dict(record)
                for record in payload.get("arrays", ())
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptError(f"malformed checkpoint entry: {exc}") from exc
        if not key:
            raise CheckpointCorruptError("checkpoint entry key must not be empty")
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise CheckpointCorruptError(
                f"checkpoint entry {key!r} has a malformed blob digest {sha256!r}"
            )
        if nbytes < 0:
            raise CheckpointCorruptError(
                f"checkpoint entry {key!r} has a negative byte size {nbytes}"
            )
        return cls(key=key, sha256=sha256, nbytes=nbytes, codec=codec, arrays=arrays)


@dataclass(frozen=True)
class CheckpointGeneration:
    """One complete commit: the full set of keys and their blob entries."""

    generation: int
    created_at: str | None
    entries: tuple[CheckpointEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable form of this generation record."""
        return {
            "generation": self.generation,
            "created_at": self.created_at,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CheckpointGeneration:
        """Parse one generation record."""
        if not isinstance(payload, Mapping):
            raise CheckpointCorruptError("checkpoint generation must be a mapping")
        try:
            generation = int(payload["generation"])
            created_at = payload.get("created_at")
            entries = tuple(
                CheckpointEntry.from_dict(entry) for entry in payload["entries"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointCorruptError(
                f"malformed checkpoint generation: {exc}"
            ) from exc
        if generation < 1:
            raise CheckpointCorruptError(
                f"checkpoint generation {generation} is not a positive number"
            )
        keys = [entry.key for entry in entries]
        if len(set(keys)) != len(keys):
            raise CheckpointCorruptError(
                f"generation {generation} repeats keys: {sorted(keys)}"
            )
        return cls(
            generation=generation,
            created_at=None if created_at is None else str(created_at),
            entries=entries,
        )

    def keys(self) -> tuple[str, ...]:
        """Return the committed keys of this generation, sorted."""
        return tuple(entry.key for entry in self.entries)

    def entry(self, key: str) -> CheckpointEntry | None:
        """Return the entry of one key, or ``None`` when it is not committed."""
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None


@dataclass(frozen=True)
class CheckpointManifest:
    """The single atomic commit record of one checkpoint store.

    It names the retained generations (oldest first) and the newest one. Every
    generation record lists its complete entry set, so restoring a generation
    needs nothing but this file and the blobs it references.
    """

    schema_version: str
    fingerprint: Mapping[str, Any]
    latest_generation: int | None
    generations: tuple[CheckpointGeneration, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable form of the manifest."""
        return {
            "schema_version": self.schema_version,
            "fingerprint": dict(self.fingerprint),
            "latest_generation": self.latest_generation,
            "generations": [generation.to_dict() for generation in self.generations],
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        expected_fingerprint: Mapping[str, Any] | None = None,
    ) -> CheckpointManifest:
        """Parse a manifest and reject an unsupported schema or foreign fingerprint."""
        if not isinstance(payload, Mapping):
            raise CheckpointCorruptError("checkpoint manifest must be a mapping")
        schema_version = payload.get("schema_version")
        if schema_version != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointIncompatibleError(
                f"checkpoint manifest schema {schema_version!r} is not supported; "
                f"this build writes {CHECKPOINT_SCHEMA_VERSION!r}",
                code=ErrorCode.CHECKPOINT,
                hint="Delete the .checkpoints directory to start fresh.",
            )
        fingerprint = payload.get("fingerprint")
        if not isinstance(fingerprint, Mapping):
            raise CheckpointCorruptError("checkpoint manifest has no fingerprint")
        if expected_fingerprint is not None and dict(fingerprint) != dict(
            expected_fingerprint
        ):
            raise CheckpointIncompatibleError(
                "checkpoint is incompatible with the current config, plugins, "
                "backend, or dtype",
                code=ErrorCode.CHECKPOINT,
                hint="Delete the .checkpoints directory or restore the "
                "matching configuration before resuming.",
            )
        raw_generations = payload.get("generations", ())
        if not isinstance(raw_generations, (list, tuple)):
            raise CheckpointCorruptError(
                "checkpoint manifest generations must be a list"
            )
        generations = tuple(
            CheckpointGeneration.from_dict(entry) for entry in raw_generations
        )
        numbers = [generation.generation for generation in generations]
        if len(set(numbers)) != len(numbers):
            raise CheckpointCorruptError(
                f"checkpoint manifest repeats generations: {sorted(numbers)}"
            )
        if numbers != sorted(numbers):
            raise CheckpointCorruptError(
                f"checkpoint manifest generations are out of order: {numbers}"
            )
        latest = payload.get("latest_generation")
        if latest is not None:
            latest = int(latest)
            if not generations or latest != generations[-1].generation:
                raise CheckpointCorruptError(
                    f"checkpoint manifest names latest generation {latest} which "
                    f"is not the newest retained generation {numbers[-1:]}"
                )
        return cls(
            schema_version=str(schema_version),
            fingerprint=dict(fingerprint),
            latest_generation=latest,
            generations=generations,
        )

    def latest(self) -> CheckpointGeneration | None:
        """Return the newest retained generation, if any."""
        if self.latest_generation is None or not self.generations:
            return None
        return self.generations[-1]

    def generation(self, number: int) -> CheckpointGeneration:
        """Return one retained generation by number."""
        for generation in self.generations:
            if generation.generation == number:
                return generation
        raise CheckpointError(
            f"checkpoint generation {number} is not retained; retained: "
            f"{[g.generation for g in self.generations]}",
            code=ErrorCode.CHECKPOINT,
        )


@dataclass(frozen=True)
class CheckpointCommit:
    """Result of one consistent commit.

    ``reclaimed_generations`` are the generations dropped for age and
    ``discarded_generations`` the damaged ones dropped so that they can no
    longer occupy a retention slot; ``reclaimed_blobs`` names the blob files
    removed after the publication. ``repaired_blobs`` names content-addressed
    files whose bytes were damaged and were rewritten during this commit, and
    ``base_generation`` is the verified complete generation this commit carried
    its unchanged keys over from.
    """

    generation: int
    entries: tuple[CheckpointEntry, ...]
    reclaimed_generations: tuple[int, ...] = ()
    reclaimed_blobs: tuple[str, ...] = ()
    discarded_generations: tuple[int, ...] = ()
    repaired_blobs: tuple[str, ...] = ()
    base_generation: int | None = None

    def keys(self) -> tuple[str, ...]:
        """Keys in the committed manifest after this commit, sorted."""
        return tuple(entry.key for entry in self.entries)

    @property
    def nbytes(self) -> int:
        """Total bytes of the committed state (all keys, not only new ones)."""
        return sum(entry.nbytes for entry in self.entries)


@dataclass(frozen=True)
class CheckpointSnapshot:
    """A restored complete commit: payloads plus the manifest they came from."""

    generation: int
    manifest: CheckpointManifest
    values: Mapping[str, Any]
    fallback_from: int | None = None

    def keys(self) -> tuple[str, ...]:
        """Keys present in this snapshot, sorted."""
        return tuple(sorted(self.values))

    def __contains__(self, key: object) -> bool:
        """Whether the snapshot holds one key."""
        return key in self.values

    def __getitem__(self, key: str) -> Any:
        """Return the payload of one key."""
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Return the payload of one key or ``default``."""
        return self.values.get(key, default)

    def require(self, key: str) -> Any:
        """Return the payload of one key, raising when it is missing."""
        if key not in self.values:
            raise CheckpointError(
                f"checkpoint generation {self.generation} does not hold key {key!r}; "
                f"committed keys: {sorted(self.values)}",
                code=ErrorCode.CHECKPOINT,
            )
        return self.values[key]


@dataclass(frozen=True)
class _SerializedPayload:
    """Immutable byte snapshot of one payload, taken when it was put."""

    data: bytes
    arrays: tuple[CheckpointArrayShape, ...] = field(default_factory=tuple)

    @property
    def nbytes(self) -> int:
        """Size of the serialized payload."""
        return len(self.data)


def _describe_arrays(value: Any) -> tuple[CheckpointArrayShape, ...]:
    """Record the shapes and dtypes of the NumPy arrays inside one payload.

    The traversal is deterministic and bounded (mapping keys sorted, at most
    ``_MAX_SHAPE_ENTRIES`` records, ``_MAX_SHAPE_DEPTH`` levels and
    ``_MAX_SEQUENCE_ITEMS`` items per sequence), so restoring a payload and
    re-recording it must produce exactly the same records; any difference is a
    payload whose arrays no longer have the committed shapes.
    """
    records: dict[str, CheckpointArrayShape] = {}

    def visit(item: Any, path: str, depth: int) -> None:
        if len(records) >= _MAX_SHAPE_ENTRIES:
            return
        if isinstance(item, np.ndarray):
            records[path or "$"] = CheckpointArrayShape(
                path=path or "$",
                shape=tuple(int(size) for size in item.shape),
                dtype=np.dtype(item.dtype).str,
            )
            return
        if depth >= _MAX_SHAPE_DEPTH:
            return
        if isinstance(item, Mapping):
            for key in sorted(item, key=str)[:_MAX_SHAPE_ENTRIES]:
                visit(item[key], f"{path}.{key}" if path else str(key), depth + 1)
            return
        if isinstance(item, (list, tuple)):
            for index, element in enumerate(item[:_MAX_SEQUENCE_ITEMS]):
                visit(element, f"{path}[{index}]", depth + 1)

    visit(value, "", 0)
    return tuple(records[path] for path in sorted(records))


#: Modules whose objects own accelerator memory or a private device handle.
#: Their instances are never portable, however well they pickle.
_ACCELERATOR_MODULES: tuple[str, ...] = (
    "cupy",
    "torch",
    "jax",
    "tensorflow",
    "numba.cuda",
    "cuda",
    "pycuda",
)

#: Plain Python values a checkpoint may hold at any depth.
_PLAIN_SCALARS = (type(None), bool, int, float, complex, str, bytes, bytearray)


def _check_portable(value: Any, path: str = "$", depth: int = 0) -> None:
    """Reject a payload value that cannot be restored somewhere else.

    The walk is bounded (``_MAX_SHAPE_DEPTH`` levels, ``_MAX_SHAPE_ENTRIES``
    records per level) and reports the path of the offending value, so the
    message says which key, list item or mapping entry is not portable.
    """
    if isinstance(value, _PLAIN_SCALARS):
        return
    if isinstance(value, np.generic):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise CheckpointError(
                f"checkpoint payload value {path} is an object-dtype array "
                f"({value.dtype}); object arrays hide arbitrary Python objects "
                "and are not portable",
                code=ErrorCode.CHECKPOINT,
                hint="Store a numeric array, or serialize the objects yourself.",
            )
        return
    if hasattr(value, "__cuda_array_interface__") or hasattr(value, "__dlpack__"):
        raise CheckpointError(
            f"checkpoint payload value {path} of type {type(value).__name__} is a "
            "device buffer: it carries a device handle and cannot be restored in "
            "another process",
            code=ErrorCode.CHECKPOINT,
            hint="Copy the value to a host numpy array before committing it; the "
            "SDE snapshot boundary does this in "
            "qphase_sde.contracts.snapshot.portable_snapshot_payload.",
        )
    module = type(value).__module__ or ""
    if any(
        module == name or module.startswith(name + ".") for name in _ACCELERATOR_MODULES
    ):
        raise CheckpointError(
            f"checkpoint payload value {path} is a {module}.{type(value).__name__} "
            "of an accelerator backend; such objects hold device memory or a "
            "private device handle and are not portable",
            code=ErrorCode.CHECKPOINT,
            hint="Materialize backend state to host numpy values before committing it.",
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(list(value)[:_MAX_SHAPE_ENTRIES]):
            _check_portable(item, f"{path}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key in list(value)[:_MAX_SHAPE_ENTRIES]:
            _check_portable(value[key], f"{path}.{key}", depth + 1)
        return
    if isinstance(
        value,
        (
            type,
            types.ModuleType,
            types.FunctionType,
            types.BuiltinFunctionType,
            types.MethodType,
        ),
    ):
        raise CheckpointError(
            f"checkpoint payload value {path} is a {type(value).__name__}, which "
            "names code rather than data and is not portable",
            code=ErrorCode.CHECKPOINT,
        )
    if callable(value) and not hasattr(value, "__dict__"):
        raise CheckpointError(
            f"checkpoint payload value {path} of type {type(value).__name__} is a "
            "callable that cannot be serialized as data",
            code=ErrorCode.CHECKPOINT,
        )
    if isinstance(value, (io.IOBase, types.GeneratorType)) or hasattr(
        value, "__next__"
    ):
        raise CheckpointError(
            f"checkpoint payload value {path} of type {type(value).__name__} is a "
            "stream or iterator: it holds an open handle and is not portable",
            code=ErrorCode.CHECKPOINT,
        )


def _serialize_payload(payload: Any) -> _SerializedPayload:
    """Serialize one payload into an immutable snapshot, or reject it."""
    _check_portable(payload)
    try:
        data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise CheckpointError(
            f"checkpoint payload is not portable (pickling failed: {exc})",
            code=ErrorCode.CHECKPOINT,
            hint="Checkpoint payloads must be plain Python/NumPy values, never "
            "opaque backend objects.",
        ) from exc
    return _SerializedPayload(data=data, arrays=_describe_arrays(payload))


def _blob_holds(path: Path, data: bytes, digest: str) -> bool:
    """Whether a content-addressed blob file holds exactly ``data``.

    Checked by byte length and by SHA-256 of the bytes read back, so a
    truncated file, a same-length tampered file and an unexpected file under the
    address are all recognised instead of being reused.
    """
    try:
        if path.stat().st_size != len(data):
            return False
        existing = path.read_bytes()
    except OSError:
        return False
    return len(existing) == len(data) and hashlib.sha256(existing).hexdigest() == digest


class CheckpointTransaction:
    """One consistent snapshot in progress: ``put``, then ``commit`` or ``abort``.

    A transaction may be used as a context manager: it commits when the block
    finishes normally and aborts when it raises. ``put`` serializes immediately,
    so later in-place mutation of the caller's objects cannot change what is
    about to be committed.
    """

    def __init__(self, store: CheckpointStore) -> None:
        self._store = store
        self._pending: dict[str, _SerializedPayload] = {}
        self._state = "open"

    # -- state ---------------------------------------------------------------

    @property
    def state(self) -> str:
        """Transaction state: ``open``, ``committed`` or ``aborted``."""
        return self._state

    @property
    def keys(self) -> tuple[str, ...]:
        """Keys staged in this transaction so far, sorted."""
        return tuple(sorted(self._pending))

    @property
    def nbytes(self) -> int:
        """Serialized bytes this transaction holds in host memory."""
        return sum(snapshot.nbytes for snapshot in self._pending.values())

    # -- staging -------------------------------------------------------------

    def put(self, key: str, payload: Any) -> None:
        """Stage one state slot as an immutable snapshot.

        ``key`` must be a non-empty label unique inside this transaction.
        """
        self._require_open("put")
        if not isinstance(key, str) or not key:
            raise CheckpointError(
                f"checkpoint keys must be non-empty strings, got {key!r}",
                code=ErrorCode.CHECKPOINT,
            )
        if key in self._pending:
            raise CheckpointError(
                f"key {key!r} was already staged in this transaction",
                code=ErrorCode.CHECKPOINT,
            )
        self._put_serialized(key, _serialize_payload(payload))

    def _put_serialized(self, key: str, snapshot: _SerializedPayload) -> None:
        self._pending[key] = snapshot

    def commit(self) -> CheckpointCommit | None:
        """Publish all staged keys as one generation; returns ``None`` when disabled."""
        self._require_open("commit")
        if not self._store.enabled:
            self._pending.clear()
            self._state = "committed"
            return None
        commit = self._store._commit_snapshots(self._pending)
        self._pending.clear()
        self._state = "committed"
        return commit

    def abort(self) -> None:
        """Drop the staged snapshots without publishing anything; idempotent."""
        self._pending.clear()
        if self._state == "open":
            self._state = "aborted"

    def __enter__(self) -> CheckpointTransaction:
        """Return this transaction on context entry."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """Commit on a clean exit, abort when the block raised."""
        if exc_type is None and self._state == "open":
            self.commit()
        else:
            self.abort()

    def _require_open(self, action: str) -> None:
        if self._state != "open":
            raise CheckpointError(
                f"cannot {action} a checkpoint transaction that is {self._state}",
                code=ErrorCode.CHECKPOINT,
            )


class CheckpointStore:
    """Consistent checkpoint storage scoped to one logical job.

    See the module docstring for the commit protocol, restore semantics and byte
    budget. ``retain_generations`` bounds how many generations stay restorable
    (default 2: the newest complete commit plus the previous one it can fall
    back to).
    """

    def __init__(self, root: Path, config: Any, fingerprint: dict[str, Any]) -> None:
        self.root = Path(root) / ".checkpoints"
        self.manifest_path = self.root / _MANIFEST_FILE
        self.enabled = bool(config.enabled)
        self.interval_chunks = int(config.interval_chunks)
        self.keep_on_success = bool(config.keep_on_success)
        self.retain_generations = max(1, int(getattr(config, "retain_generations", 2)))
        self.fingerprint = dict(fingerprint)
        self._pending_chunks: dict[str, _SerializedPayload] = {}
        self._chunk_cache: tuple[int, dict[str, bytes]] | None = None
        if self.enabled:
            self._prepare()

    # -- store manifest ------------------------------------------------------

    def _prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            self._read_manifest()
            return
        initial = CheckpointManifest(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            fingerprint=dict(self.fingerprint),
            latest_generation=None,
            generations=(),
        )
        self._publish_manifest(initial)

    def _read_manifest(self) -> CheckpointManifest | None:
        if not self.manifest_path.exists():
            return None
        try:
            raw = self.manifest_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointCorruptError(
                f"checkpoint manifest {self.manifest_path} is unreadable: {exc}",
                code=ErrorCode.CHECKPOINT,
            ) from exc
        return CheckpointManifest.from_dict(
            payload, expected_fingerprint=self.fingerprint
        )

    def _publish_manifest(self, manifest: CheckpointManifest) -> None:
        """Atomically replace the commit manifest (the single publication point)."""
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / f"{_MANIFEST_FILE}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True)
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.manifest_path)

    def manifest(self) -> CheckpointManifest | None:
        """Return the current commit manifest (``None`` before any commit)."""
        return self._read_manifest()

    @property
    def latest_generation(self) -> int | None:
        """Number of the newest committed generation, or ``None``."""
        if not self.enabled:
            return None
        manifest = self._read_manifest()
        return None if manifest is None else manifest.latest_generation

    def retained_bytes(self) -> int:
        """Bytes referenced by the retained generations (the on-disk budget)."""
        manifest = self._read_manifest()
        if manifest is None:
            return 0
        sizes: dict[str, int] = {}
        for generation in manifest.generations:
            for entry in generation.entries:
                sizes[entry.sha256] = entry.nbytes
        return sum(sizes.values())

    # -- transactions --------------------------------------------------------

    def transaction(self) -> CheckpointTransaction:
        """Open a transaction for one consistent multi-key snapshot."""
        return CheckpointTransaction(self)

    def reinitialize(self, snapshots: Mapping[str, Any]) -> CheckpointCommit | None:
        """Start a new generation chain from a complete explicit snapshot.

        This is the separate recovery operation for a store whose retained
        generations are all damaged: a normal incremental commit refuses to
        publish a partial state instead of silently dropping earlier keys.
        ``reinitialize`` writes every supplied key as the whole state of one
        fresh generation, archives the previous manifest next to it and leaves
        the previous blobs on disk, so the old data is neither deleted silently
        nor mistaken for part of the new chain. It returns ``None`` when the
        store is disabled.
        """
        if not self.enabled:
            return None
        serialized = {
            str(key): _serialize_payload(payload)
            for key, payload in sorted(snapshots.items(), key=lambda item: str(item[0]))
        }
        if not serialized:
            raise CheckpointError(
                "reinitialize needs the complete state: no key was supplied",
                code=ErrorCode.CHECKPOINT,
            )
        previous = self._read_manifest()
        latest_generation = 0 if previous is None else (previous.latest_generation or 0)
        number = latest_generation + 1
        repaired: list[str] = []
        entries: dict[str, CheckpointEntry] = {}
        for key in sorted(serialized):
            snapshot = serialized[key]
            digest = self._write_blob(snapshot, repaired=repaired)
            entries[key] = CheckpointEntry(
                key=key,
                sha256=digest,
                nbytes=snapshot.nbytes,
                codec=_PICKLE_CODEC,
                arrays=snapshot.arrays,
            )
        generation = CheckpointGeneration(
            generation=number,
            created_at=datetime.now(UTC).isoformat(),
            entries=tuple(entries[key] for key in sorted(entries)),
        )
        if previous is not None and self.manifest_path.exists():
            archived = self.root / f"{_MANIFEST_FILE}.{latest_generation}.archive"
            try:
                archived.write_bytes(self.manifest_path.read_bytes())
            except OSError as exc:
                raise CheckpointError(
                    f"cannot archive the previous checkpoint manifest {archived}: "
                    f"{exc}",
                    code=ErrorCode.CHECKPOINT,
                ) from exc
        manifest = CheckpointManifest(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            fingerprint=dict(self.fingerprint),
            latest_generation=number,
            generations=(generation,),
        )
        self._publish_manifest(manifest)
        self._chunk_cache = None
        dropped = (
            ()
            if previous is None
            else tuple(g.generation for g in previous.generations)
        )
        return CheckpointCommit(
            generation=number,
            entries=generation.entries,
            reclaimed_generations=dropped,
            reclaimed_blobs=(),
            discarded_generations=(),
            repaired_blobs=tuple(sorted(repaired)),
            base_generation=None,
        )

    def _commit_snapshots(
        self, snapshots: Mapping[str, _SerializedPayload]
    ) -> CheckpointCommit:
        previous = self._read_manifest()
        latest_generation = 0 if previous is None else (previous.latest_generation or 0)
        number = latest_generation + 1
        # The number continues the manifest; the *content* is carried over from
        # the newest generation that verifies completely, never from a damaged
        # record that merely happens to be the newest one.
        base, damaged = self._recovery_base(previous)
        if previous is not None and previous.generations and base is None:
            # Every retained generation is damaged. Carrying over nothing would
            # publish a generation holding only the keys of this transaction -
            # a checkpoint that verifies but silently lost the rest of the run
            # state (rng, reducer, ...). Refuse; recovering from this state is
            # an explicit decision, never a side effect of an ordinary commit.
            raise CheckpointCorruptError(
                "no retained checkpoint generation verifies completely "
                f"(damaged: {list(damaged)}); an incremental commit would "
                "publish a generation missing the state of every earlier one. "
                "Nothing was changed. Recover the blobs, or call "
                "CheckpointStore.reinitialize(snapshots) to start a new "
                "generation chain explicitly (the previous manifest is "
                "archived and its blobs are left untouched).",
                code=ErrorCode.CHECKPOINT,
            )
        entries: dict[str, CheckpointEntry] = {}
        if base is not None:
            for entry in base.entries:
                entries[entry.key] = entry
        repaired: list[str] = []
        for key in sorted(snapshots):
            snapshot = snapshots[key]
            digest = self._write_blob(snapshot, repaired=repaired)
            entries[key] = CheckpointEntry(
                key=key,
                sha256=digest,
                nbytes=snapshot.nbytes,
                codec=_PICKLE_CODEC,
                arrays=snapshot.arrays,
            )
        generation = CheckpointGeneration(
            generation=number,
            created_at=datetime.now(UTC).isoformat(),
            entries=tuple(entries[key] for key in sorted(entries)),
        )
        # A damaged record cannot be restored and must not keep its retention
        # slot: dropping it here is what protects the last valid generation.
        discarded = set(damaged)
        retained = [
            existing
            for existing in (previous.generations if previous is not None else ())
            if existing.generation not in discarded
        ]
        retained.append(generation)
        reclaimed: list[int] = []
        while len(retained) > self.retain_generations:
            reclaimed.append(retained.pop(0).generation)
        manifest = CheckpointManifest(
            schema_version=CHECKPOINT_SCHEMA_VERSION,
            fingerprint=dict(self.fingerprint),
            latest_generation=number,
            generations=tuple(retained),
        )
        self._publish_manifest(manifest)
        reclaimed_blobs = self._reclaim_blobs(manifest)
        self._chunk_cache = None
        return CheckpointCommit(
            generation=number,
            entries=generation.entries,
            reclaimed_generations=tuple(reclaimed),
            reclaimed_blobs=reclaimed_blobs,
            discarded_generations=tuple(sorted(discarded)),
            repaired_blobs=tuple(sorted(repaired)),
            base_generation=None if base is None else base.generation,
        )

    def _recovery_base(
        self, manifest: CheckpointManifest | None
    ) -> tuple[CheckpointGeneration | None, tuple[int, ...]]:
        """Return the newest verified complete generation and the damaged ones.

        A generation is verified the way a restore verifies it — every blob
        present with its recorded size and digest, known codec, decodable
        payload and the recorded array shapes and dtypes — so "the base a
        commit carries over from" and "the generation a restore would accept"
        are the same thing. Only generations *newer* than the base are reported
        as damaged: older ones are neither inspected nor needed here, and the
        normal fallback path of :meth:`load_latest` still handles them.
        """
        if manifest is None:
            return None, ()
        damaged: list[int] = []
        for generation in sorted(
            manifest.generations, key=lambda item: item.generation, reverse=True
        ):
            if self._verify_generation(generation):
                return generation, tuple(damaged)
            damaged.append(generation.generation)
        return None, tuple(damaged)

    def _verify_generation(self, generation: CheckpointGeneration) -> bool:
        """Whether a generation would restore completely."""
        try:
            raw = self._read_generation_bytes(generation)
            self._decode_generation(generation, raw)
        except CheckpointCorruptError:
            return False
        return True

    def _write_blob(
        self, snapshot: _SerializedPayload, *, repaired: list[str] | None = None
    ) -> str:
        """Persist one payload under its content address and return the digest.

        An existing file under that address is reused only after its bytes were
        checked against the payload: a same-named file that does not hold this
        content is damaged, and reusing it would publish a generation pointing
        at corruption. The damaged file is repaired atomically (temporary file
        plus ``os.replace``); if the repair cannot be written the commit fails
        before the manifest is switched and the last valid generation stays
        restorable.
        """
        digest = hashlib.sha256(snapshot.data).hexdigest()
        target = self.root / _BLOB_DIRECTORY / digest[:2] / digest
        if target.exists():
            if _blob_holds(target, snapshot.data, digest):
                return digest
            self._write_blob_file(target, snapshot.data)
            if repaired is not None:
                repaired.append(digest)
            return digest
        self._write_blob_file(target, snapshot.data)
        return digest

    def _write_blob_file(self, target: Path, data: bytes) -> None:
        """Write one blob file through a temporary file and an atomic rename."""
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def _reclaim_blobs(self, manifest: CheckpointManifest) -> tuple[str, ...]:
        """Delete blob files no retained generation references.

        Reclamation runs only after the new manifest was published and is
        best-effort: a file that cannot be removed is left for the next commit's
        sweep instead of failing a commit that already succeeded.
        """
        referenced = {
            entry.sha256
            for generation in manifest.generations
            for entry in generation.entries
        }
        blob_root = self.root / _BLOB_DIRECTORY
        if not blob_root.is_dir():
            return ()
        removed: list[str] = []
        for path in sorted(blob_root.rglob("*")):
            if not path.is_file() or path.name in referenced:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            removed.append(path.name)
        for directory in sorted(blob_root.glob("*")):
            if directory.is_dir() and not any(directory.iterdir()):
                try:
                    directory.rmdir()
                except OSError:
                    continue
        return tuple(removed)

    # -- restore -------------------------------------------------------------

    def _read_generation_bytes(
        self, generation: CheckpointGeneration
    ) -> dict[str, bytes]:
        """Read and verify every blob of one generation (no decoding yet)."""
        raw: dict[str, bytes] = {}
        for entry in generation.entries:
            blob = self.root / _BLOB_DIRECTORY / entry.sha256[:2] / entry.sha256
            if not blob.is_file():
                raise CheckpointCorruptError(
                    f"generation {generation.generation} misses the blob of key "
                    f"{entry.key!r} ({blob})",
                    code=ErrorCode.CHECKPOINT,
                )
            try:
                data = blob.read_bytes()
            except OSError as exc:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} cannot read key "
                    f"{entry.key!r}: {exc}",
                    code=ErrorCode.CHECKPOINT,
                ) from exc
            if len(data) != entry.nbytes:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} key {entry.key!r} holds "
                    f"{len(data)} bytes, the manifest records {entry.nbytes}",
                    code=ErrorCode.CHECKPOINT,
                )
            if hashlib.sha256(data).hexdigest() != entry.sha256:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} key {entry.key!r} fails "
                    "its content digest",
                    code=ErrorCode.CHECKPOINT,
                )
            raw[entry.key] = data
        return raw

    def _decode_generation(
        self, generation: CheckpointGeneration, raw: Mapping[str, bytes]
    ) -> dict[str, Any]:
        """Decode verified blobs and re-check the recorded array shapes."""
        values: dict[str, Any] = {}
        for entry in generation.entries:
            if entry.codec != _PICKLE_CODEC:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} key {entry.key!r} uses "
                    f"unknown codec {entry.codec!r}",
                    code=ErrorCode.CHECKPOINT,
                )
            try:
                value = pickle.loads(raw[entry.key])
            except Exception as exc:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} key {entry.key!r} cannot "
                    f"be decoded: {exc}",
                    code=ErrorCode.CHECKPOINT,
                ) from exc
            recorded = {
                record.path: (record.shape, record.dtype) for record in entry.arrays
            }
            observed = {
                record.path: (record.shape, record.dtype)
                for record in _describe_arrays(value)
            }
            if recorded != observed:
                raise CheckpointCorruptError(
                    f"generation {generation.generation} key {entry.key!r} holds "
                    f"arrays {observed} but the manifest records {recorded}",
                    code=ErrorCode.CHECKPOINT,
                )
            values[entry.key] = value
        return values

    def load_latest(self, *, fallback: bool = True) -> CheckpointSnapshot | None:
        """Restore the newest complete commit.

        With ``fallback=False`` a damaged newest generation raises
        :class:`CheckpointCorruptError`; with the default ``True`` the previous
        retained generation is restored instead and ``snapshot.fallback_from``
        names the generation that was skipped. Returns ``None`` when nothing was
        ever committed (or the store is disabled).
        """
        if not self.enabled:
            return None
        manifest = self._read_manifest()
        if manifest is None or not manifest.generations:
            return None
        latest = manifest.latest_generation
        damaged: CheckpointCorruptError | None = None
        for generation in sorted(
            manifest.generations, key=lambda item: item.generation, reverse=True
        ):
            try:
                raw = self._read_generation_bytes(generation)
                values = self._decode_generation(generation, raw)
            except CheckpointCorruptError as exc:
                damaged = exc
                if not fallback:
                    raise
                continue
            return CheckpointSnapshot(
                generation=generation.generation,
                manifest=manifest,
                values=MappingProxyType(values),
                fallback_from=None if generation.generation == latest else latest,
            )
        if damaged is not None:
            raise CheckpointCorruptError(
                f"no complete checkpoint generation is restorable: {damaged}",
                code=ErrorCode.CHECKPOINT,
            ) from damaged
        return None

    def load_generation(self, number: int) -> CheckpointSnapshot:
        """Restore one specific retained generation (strictly)."""
        if not self.enabled:
            raise CheckpointError(
                "checkpointing is disabled; no generation can be restored",
                code=ErrorCode.CHECKPOINT,
            )
        manifest = self._read_manifest()
        if manifest is None:
            raise CheckpointError(
                "no checkpoint has been committed yet",
                code=ErrorCode.CHECKPOINT,
            )
        generation = manifest.generation(number)
        raw = self._read_generation_bytes(generation)
        values = self._decode_generation(generation, raw)
        return CheckpointSnapshot(
            generation=generation.generation,
            manifest=manifest,
            values=MappingProxyType(values),
        )

    # -- per-key chunk cache (scan chunks) -----------------------------------

    def load_chunk(self, key: str) -> Any | None:
        """Return one cached chunk, preferring unflushed staged chunks."""
        if not self.enabled:
            return None
        staged = self._pending_chunks.get(key)
        if staged is not None:
            return pickle.loads(staged.data)
        if not self.manifest_path.exists():
            return None
        manifest = self._read_manifest()
        if manifest is None or manifest.latest() is None:
            return None
        generation = manifest.latest()
        assert generation is not None
        cached = self._chunk_cache
        if cached is None or cached[0] != generation.generation:
            raw = self._read_generation_bytes(generation)
            self._chunk_cache = (generation.generation, raw)
            cached = self._chunk_cache
        data = cached[1].get(key)
        if data is None:
            return None
        values = self._decode_generation(
            CheckpointGeneration(
                generation=generation.generation,
                created_at=generation.created_at,
                entries=tuple(
                    entry for entry in generation.entries if entry.key == key
                ),
            ),
            {key: data},
        )
        return values[key]

    def save_chunk(self, key: str, payload: Any) -> None:
        """Stage one independent chunk; flush once ``interval_chunks`` are staged."""
        if not self.enabled:
            return
        if key in self._pending_chunks:
            raise CheckpointError(
                f"chunk key {key!r} is already staged but not flushed",
                code=ErrorCode.CHECKPOINT,
            )
        self._pending_chunks[key] = _serialize_payload(payload)
        if len(self._pending_chunks) >= self.interval_chunks:
            self.flush()

    def flush(self) -> CheckpointCommit | None:
        """Publish all staged chunks as one generation (atomic)."""
        if not self.enabled:
            self._pending_chunks.clear()
            return None
        if not self._pending_chunks:
            return None
        staged = dict(self._pending_chunks)
        commit = self._commit_snapshots(staged)
        self._pending_chunks.clear()
        return commit

    def complete(self) -> None:
        """Finish the job's checkpointing according to ``keep_on_success``.

        Called by the scheduler only after the job's outputs were handled. When
        ``keep_on_success`` is False the whole ``.checkpoints`` tree is removed;
        otherwise staged chunks are flushed and every retained generation stays.
        Cancellation and failure never reach this method, so the last valid
        generation is preserved.
        """
        if not self.enabled:
            return
        if self.keep_on_success:
            self.flush()
            return
        self._pending_chunks.clear()
        self._chunk_cache = None
        if not self.root.exists():
            return
        for path in self.root.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        self.root.rmdir()
