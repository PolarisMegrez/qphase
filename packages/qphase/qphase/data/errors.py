"""qphase: Artifact Error Taxonomy
---------------------------------------------------------
Differentiated error types for the artifact store, so service/GUI layers can
distinguish *not found*, *unsupported schema*, *corrupt manifest* and
*missing/unknown adapter* instead of collapsing every failure into one opaque
error.

Public API
----------
ArtifactError
    Base class of all artifact store errors.
ArtifactNotFoundError
    Artifact directory, manifest or referenced payload file is missing.
ArtifactAmbiguousError
    Artifact identity resolves to more than one occurrence location.
ArtifactUnsupportedError
    Manifest or descriptor schema version is not supported.
ArtifactCorruptError
    Manifest/payload failed structural or cross-field validation.
ArtifactAdapterError
    Storage adapter is unknown, duplicated or cannot materialize.
IncrementalWriteError
    Base class of incremental-write failures (protocol misuse, missing
    capability, budget exhaustion).
"""

from __future__ import annotations

from ..core.errors import QPhaseError

__all__ = [
    "ArtifactAdapterError",
    "ArtifactAmbiguousError",
    "ArtifactCorruptError",
    "ArtifactError",
    "ArtifactNotFoundError",
    "ArtifactUnsupportedError",
    "IncrementalWriteBudgetError",
    "IncrementalWriteContractError",
    "IncrementalWriteError",
    "IncrementalWriteUnsupportedError",
]


class ArtifactError(QPhaseError):
    """Base class of all artifact store errors."""


class ArtifactNotFoundError(ArtifactError, FileNotFoundError):
    """Artifact directory, manifest or referenced payload file is missing.

    Also subclasses :class:`FileNotFoundError` so existing callers that map
    missing artifacts to 404 keep working.
    """


class ArtifactAmbiguousError(ArtifactError):
    """An artifact identity resolves to more than one location.

    ``artifact_id`` identifies the immutable artifact; each location is an
    occurrence. Without an explicit occurrence context (session/job) the
    resolver must not pick one location arbitrarily.
    """


class ArtifactUnsupportedError(ArtifactError):
    """Manifest or descriptor schema version is not supported."""


class ArtifactCorruptError(ArtifactError):
    """Manifest or payload failed structural/cross-field validation."""


class ArtifactAdapterError(ArtifactError):
    """Storage adapter is unknown, duplicated or cannot materialize."""


class IncrementalWriteError(QPhaseError):
    """Base class of incremental-write failures."""


class IncrementalWriteUnsupportedError(IncrementalWriteError):
    """The provider queried does not offer incremental writing."""


class IncrementalWriteContractError(IncrementalWriteError):
    """A write violated the incremental-write contract.

    Raised for out-of-extent selections, shape or dtype mismatches, overlapping
    writes, missing coverage at ``finalize``, a schema that is not closed, or
    use of a writer after it was finalized or aborted.
    """


class IncrementalWriteBudgetError(IncrementalWriteError):
    """A write would exceed the declared writer byte budget."""
