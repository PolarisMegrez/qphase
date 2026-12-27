"""qphase: Artifact Manifest v4 and Storage Adapter Contract
---------------------------------------------------------
The current artifact manifest is the single public restore entry point for
persisted data products. It records, per artifact:

- artifact schema/version/id and creation time;
- product names with their full :class:`ProductSchema`;
- the storage adapter id and the per-variable chunk/shard mapping;
- JSON provenance (plugin/config/backend fingerprints, conventions);
- parent artifact ids.

Trust model:

- manifests and refs name *registered adapter ids* (``name/version``), never
  Python code — restoring an artifact cannot import arbitrary modules;
- all payload paths are validated as artifact-relative POSIX paths and
  re-resolved under the artifact root at open time (no ``..``, absolute,
  drive, UNC or symlink escapes);
- integrity is verified at the manifest/product boundary through schema,
  descriptor, path, key, dtype and shape checks. Payload checksums are not a
  normal artifact responsibility; detached checksums belong to future import
  or export boundaries.

Storage adapters implement :class:`StorageAdapterProtocol`; the NPZ 3.x
adapter (:mod:`qphase.data.npz`) is the reference implementation. Other
adapters (e.g. Zarr) can register through :func:`register_adapter` without
changing the manifest format; registration never silently overwrites an
existing adapter id.

All manifest data is plain JSON; payload files use native dtypes only —
restoring never requires ``allow_pickle``.

Public API
----------
StorageVariableSummary
    Adapter-independent per-variable storage summary.
ProductStorage
    Adapter id, common summary and adapter-specific descriptor.
ProductEntry
    One named product inside an artifact manifest.
BundleDescriptor
    Persisted bundle type/adapter plus product roles.
ArtifactManifest
    The current artifact manifest.
StorageAdapterProtocol
    Persistence adapter contract.
save_products
    Persist typed datasets and write the current v4 manifest.
load_products
    Reopen an artifact directory as lazily-backed datasets.
load_bundle
    Restore an artifact directory as a (generic or adapted) bundle object.
read_artifact_attachment
    Read a manifest-declared auxiliary attachment file.
list_artifact_attachments
    List manifest-declared attachments (metadata only).
register_adapter
    Register a storage adapter implementation.
register_bundle_adapter
    Register a bundle adapter restoring concrete bundle types.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable
from uuid import uuid4

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ..core.utils import canonical_json
from .artifact import ArtifactRef
from .datasets import Dataset, SpectralDataset, StatisticsDataset, TimeSeriesDataset
from .errors import (
    ArtifactAdapterError,
    ArtifactCorruptError,
    ArtifactError,
    ArtifactNotFoundError,
    ArtifactUnsupportedError,
)
from .kinds import DataKind
from .product import RuntimeProductBacking
from .resolver import ArtifactResolverProtocol
from .schema import ProductSchema, VariableSchema

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "ATTACHMENTS_PROVENANCE_KEY",
    "GENERIC_BUNDLE_ADAPTER_ID",
    "GENERIC_BUNDLE_TYPE_ID",
    "MANIFEST_FILENAME",
    "ArtifactAttachmentInfo",
    "ArtifactManifest",
    "BundleAdapterProtocol",
    "BundleDescriptor",
    "ProductEntry",
    "ProductStorage",
    "StorageAdapterProtocol",
    "StorageVariableSummary",
    "list_artifact_attachments",
    "load_bundle",
    "load_products",
    "read_artifact_attachment",
    "register_adapter",
    "register_bundle_adapter",
    "resolve_artifact_path",
    "save_products",
    "validate_artifact_relative_path",
]

#: Manifest schema identifier for the current qphase artifact format.
ARTIFACT_SCHEMA_VERSION: Literal["qphase.artifact/4"] = "qphase.artifact/4"

#: Manifest file name inside every artifact directory.
MANIFEST_FILENAME = "artifact_manifest.json"

_SAFE_STEM_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
_DRIVE_PATTERN = re.compile(r"^[A-Za-z]:$")

#: Default shard target: 64 MiB of payload per chunk.
DEFAULT_SHARD_TARGET_BYTES = 64 * (1 << 20)


# -- path safety --------------------------------------------------------------


def validate_artifact_relative_path(value: str) -> str:
    """Validate one manifest-relative POSIX payload path.

    Payload paths must be non-empty relative POSIX paths: no absolute paths,
    drive letters, UNC prefixes, empty/``.``/``..`` parts, backslashes or
    NUL bytes. This is part of the loader's trusted path, not only of
    development-time validators.
    """
    if not value or "\x00" in value:
        raise ValueError("artifact paths must be non-empty and NUL-free")
    if "\\" in value:
        raise ValueError(f"artifact paths must use POSIX separators, got {value!r}")
    if value.startswith("/"):
        raise ValueError(f"absolute artifact paths are not allowed: {value!r}")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(
            f"artifact paths must not contain empty/'.'/'..' parts: {value!r}"
        )
    if ":" in parts[0] or _DRIVE_PATTERN.match(parts[0]):
        raise ValueError(f"drive/UNC artifact paths are not allowed: {value!r}")
    return value


def resolve_artifact_path(root: Path | str, relative: str) -> Path:
    """Resolve a manifest-relative path, refusing escapes.

    Re-validates the relative path and checks the fully resolved path stays
    under the resolved artifact root, so symlink/junction escapes are
    rejected at open time as well.
    """
    validate_artifact_relative_path(relative)
    root_resolved = Path(root).resolve()
    resolved = (root_resolved / relative).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ArtifactCorruptError(
            f"artifact path escapes the artifact root: {relative!r}"
        )
    return resolved


# -- manifest models ------------------------------------------------------------


class StorageVariableSummary(BaseModel):
    """Adapter-independent per-variable storage summary.

    The common summary lets core cross-check storage against the product
    schema (and lets service/GUI list sizes) without understanding the
    adapter-specific descriptor.
    """

    model_config = ConfigDict(extra="forbid")

    full_shape: tuple[int, ...]
    dtype: str
    nbytes: int = Field(ge=0)
    chunk_count: int = Field(ge=1)


class ProductStorage(BaseModel):
    """Storage description of one product.

    ``adapter`` names the registered storage adapter id; ``summary`` is the
    generic per-variable shape/dtype/nbytes/chunk_count listing core
    validates against the product schema; ``descriptor`` is adapter-specific
    strict JSON (chunk mapping, keys, ranges) parsed and validated by the
    registered adapter under ``descriptor_schema``.
    """

    model_config = ConfigDict(extra="forbid")

    adapter: str = Field(min_length=1)
    descriptor_schema: str = Field(min_length=1)
    summary: dict[str, StorageVariableSummary]
    descriptor: dict[str, Any]

    @field_validator("descriptor")
    @classmethod
    def _check_descriptor_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("storage descriptor must be JSON-serializable") from exc
        return value


class ProductEntry(BaseModel):
    """One named product inside an artifact manifest."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    product_schema: ProductSchema
    storage: ProductStorage


#: Bundle type of a plain product collection (no resource-specific semantics).
GENERIC_BUNDLE_TYPE_ID = "generic.dataset_bundle/1"

#: Adapter id of the built-in generic bundle builder.
GENERIC_BUNDLE_ADAPTER_ID = "generic/1"


class BundleDescriptor(BaseModel):
    """Descriptor restoring how a product collection forms one result.

    ``type_id`` names the bundle type (``generic.dataset_bundle/1``,
    ``sde.bundle/1``, ...); ``adapter_id`` selects the *registered* bundle
    adapter used to rebuild a concrete bundle (a trusted registry id, never
    a code path); ``descriptor`` holds adapter-validated JSON (scan layout,
    bundle metadata); ``product_roles`` maps stable semantic roles to
    job-local product names.
    """

    model_config = ConfigDict(extra="forbid")

    type_id: str = Field(min_length=1)
    adapter_id: str = Field(min_length=1)
    descriptor_schema: str = Field(min_length=1)
    descriptor: dict[str, Any] = Field(default_factory=dict)
    product_roles: dict[str, str] = Field(default_factory=dict)

    @field_validator("descriptor")
    @classmethod
    def _check_descriptor_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            canonical_json(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("bundle descriptor must be JSON-serializable") from exc
        return value


class ArtifactManifest(BaseModel):
    """The current artifact manifest: the public restore entry point."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["qphase.artifact/4"] = ARTIFACT_SCHEMA_VERSION
    artifact_id: str = Field(min_length=1)
    created_at: str
    bundle: BundleDescriptor
    products: list[ProductEntry] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    parents: list[str] = Field(default_factory=list)

    @field_validator("artifact_id")
    @classmethod
    def _check_artifact_id(cls, value: str) -> str:
        if ":" in value:
            raise ValueError(
                f"artifact_id {value!r} must not contain ':'; it is reserved "
                "as the catalog object-id separator"
            )
        return value

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"created_at must be an ISO 8601 timestamp, got {value!r}"
            ) from exc
        if parsed.tzinfo is None:
            raise ValueError("created_at must carry timezone information")
        return value

    @field_validator("products")
    @classmethod
    def _check_unique_products(cls, value: list[ProductEntry]) -> list[ProductEntry]:
        names = [entry.name for entry in value]
        if len(set(names)) != len(names):
            raise ValueError("artifact product names must be unique")
        return value

    @field_validator("parents")
    @classmethod
    def _check_unique_parents(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("artifact parents must be unique")
        return value

    @field_validator("provenance")
    @classmethod
    def _check_provenance_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            canonical_json(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("manifest provenance must be JSON-serializable") from exc
        return value

    @model_validator(mode="after")
    def _check_identity(self) -> ArtifactManifest:
        declared = self.provenance.get("artifact_id")
        if declared is not None and declared != self.artifact_id:
            raise ValueError(
                "provenance artifact_id conflicts with manifest artifact_id"
            )
        return self

    def product_entry(self, name: str) -> ProductEntry:
        """Return the entry of the product with the given name."""
        for entry in self.products:
            if entry.name == name:
                return entry
        raise KeyError(f"unknown product {name!r}")

    def product_ref(self, name: str) -> ArtifactRef:
        """Build the durable reference of one product."""
        entry = self.product_entry(name)
        return ArtifactRef(
            artifact_id=self.artifact_id,
            product_name=name,
            product_schema=entry.product_schema,
            storage_adapter=entry.storage.adapter,
        )

    def write(self, directory: Path | str) -> Path:
        """Write the manifest JSON into the artifact directory."""
        self._cross_validate()
        path = Path(directory) / MANIFEST_FILENAME
        path.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def read(cls, directory: Path | str) -> ArtifactManifest:
        """Read and fully validate the current manifest of an artifact directory.

        Raises typed errors for missing, unsupported or structurally invalid
        manifests.
        """
        path = Path(directory) / MANIFEST_FILENAME
        if not path.exists():
            raise ArtifactNotFoundError(f"no artifact manifest at {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ArtifactCorruptError(
                f"failed to parse artifact manifest {path}: {exc}"
            ) from exc
        version = raw.get("schema_version") if isinstance(raw, dict) else None
        if version != ARTIFACT_SCHEMA_VERSION:
            raise ArtifactUnsupportedError(
                f"unsupported artifact schema version {version!r}; expected "
                f"{ARTIFACT_SCHEMA_VERSION!r}"
            )
        try:
            manifest = cls.model_validate(raw)
        except ValidationError as exc:
            raise ArtifactCorruptError(
                f"artifact manifest {path} is invalid: {exc}"
            ) from exc
        manifest._cross_validate()
        return manifest

    def _cross_validate(self) -> None:
        """Cross-field and descriptor validation layer.

        Validates generic summaries and descriptors owned by adapters that
        are registered in this process. Unknown adapters remain listable.
        """
        product_names = {entry.name for entry in self.products}
        unknown_roles = sorted(
            target
            for target in self.bundle.product_roles.values()
            if target not in product_names
        )
        if unknown_roles:
            raise ArtifactCorruptError(
                f"bundle product_roles reference unknown products {unknown_roles}"
            )
        payload_owners: dict[str, str] = {}
        for entry in self.products:
            _validate_product_entry(entry)
            if storage_adapter_available(entry.storage.adapter):
                adapter = _resolve_adapter(entry.storage.adapter)
                try:
                    adapter.validate_descriptor(entry)
                except ArtifactError:
                    raise
                except (KeyError, TypeError, ValueError, ValidationError) as exc:
                    raise ArtifactCorruptError(
                        f"storage descriptor of product {entry.name!r} is "
                        f"invalid: {exc}"
                    ) from exc
                for file in adapter.referenced_files(entry):
                    previous = payload_owners.setdefault(file, entry.name)
                    if previous != entry.name:
                        raise ArtifactCorruptError(
                            f"payload file {file!r} is referenced across products "
                            f"{previous!r} and {entry.name!r}"
                        )
        bundle_adapter = _BUNDLE_ADAPTERS.get(self.bundle.adapter_id)
        if bundle_adapter is not None:
            try:
                bundle_adapter.validate_descriptor(self.bundle)
            except ArtifactError:
                raise
            except (KeyError, TypeError, ValueError, ValidationError) as exc:
                raise ArtifactCorruptError(
                    f"bundle descriptor for adapter "
                    f"{self.bundle.adapter_id!r} is invalid: {exc}"
                ) from exc
            try:
                bundle_adapter.validate_manifest(self)
            except ArtifactError:
                raise
            except (KeyError, TypeError, ValueError, ValidationError) as exc:
                raise ArtifactCorruptError(
                    f"bundle manifest for adapter "
                    f"{self.bundle.adapter_id!r} is invalid: {exc}"
                ) from exc


# -- cross-field validation -----------------------------------------------------


def _validate_product_entry(entry: ProductEntry) -> None:
    """Validate the storage summary against the product schema."""
    if not entry.product_schema.is_closed:
        raise ArtifactCorruptError(
            f"product {entry.name!r} schema must be closed before persistence"
        )
    schema_vars = {
        variable.name: variable for variable in entry.product_schema.variables
    }
    summary_vars = entry.storage.summary
    missing = sorted(set(schema_vars) - set(summary_vars))
    extra = sorted(set(summary_vars) - set(schema_vars))
    if missing or extra:
        raise ArtifactCorruptError(
            f"storage variables of product {entry.name!r} do not match the "
            f"product schema (missing: {missing}, extra: {extra})"
        )
    for name, variable in schema_vars.items():
        _validate_variable_summary(entry, variable, summary_vars[name])


def _validate_variable_summary(
    entry: ProductEntry,
    variable: VariableSchema,
    summary: StorageVariableSummary,
) -> None:
    """Validate one variable's generic summary against its schema."""
    label = f"variable {variable.name!r} of product {entry.name!r}"
    expected_dtype = np.dtype(variable.dtype)
    if np.dtype(summary.dtype) != expected_dtype:
        raise ArtifactCorruptError(
            f"{label} summary has dtype {summary.dtype!r}, expected "
            f"{expected_dtype.str!r}"
        )
    if len(summary.full_shape) != len(variable.dims):
        raise ArtifactCorruptError(
            f"{label} summary has rank {len(summary.full_shape)}, expected "
            f"{len(variable.dims)}"
        )
    for dim, size in zip(variable.dims, summary.full_shape, strict=True):
        axis = entry.product_schema.axis(dim)
        if axis.size is not None and axis.size != size:
            raise ArtifactCorruptError(
                f"{label} summary shape {summary.full_shape} does not match "
                f"the closed axis {axis.name!r} of size {axis.size}"
            )
    expected_nbytes = (
        int(np.prod(summary.full_shape)) * expected_dtype.itemsize
        if summary.full_shape
        else expected_dtype.itemsize
    )
    if summary.nbytes != expected_nbytes:
        raise ArtifactCorruptError(
            f"{label} summary declares {summary.nbytes} bytes, expected "
            f"{expected_nbytes} for shape {summary.full_shape} and dtype "
            f"{expected_dtype.str!r}"
        )


# -- storage adapter registry ---------------------------------------------------


@runtime_checkable
class StorageAdapterProtocol(Protocol):
    """Persistence adapter contract for typed data products.

    Adapters write a runtime-backed dataset as chunk files plus a storage
    record, reopen a storage record as a lazily-reading runtime backing and
    restore artifact refs. The NPZ 3.x adapter is the reference
    implementation; further adapters (e.g. Zarr) plug in without manifest
    changes.
    """

    @property
    def adapter_id(self) -> str:
        """Stable adapter identifier recorded in the manifest."""
        ...

    def write_product(
        self,
        name: str,
        dataset: Dataset,
        directory: Path,
        *,
        shard_target_bytes: int,
        file_stem: str,
        layout: str = "sharded",
    ) -> ProductStorage:
        """Persist one product and return its storage record.

        ``layout="single"`` writes one payload file per product (variables
        addressed by adapter-specific keys, no external sharding);
        ``layout="sharded"`` splits variables into byte-targeted chunks.
        """
        ...

    @property
    def descriptor_schema(self) -> str:
        """Schema id of the adapter-specific storage descriptor."""
        ...

    def parse_storage(self, entry: ProductEntry) -> Any:
        """Strictly parse and validate the adapter-specific descriptor.

        Implementations verify the descriptor schema id, the chunk mapping
        (dtype/shape/coverage/ranges) against the product schema and payload
        path safety, returning an adapter-owned validated representation.
        """
        ...

    def validate_descriptor(self, entry: ProductEntry) -> None:
        """Validate adapter metadata without reading payload bytes."""
        ...

    def referenced_files(self, entry: ProductEntry) -> dict[str, str]:
        """Report payload files referenced by one product entry.

        Returns a mapping of artifact-relative file path to an owner label
        (e.g. ``product.variable``); core aggregates these across products
        to reject payload files shared between variables.
        """
        ...

    def open_product(
        self, entry: ProductEntry, directory: Path
    ) -> RuntimeProductBacking:
        """Open a stored product as a lazily-reading runtime backing."""
        ...

    def open_ref(
        self,
        ref: ArtifactRef,
        *,
        resolver: ArtifactResolverProtocol | None = None,
    ) -> RuntimeProductBacking:
        """Open the product referenced by an artifact ref.

        ``resolver`` turns the ref's artifact id into an on-disk location;
        artifact materialization must provide it explicitly.
        """
        ...


_ADAPTERS: dict[str, StorageAdapterProtocol] = {}


def register_adapter(adapter: StorageAdapterProtocol) -> None:
    """Register a storage adapter under its adapter id.

    Registration never silently overwrites an existing id: upgrades must use
    a new adapter id (and descriptor schema), so persisted artifacts keep
    their original semantics.
    """
    existing = _ADAPTERS.get(adapter.adapter_id)
    if existing is not None and existing is not adapter:
        raise ArtifactAdapterError(
            f"storage adapter {adapter.adapter_id!r} is already registered; "
            "refusing to overwrite it"
        )
    _ADAPTERS[adapter.adapter_id] = adapter


def _resolve_adapter(adapter_id: str) -> StorageAdapterProtocol:
    if adapter_id not in _ADAPTERS:
        # Ensure the built-in NPZ adapter is registered (exactly once).
        from .npz import NpzStorageAdapter

        if NpzStorageAdapter.ADAPTER_ID not in _ADAPTERS:
            register_adapter(NpzStorageAdapter())
    try:
        return _ADAPTERS[adapter_id]
    except KeyError:
        raise ArtifactAdapterError(
            f"unknown storage adapter {adapter_id!r}; registered: {sorted(_ADAPTERS)}"
        ) from None


def storage_adapter(adapter_id: str) -> StorageAdapterProtocol:
    """Return the storage adapter registered under one adapter id."""
    return _resolve_adapter(adapter_id)


def storage_adapter_available(adapter_id: str) -> bool:
    """Return whether a storage adapter id is registered in this process."""
    try:
        _resolve_adapter(adapter_id)
    except ArtifactAdapterError:
        return False
    return True


def storage_referenced_files(entry: ProductEntry) -> dict[str, str]:
    """Map payload files referenced by one manifest entry to their owners.

    Pure descriptor parsing — payload bytes are never read. Raises
    :class:`ArtifactAdapterError` when the entry's storage adapter is not
    registered in this process.
    """
    return _resolve_adapter(entry.storage.adapter).referenced_files(entry)


_DATASET_BY_KIND: dict[DataKind, type[Dataset]] = {
    DataKind.TIME_SERIES: TimeSeriesDataset,
    DataKind.SPECTRAL: SpectralDataset,
    DataKind.STATISTICS: StatisticsDataset,
}


def _sanitize(name: str) -> str:
    return _SAFE_STEM_PATTERN.sub("_", name) or "product"


# -- write/read entry points ----------------------------------------------------


def _publication_sources(
    products: Mapping[str, Dataset], artifact_id: str | None
) -> tuple[dict[str, Any], list[str]]:
    """Carry product input identities, never the source's full provenance."""
    sources: dict[str, Any] = {}
    parents: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            identity = value.get("artifact_id")
            if isinstance(identity, str):
                if identity not in parents:
                    parents.append(identity)
                # A published input is the direct parent. Its own composition
                # history describes ancestors, not extra direct inputs.
                return
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for name, product in products.items():
        if not isinstance(product, Dataset):
            raise TypeError(
                f"product {name!r} must be a Dataset, got {type(product).__name__}"
            )
        provenance = product.provenance
        if artifact_id is not None and provenance.get("artifact_id") == artifact_id:
            # On an unchanged copy, keep the original input mapping. The
            # artifact being copied cannot be one of its own inputs.
            prior = provenance.get("product_sources")
            if isinstance(prior, dict) and name in prior:
                sources[name] = prior[name]
            continue
        source = {
            key: provenance[key]
            for key in ("artifact_id", "product", "composition")
            if key in provenance
        }
        if source:
            sources[name] = source
            collect(source)
    return sources, parents


def save_products(
    directory: Path | str,
    products: Mapping[str, Dataset],
    *,
    provenance: Mapping[str, Any] | None = None,
    parents: Sequence[str] = (),
    artifact_id: str | None = None,
    shard_target_bytes: int = DEFAULT_SHARD_TARGET_BYTES,
    bundle: BundleDescriptor | None = None,
    layout: str = "sharded",
    replace: bool = False,
) -> ArtifactManifest:
    """Persist typed datasets and write the current artifact manifest.

    The write is transactional: chunks are staged in a unique on-disk
    staging directory, structurally checked by the adapter, atomically moved
    to their final names, and the manifest is published last through an
    atomic ``os.replace`` — a failure before
    publication leaves any pre-existing artifact fully readable.

    ``layout="single"`` stores every variable of a product as a key of one
    payload file (no external sharding, ``shard_target_bytes`` is ignored);
    ``layout="sharded"`` splits variables along a planned named axis into
    byte-targeted chunk files. An existing manifest is never overwritten
    unless ``replace=True``; replacement writes new file names and only
    removes the old payload after the new manifest is published.

    Artifact-backed datasets are fully materialized first (an explicit
    load, never an implicit one); device-resident payloads are copied to
    the host with an explicit ``copy_policy="allow"`` at save time. An
    empty mapping is allowed and produces a manifest with no products.
    Product input identities and composition trees are retained under
    ``provenance.product_sources``; their nearest published inputs are added
    to ``parents``. Source provenance never chooses the new artifact id.
    Without an explicit ``bundle`` descriptor a generic bundle is recorded,
    restoring the products as a
    :class:`~qphase.data.bundle.GenericDataBundle`.
    """
    if not isinstance(products, Mapping):
        raise TypeError(
            f"products must be a mapping of name to Dataset, got "
            f"{type(products).__name__}"
        )
    if layout not in {"single", "sharded"}:
        raise ValueError(f"unsupported storage layout {layout!r}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    from .npz import NpzStorageAdapter  # local: npz depends on this module
    from .resolver import register_artifact_location

    adapter = _resolve_adapter(NpzStorageAdapter.ADAPTER_ID)
    manifest_path = directory / MANIFEST_FILENAME
    old_files: set[str] = set()
    if manifest_path.exists():
        if not replace:
            raise ArtifactError(
                f"an artifact manifest already exists at {directory}; pass "
                "replace=True to overwrite it"
            )
        old_manifest = ArtifactManifest.read(directory)
        if artifact_id == old_manifest.artifact_id:
            raise ArtifactError("replacement requires a new artifact id")
        for old_entry in old_manifest.products:
            old_adapter = _resolve_adapter(old_entry.storage.adapter)
            old_files.update(old_adapter.referenced_files(old_entry))

    token = uuid4().hex[:8]
    staging = directory / f".staging-{token}"
    staging.mkdir()
    tmp_manifest = directory / f".{MANIFEST_FILENAME}.{token}.tmp"
    moved: list[str] = []
    new_files: set[str] = set()
    try:
        provenance_dict = dict(provenance or {})
        parent_list = [str(parent) for parent in parents]
        sources, source_parents = _publication_sources(products, artifact_id)
        if sources:
            provenance_dict.setdefault("product_sources", sources)
        for parent in source_parents:
            if parent != artifact_id and parent not in parent_list:
                parent_list.append(parent)
        entries: list[ProductEntry] = []
        for index, (name, dataset) in enumerate(products.items()):
            if dataset.is_artifact_backed:
                dataset = dataset.materialize()
            if not dataset.schema.is_closed:
                raise ValueError(
                    f"product {name!r} schema must be closed before persistence"
                )
            # Replacement writes fresh file names, so publishing can never
            # clobber payload the old manifest still references.
            stem = f"{index:02d}_{_sanitize(name)}"
            if old_files:
                stem = f"{stem}__r{token}"
            storage = adapter.write_product(
                name,
                dataset,
                staging,
                shard_target_bytes=shard_target_bytes,
                file_stem=stem,
                layout=layout,
            )
            entry = ProductEntry(
                name=name,
                product_schema=dataset.schema,
                storage=storage,
            )
            for file in adapter.referenced_files(entry):
                if file in new_files:
                    raise ArtifactError(
                        f"writer produced a duplicate chunk file name {file!r}"
                    )
                new_files.add(file)
            entries.append(entry)

        if bundle is None:
            bundle = BundleDescriptor(
                type_id=GENERIC_BUNDLE_TYPE_ID,
                adapter_id=GENERIC_BUNDLE_ADAPTER_ID,
                descriptor_schema=GENERIC_BUNDLE_TYPE_ID,
                descriptor={},
                product_roles={},
            )
        if artifact_id is None:
            artifact_id = uuid4().hex
        manifest = ArtifactManifest(
            artifact_id=artifact_id,
            created_at=datetime.now(UTC).isoformat(),
            bundle=bundle,
            products=entries,
            provenance=provenance_dict,
            parents=parent_list,
        )
        manifest._cross_validate()

        if not old_files:
            collisions = sorted(
                file for file in new_files if (directory / file).exists()
            )
            if collisions:
                raise ArtifactError(
                    "refusing first artifact publish because payload paths "
                    f"already exist: {collisions}"
                )

        # Publish chunks, then the manifest (atomic replace); the manifest
        # is the commit point of the transaction.
        for file in sorted(new_files):
            os.replace(staging / file, directory / file)
            moved.append(file)
        tmp_manifest.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_manifest, manifest_path)
    except BaseException:
        tmp_manifest.unlink(missing_ok=True)
        for file in moved:
            (directory / file).unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # The new manifest is live: only now may the replaced payload go away.
    for file in old_files - new_files:
        (directory / file).unlink(missing_ok=True)
    register_artifact_location(manifest.artifact_id, directory)
    return manifest


def load_products(directory: Path | str) -> dict[str, Dataset]:
    """Reopen an artifact directory as lazily-backed datasets.

    Payloads are not read: the returned datasets are backed by lazy handles
    that load chunks on demand (and only the chunks a selection touches).
    The manifest is fully validated first; unknown storage adapters raise
    :class:`ArtifactAdapterError`.
    """
    directory = Path(directory)
    manifest = ArtifactManifest.read(directory)
    return _load_products(manifest, directory)


def _load_products(manifest: ArtifactManifest, directory: Path) -> dict[str, Dataset]:
    """Open the products of an already-validated manifest.

    Every entry's adapter-specific descriptor is strictly parsed by its
    registered adapter; payload files shared between variables (within or
    across products) are rejected before any handle is created.
    """
    from .resolver import register_artifact_location

    result: dict[str, Dataset] = {}
    files: dict[str, str] = {}
    for entry in manifest.products:
        adapter = _resolve_adapter(entry.storage.adapter)
        for file, owner in adapter.referenced_files(entry).items():
            previous = files.setdefault(file, owner)
            if previous != owner:
                raise ArtifactCorruptError(
                    f"chunk file {file!r} is referenced by both {previous} and {owner}"
                )
        backing = adapter.open_product(entry, directory)
        dataset_class = _DATASET_BY_KIND[entry.product_schema.kind]
        result[entry.name] = dataset_class(
            entry.product_schema,
            backing,
            provenance={
                **manifest.provenance,
                "artifact_id": manifest.artifact_id,
                "product": entry.name,
            },
        )
    register_artifact_location(manifest.artifact_id, directory)
    return result


# -- bundle restore -------------------------------------------------------------


@runtime_checkable
class BundleAdapterProtocol(Protocol):
    """Metadata validator and concrete bundle restorer."""

    @property
    def adapter_id(self) -> str: ...

    @property
    def descriptor_schema(self) -> str: ...

    def validate_descriptor(self, descriptor: BundleDescriptor) -> None: ...

    def validate_manifest(self, manifest: ArtifactManifest) -> None:
        """Cross-check bundle metadata against product schemas."""
        ...

    def build(
        self, manifest: ArtifactManifest, products: dict[str, Dataset]
    ) -> Any: ...


class _GenericBundleAdapter:
    adapter_id = GENERIC_BUNDLE_ADAPTER_ID
    descriptor_schema = GENERIC_BUNDLE_TYPE_ID

    def validate_descriptor(self, descriptor: BundleDescriptor) -> None:
        if descriptor.type_id != GENERIC_BUNDLE_TYPE_ID:
            raise ArtifactCorruptError(
                f"generic bundle adapter cannot restore type {descriptor.type_id!r}"
            )
        if descriptor.descriptor_schema != self.descriptor_schema:
            raise ArtifactUnsupportedError(
                f"generic bundle descriptor schema "
                f"{descriptor.descriptor_schema!r} is unsupported; expected "
                f"{self.descriptor_schema!r}"
            )
        if descriptor.descriptor:
            raise ArtifactCorruptError("generic bundle descriptor must be empty")

    def build(self, manifest: ArtifactManifest, products: dict[str, Dataset]) -> Any:
        from .bundle import GenericDataBundle

        return GenericDataBundle(
            products,
            manifest.bundle,
            provenance=manifest.provenance,
            metadata={"artifact_id": manifest.artifact_id},
            parents=manifest.parents,
        )

    def validate_manifest(self, manifest: ArtifactManifest) -> None:
        self.validate_descriptor(manifest.bundle)


_GENERIC_BUNDLE_ADAPTER = _GenericBundleAdapter()
_BUNDLE_ADAPTERS: dict[str, BundleAdapterProtocol] = {
    GENERIC_BUNDLE_ADAPTER_ID: _GENERIC_BUNDLE_ADAPTER
}


def register_bundle_adapter(adapter: BundleAdapterProtocol) -> None:
    """Register a validating concrete-bundle adapter."""
    if not isinstance(adapter, BundleAdapterProtocol):
        raise ArtifactAdapterError(
            "bundle adapters must implement BundleAdapterProtocol"
        )
    existing = _BUNDLE_ADAPTERS.get(adapter.adapter_id)
    if existing is not None and existing is not adapter:
        raise ArtifactAdapterError(
            f"bundle adapter {adapter.adapter_id!r} is already registered; refusing "
            "to overwrite it"
        )
    _BUNDLE_ADAPTERS[adapter.adapter_id] = adapter


def load_bundle(directory: Path | str) -> Any:
    """Restore a current artifact directory as a bundle object.

    The manifest's bundle adapter id selects the registered builder; without
    a registered builder a :class:`~qphase.data.bundle.GenericDataBundle` is
    returned, so core can always restore any artifact even when the owning
    resource package is not installed.
    """
    from .bundle import GenericDataBundle

    directory = Path(directory)
    manifest = ArtifactManifest.read(directory)
    products = _load_products(manifest, directory)
    adapter = _BUNDLE_ADAPTERS.get(manifest.bundle.adapter_id)
    if adapter is None:
        # An unregistered adapter still restores as the generic bundle; the parent
        # chain is manifest truth either way.
        return GenericDataBundle(
            products,
            manifest.bundle,
            provenance=manifest.provenance,
            metadata={"artifact_id": manifest.artifact_id},
            parents=manifest.parents,
        )
    return adapter.build(manifest, products)


# -- attachments ----------------------------------------------------------------

#: Provenance key under which artifact attachments are declared.
ATTACHMENTS_PROVENANCE_KEY = "attachments"


class _AttachmentDescriptor(NamedTuple):
    """One validated attachment declaration with its resolved on-disk path."""

    name: str
    path: Path
    media_type: str


def _attachment_descriptors(directory: Path) -> list[_AttachmentDescriptor]:
    """Parse and validate the manifest's attachment declarations.

    This is the disk boundary for attachment metadata: a malformed
    declaration (not a list, non-mapping entries, missing/empty fields),
    duplicate names, invalid paths and missing files all fail fast as
    :class:`ArtifactCorruptError` instead of being silently skipped.
    """
    manifest = ArtifactManifest.read(directory)
    raw = manifest.provenance.get(ATTACHMENTS_PROVENANCE_KEY)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ArtifactCorruptError(
            f"artifact at {directory} declares invalid attachments: "
            f"expected a list, got {type(raw).__name__}"
        )
    descriptors: list[_AttachmentDescriptor] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise ArtifactCorruptError(
                f"artifact at {directory} declares an invalid attachment entry: "
                f"expected a mapping, got {entry!r}"
            )
        fields: dict[str, str] = {}
        for field in ("name", "path", "media_type"):
            value = entry.get(field)
            if not isinstance(value, str) or not value:
                raise ArtifactCorruptError(
                    f"artifact at {directory} declares an attachment with an "
                    f"invalid {field}: {value!r}"
                )
            fields[field] = value
        name = fields["name"]
        if name in seen:
            raise ArtifactCorruptError(
                f"artifact at {directory} declares duplicate attachment {name!r}"
            )
        seen.add(name)
        try:
            path = resolve_artifact_path(directory, fields["path"])
        except ValueError as exc:
            raise ArtifactCorruptError(
                f"attachment {name!r} declares an invalid path: {exc}"
            ) from exc
        if not path.is_file():
            raise ArtifactCorruptError(
                f"attachment {name!r} file is missing: {fields['path']!r}"
            )
        descriptors.append(_AttachmentDescriptor(name, path, fields["media_type"]))
    return descriptors


def read_artifact_attachment(directory: Path | str, name: str) -> Any:
    """Read one manifest-declared attachment of the artifact at ``directory``.

    Attachments are auxiliary files that do not fit a typed product (ragged
    per-point analysis records, configuration snapshots, ...). They are
    declared in the manifest's free-form provenance under ``"attachments"``
    as ``{"name", "path", "media_type"}`` entries. Only declared files are
    readable through this interface, and their paths go through the same
    artifact-relative validation as payload files, so a declared attachment
    can never escape the artifact root.

    ``application/json`` attachments are returned parsed; every other media
    type is returned as raw ``bytes``. Unknown names raise
    :class:`ArtifactNotFoundError`; malformed declarations, missing files
    and invalid JSON raise :class:`ArtifactCorruptError`.
    """
    directory = Path(directory)
    for descriptor in _attachment_descriptors(directory):
        if descriptor.name == name:
            data = descriptor.path.read_bytes()
            if descriptor.media_type == "application/json":
                try:
                    return json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ArtifactCorruptError(
                        f"attachment {name!r} is not valid JSON: {exc}"
                    ) from exc
            return data
    raise ArtifactNotFoundError(
        f"artifact at {directory} declares no attachment {name!r}"
    )


class ArtifactAttachmentInfo(NamedTuple):
    """Metadata-only summary of one manifest-declared attachment."""

    name: str
    media_type: str
    size: int


def list_artifact_attachments(directory: Path | str) -> list[ArtifactAttachmentInfo]:
    """List the declared attachments of the artifact at ``directory``.

    Metadata only: names, media types and byte sizes (via ``stat``), without
    reading attachment contents. Malformed declarations, duplicate names,
    invalid paths and missing files raise :class:`ArtifactCorruptError`,
    matching :func:`read_artifact_attachment`.
    """
    directory = Path(directory)
    return [
        ArtifactAttachmentInfo(
            name=descriptor.name,
            media_type=descriptor.media_type,
            size=descriptor.path.stat().st_size,
        )
        for descriptor in _attachment_descriptors(directory)
    ]
