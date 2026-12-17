"""qphase: Typed Data Product Contracts
---------------------------------------------------------
Frozen contracts (schema ``qphase.product/1``) for typed data products:
the three public data kinds, the product schema language, runtime handles and
leases, durable artifact references and the product graph.

Public API
----------
kinds
    Data kinds and spectral quantities.
schema
    Axis/variable/uncertainty/product schema models.
product
    The data product protocol.
handles
    Runtime handle and lease protocols.
runtime
    Concrete runtime handles, leases and backing containers.
datasets
    Typed dataset containers for the three data kinds.
artifact
    Artifact references and materializers.
resolver
    Artifact location resolution contracts.
bundle
    The resource-independent generic data bundle.
store
    Artifact manifest v4 and the storage adapter contract.
npz
    NPZ 3.x storage adapter with lazy sharded handles.
incremental
    Incremental write protocols, capabilities and the in-memory test double.
graph
    Typed product dependency graphs.
"""

from .artifact import ArtifactRef, DataMaterializerProtocol
from .bundle import GenericDataBundle
from .composition import concat_datasets, stack_datasets
from .datasets import (
    Dataset,
    SpectralDataset,
    StatisticsDataset,
    TimeSeriesDataset,
)
from .errors import (
    ArtifactAdapterError,
    ArtifactAmbiguousError,
    ArtifactCorruptError,
    ArtifactError,
    ArtifactNotFoundError,
    ArtifactUnsupportedError,
    IncrementalWriteBudgetError,
    IncrementalWriteContractError,
    IncrementalWriteError,
    IncrementalWriteUnsupportedError,
)
from .graph import (
    ExternalInputBinding,
    GraphEdge,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
    requirement_matches,
)
from .handles import CopyPolicy, DataHandleProtocol, DataLeaseProtocol, LeaseScope
from .incremental import (
    INCREMENTAL_PROTOCOL_VERSION,
    AxisExtent,
    IncrementalLayout,
    IncrementalStorage,
    IncrementalWriteCapabilities,
    IncrementalWriter,
    MemoryIncrementalStorage,
    MemoryIncrementalWriter,
    PendingIncrementalProduct,
    WriteBudget,
    WriteCompletion,
    WriteSelection,
    incremental_capabilities,
    open_incremental_writer,
    require_incremental_capability,
    resolve_closed_schema,
)
from .kinds import DataKind, SpectralQuantity
from .product import (
    DataBacking,
    DataProduct,
    RuntimeProductBacking,
    validate_backing,
)
from .resolver import (
    ArtifactResolverProtocol,
    DirectoryArtifactResolver,
    ProjectArtifactResolver,
    default_artifact_resolver,
    register_artifact_location,
)
from .runtime import (
    BackendArrayHandle,
    DataLease,
    DictProductBacking,
    HostArrayHandle,
    ReadOnlyArrayView,
)
from .schema import (
    PRODUCT_SCHEMA_VERSION,
    AxisRole,
    AxisSchema,
    CoordinateSchema,
    ProductSchema,
    SamplingBasisSchema,
    SpectralAttributes,
    UncertaintySchema,
    VariableConstraints,
    VariableSchema,
)
from .store import (
    ARTIFACT_SCHEMA_VERSION,
    ArtifactAttachmentInfo,
    ArtifactManifest,
    BundleAdapterProtocol,
    BundleDescriptor,
    ProductEntry,
    ProductStorage,
    StorageAdapterProtocol,
    StorageVariableSummary,
    list_artifact_attachments,
    load_bundle,
    load_products,
    read_artifact_attachment,
    register_adapter,
    register_bundle_adapter,
    save_products,
    storage_adapter,
    storage_adapter_available,
    storage_referenced_files,
)

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "INCREMENTAL_PROTOCOL_VERSION",
    "PRODUCT_SCHEMA_VERSION",
    "ArtifactAdapterError",
    "ArtifactAmbiguousError",
    "ArtifactAttachmentInfo",
    "ArtifactCorruptError",
    "ArtifactError",
    "ArtifactManifest",
    "ArtifactNotFoundError",
    "ArtifactRef",
    "ArtifactResolverProtocol",
    "ArtifactUnsupportedError",
    "AxisExtent",
    "AxisRole",
    "AxisSchema",
    "BackendArrayHandle",
    "BundleAdapterProtocol",
    "BundleDescriptor",
    "CoordinateSchema",
    "CopyPolicy",
    "DataBacking",
    "DataHandleProtocol",
    "DataKind",
    "DataLease",
    "DataLeaseProtocol",
    "DataMaterializerProtocol",
    "DataProduct",
    "Dataset",
    "DictProductBacking",
    "DirectoryArtifactResolver",
    "ExternalInputBinding",
    "GenericDataBundle",
    "GraphEdge",
    "HostArrayHandle",
    "IncrementalLayout",
    "IncrementalStorage",
    "IncrementalWriteBudgetError",
    "IncrementalWriteCapabilities",
    "IncrementalWriteContractError",
    "IncrementalWriteError",
    "IncrementalWriteUnsupportedError",
    "IncrementalWriter",
    "LeaseScope",
    "MemoryIncrementalStorage",
    "MemoryIncrementalWriter",
    "PendingIncrementalProduct",
    "ProductDeclaration",
    "ProductEntry",
    "ProductGraph",
    "ProductNode",
    "ProductRequirement",
    "ProductSchema",
    "ProductStorage",
    "ProjectArtifactResolver",
    "ReadOnlyArrayView",
    "RuntimeProductBacking",
    "SamplingBasisSchema",
    "SpectralAttributes",
    "SpectralDataset",
    "SpectralQuantity",
    "StatisticsDataset",
    "StorageAdapterProtocol",
    "StorageVariableSummary",
    "TimeSeriesDataset",
    "UncertaintySchema",
    "VariableConstraints",
    "VariableSchema",
    "WriteBudget",
    "WriteCompletion",
    "WriteSelection",
    "default_artifact_resolver",
    "incremental_capabilities",
    "open_incremental_writer",
    "require_incremental_capability",
    "resolve_closed_schema",
    "storage_adapter",
    "list_artifact_attachments",
    "load_bundle",
    "load_products",
    "read_artifact_attachment",
    "register_adapter",
    "register_artifact_location",
    "register_bundle_adapter",
    "requirement_matches",
    "save_products",
    "storage_adapter_available",
    "storage_referenced_files",
    "validate_backing",
    "concat_datasets",
    "stack_datasets",
]
