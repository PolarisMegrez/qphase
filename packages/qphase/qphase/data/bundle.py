"""qphase: Generic Data Bundle
---------------------------------------------------------
The generic bundle is the resource-independent restore result of the current
artifact: a named product collection plus the persisted
:class:`~qphase.data.store.BundleDescriptor`. Core can always restore it,
even when the resource package that produced the artifact is not installed;
resource packages register bundle adapters to restore concrete bundles
(e.g. ``SDEDataBundle``) instead.

The bundle implements the core ``ResultProtocol``/``DatasetResultProtocol``
surface so restored artifacts plug into scheduler input plumbing
(``input.mode=dataset``/``map``) without the producing engine.

Public API
----------
GenericDataBundle
    Resource-independent bundle of typed datasets with a descriptor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..core.dataset import DatasetSaveReport
from .datasets import Dataset
from .schema import AxisRole
from .store import ARTIFACT_SCHEMA_VERSION, BundleDescriptor, save_products

__all__ = [
    "GenericDataBundle",
]


class GenericDataBundle:
    """Product collection restored from the current artifact (generic bundle).

    ``axes``/``shape``/``point_view`` describe the parameter (scan) axes of
    the anchor product — the first product declaring parameter axes. Axis
    values come from parameter coordinate variables when present, else from
    the integer index range.
    """

    schema_version = "generic.dataset_bundle/1"

    def __init__(
        self,
        products: Mapping[str, Dataset],
        descriptor: BundleDescriptor,
        *,
        provenance: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        parents: Sequence[str] = (),
    ) -> None:
        self._products = dict(products)
        self._descriptor = descriptor
        self._provenance = dict(provenance or {})
        self._metadata = dict(metadata or {})
        declared = self._provenance.get("artifact_id")
        published = self._metadata.get("artifact_id")
        if declared is not None and published is not None and declared != published:
            raise ValueError(
                "provenance artifact_id conflicts with published artifact_id"
            )
        #: Artifact ids this bundle was derived from; persisted as manifest parents.
        self._parents = tuple(str(value) for value in parents)

    # -- bundle surface ---------------------------------------------------

    @property
    def products(self) -> dict[str, Dataset]:
        """The restored products by name."""
        return dict(self._products)

    @property
    def bundle_descriptor(self) -> BundleDescriptor:
        """The persisted bundle descriptor."""
        return self._descriptor

    @property
    def provenance(self) -> dict[str, Any]:
        """The artifact provenance mapping."""
        return dict(self._provenance)

    @property
    def parents(self) -> tuple[str, ...]:
        """Artifact ids this bundle is derived from (the manifest parent chain)."""
        return self._parents

    def require(self, name: str) -> Dataset:
        """Return one product, raising ``KeyError`` when absent."""
        try:
            return self._products[name]
        except KeyError:
            raise KeyError(
                f"bundle has no product {name!r}; available: {sorted(self._products)}"
            ) from None

    # -- ResultProtocol -----------------------------------------------------

    @property
    def data(self) -> dict[str, Dataset]:
        """Product mapping (ResultProtocol ``data`` access)."""
        return dict(self._products)

    @property
    def metadata(self) -> dict[str, Any]:
        """Bundle metadata (artifact id, bundle type)."""
        return {
            "bundle_type": self._descriptor.type_id,
            **self._metadata,
        }

    @property
    def label(self) -> Any:
        """Return the optional result label from bundle metadata."""
        return self._metadata.get("label")

    @label.setter
    def label(self, value: Any) -> None:
        """Set the optional result label in bundle metadata."""
        self._metadata["label"] = value

    def declared_artifact_id(self) -> str | None:
        """Return the published manifest id, else the declared in-memory id.

        A bundle that was restored from an artifact carries the id the manifest
        published; a bundle an engine built in memory carries the id it will be
        published under, so its evidence can cite the artifact that will hold
        it. Re-persisting either must keep that id instead of minting a new one.
        """
        declared = self._metadata.get(
            "artifact_id", self._provenance.get("artifact_id")
        )
        return None if declared is None else str(declared)

    def _validate_publication(self) -> None:
        if "point_index" in self._metadata and self._descriptor.descriptor:
            raise ValueError(
                "cannot publish a derived point with an opaque bundle descriptor"
            )

    def save(self, path: str | Path) -> None:
        """Re-persist the products with the same bundle descriptor."""
        self._validate_publication()
        save_products(
            Path(path),
            self._products,
            provenance=self._provenance,
            artifact_id=self.declared_artifact_id(),
            parents=self._parents,
            bundle=self._descriptor,
        )

    # -- DatasetResultProtocol ----------------------------------------------

    def _anchor(self) -> Dataset | None:
        for product in self._products.values():
            if any(axis.role == AxisRole.PARAMETER for axis in product.axes):
                return product
        return None

    @property
    def axes(self) -> Mapping[str, Any]:
        """Parameter axis values of the anchor product."""
        anchor = self._anchor()
        if anchor is None:
            return {}
        coordinates = {
            coordinate.dims[0]: coordinate
            for coordinate in anchor.coordinates()
            if coordinate.role == "parameter" and len(coordinate.dims) == 1
        }
        values: dict[str, Any] = {}
        for axis in anchor.axes:
            if axis.role != AxisRole.PARAMETER:
                continue
            coordinate = coordinates.get(axis.name)
            if coordinate is not None:
                values[axis.name] = anchor.coordinate(coordinate.name)
            else:
                values[axis.name] = np.arange(axis.size or 0)
        return values

    @property
    def shape(self) -> tuple[int, ...]:
        """Scan shape over the anchor product's parameter axes."""
        anchor = self._anchor()
        if anchor is None:
            return ()
        return tuple(
            axis.size or 0 for axis in anchor.axes if axis.role == AxisRole.PARAMETER
        )

    def point_view(self, index: tuple[int, ...]) -> GenericDataBundle:
        """View the bundle at one scan point of the parameter grid."""
        anchor = self._anchor()
        selection: dict[str, int] = {}
        if anchor is not None:
            parameter_axes = [
                axis.name for axis in anchor.axes if axis.role == AxisRole.PARAMETER
            ]
            selection = dict(zip(parameter_axes, index, strict=True))
            anchor_axes = [
                axis for axis in anchor.axes if axis.role == AxisRole.PARAMETER
            ]
            anchor_coordinates = [
                c for c in anchor.coordinates() if c.role == "parameter"
            ]
            for name, product in self._products.items():
                if product is anchor:
                    continue
                axes = [
                    axis for axis in product.axes if axis.role == AxisRole.PARAMETER
                ]
                if not axes:
                    continue
                coordinates = [
                    c for c in product.coordinates() if c.role == "parameter"
                ]
                if (
                    axes != anchor_axes
                    or coordinates != anchor_coordinates
                    or any(
                        not np.array_equal(
                            anchor.coordinate(c.name), product.coordinate(c.name)
                        )
                        for c in anchor_coordinates
                    )
                ):
                    raise ValueError(
                        f"product {name!r} does not share the bundle parameter grid"
                    )
        views = {
            name: (
                product.point_view(**selection)
                if selection
                and all(axis in {a.name for a in product.axes} for axis in selection)
                else product
            )
            for name, product in self._products.items()
        }
        if not selection:
            return self
        source_id = self._metadata.get("artifact_id")
        provenance = {
            key: value
            for key, value in self._provenance.items()
            if key not in {"artifact_id", "product_sources"}
        }
        provenance["selection"] = {
            "indices": selection,
            "source_artifact_id": source_id,
            "source": "artifact" if source_id else "runtime",
        }
        return GenericDataBundle(
            views,
            self._descriptor,
            provenance=provenance,
            metadata={
                key: value
                for key, value in {
                    **self._metadata,
                    "point_index": tuple(index),
                }.items()
                if key != "artifact_id"
            },
            parents=(source_id,) if source_id else self._parents,
        )

    def save_dataset(
        self,
        path: str | Path,
        *,
        layout: str,
        shard_target_bytes: int,
    ) -> DatasetSaveReport:
        """Persist through the current manifest pipeline (DatasetResultProtocol)."""
        self._validate_publication()
        root = Path(path)
        resolved = "single" if layout == "single" else "sharded"
        manifest = save_products(
            root,
            self._products,
            provenance=self._provenance,
            artifact_id=self.declared_artifact_id(),
            parents=self._parents,
            shard_target_bytes=shard_target_bytes,
            bundle=self._descriptor,
            layout=resolved,
        )
        files = tuple(sorted(item for item in root.rglob("*") if item.is_file()))
        return DatasetSaveReport(
            resolved,
            files,
            loader="+".join(
                sorted({entry.storage.adapter for entry in manifest.products})
            ),
            schema_version=ARTIFACT_SCHEMA_VERSION,
        )
