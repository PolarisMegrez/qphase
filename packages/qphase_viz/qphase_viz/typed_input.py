"""Typed bundle selection and materialization helpers for plotters."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from qphase.core.dataset import DatasetResultProtocol
from qphase.data import DataKind, Dataset


class ProductNotFoundError(ValueError):
    """Raised when no typed product satisfies a plotter requirement."""


def bundle_products(data: Any) -> tuple[DatasetResultProtocol, dict[str, Dataset]]:
    """Validate the visualization input and return its typed products."""
    if not isinstance(data, DatasetResultProtocol):
        raise TypeError("visualizers require a typed DatasetResultProtocol input")
    products = getattr(data, "products", None)
    if not isinstance(products, Mapping) or not all(
        isinstance(product, Dataset) for product in products.values()
    ):
        raise TypeError("visualization input must expose named typed Dataset products")
    return data, dict(products)


def select_product(
    data: Any,
    *,
    role: str | None = None,
    kind: DataKind | None = None,
    quantity: str | None = None,
    quantity_field: str | None = None,
    fields: tuple[str, ...] = (),
) -> Dataset:
    """Select one product by stable role, then by typed schema facets.

    ``quantity`` matches a quantity declared on *any* variable. ``quantity_field``
    pins that quantity to one named variable instead, so a product that happens
    to declare the quantity on a sibling variable cannot satisfy the request.
    """
    bundle, products = bundle_products(data)
    descriptor = getattr(bundle, "bundle_descriptor", None)
    roles = getattr(descriptor, "product_roles", {})
    if role is not None and isinstance(roles, Mapping):
        name = roles.get(role)
        if isinstance(name, str):
            product = products.get(name)
            if product is None:
                raise ValueError(
                    f"bundle role {role!r} references missing product {name!r}"
                )
            if _matches(
                product,
                kind=kind,
                quantity=quantity,
                quantity_field=quantity_field,
                fields=fields,
            ):
                return product
            raise TypeError(f"bundle role {role!r} does not satisfy plot requirements")

    matches = [
        product
        for product in products.values()
        if _matches(
            product,
            kind=kind,
            quantity=quantity,
            quantity_field=quantity_field,
            fields=fields,
        )
    ]
    if not matches:
        raise ProductNotFoundError(
            "no typed product matches the requested role or schema among "
            f"{sorted(products)}"
        )
    if len(matches) != 1:
        raise ValueError(
            "typed product selection requires exactly one match; "
            f"found {len(matches)} among {sorted(products)}"
        )
    return matches[0]


def trajectory_array(product: Dataset) -> np.ndarray:
    """Materialize trajectory amplitudes as ``(scan, trajectory, time, channel)``."""
    variable = next(
        variable for variable in product.variables if variable.name == "alpha"
    )
    dims = tuple(variable.dims)
    expected = ("scan", "trajectory", "time", "channel")
    required = expected if "scan" in dims else expected[1:]
    if set(dims) != set(required) or len(dims) != len(required):
        raise ValueError(
            "trajectory alpha requires trajectory, time, channel "
            "and optional scan dimensions"
        )
    values = np.asarray(product.handle("alpha").materialize())
    values = np.transpose(values, tuple(dims.index(dim) for dim in required))
    return values if "scan" in dims else values[None, ...]


def require_single_scan_point(data: Any, product: Dataset) -> None:
    """Reject implicit aggregation across multiple scan points."""
    bundle, _ = bundle_products(data)
    bundle_points = math.prod(bundle.shape) if bundle.shape else 1
    product_points = 1
    if "scan" in {axis.name for axis in product.axes}:
        scan_size = product.axis("scan").size
        if scan_size is None:
            raise ValueError("visualization product has an open scan axis")
        product_points = int(scan_size)
    if max(bundle_points, product_points) > 1:
        raise ValueError(
            "this visualizer requires one scan point; use input.mode: map, "
            "input.select, or bundle.point_view(...) for a multi-point scan"
        )


def time_values(product: Dataset) -> np.ndarray:
    """Return physical time coordinates; never infer missing sample spacing."""
    axis = product.axis("time")
    if axis.size is None:
        raise ValueError("trajectory time axis must be closed")
    if axis.coordinate == "regular":
        if (
            axis.start is None
            or axis.step is None
            or not np.isfinite(axis.step)
            or axis.step == 0
        ):
            raise ValueError("trajectory time axis requires physical start and step")
        values = axis.start + axis.step * np.arange(axis.size)
    else:
        coordinates = [
            coordinate
            for coordinate in product.coordinates()
            if coordinate.dims == ("time",) and coordinate.role == "dimension"
        ]
        if len(coordinates) != 1:
            raise ValueError(
                "trajectory time axis requires one explicit physical coordinate"
            )
        values = np.asarray(product.coordinate(coordinates[0].name), dtype=float)
    if values.shape != (axis.size,) or not np.all(np.isfinite(values)):
        raise ValueError(
            "trajectory time coordinates must be finite and match the time axis"
        )
    return values


def scan_values(data: Any, product: Dataset, parameter: str) -> np.ndarray:
    """Resolve one explicit scan-parameter coordinate."""
    for name in (parameter, f"parameter.{parameter}"):
        try:
            return np.asarray(product.coordinate(name), dtype=float).reshape(-1)
        except KeyError:
            pass
    variable = f"parameter.{parameter}"
    if variable in {item.name for item in product.variables}:
        values = product.handle(variable).materialize()
        return np.asarray(values, dtype=float).reshape(-1)
    bundle, _ = bundle_products(data)
    if parameter in bundle.axes:
        return np.asarray(bundle.axes[parameter], dtype=float).reshape(-1)
    raise ValueError(f"bundle has no scan coordinate {parameter!r}")


def _matches(
    product: Dataset,
    *,
    kind: DataKind | None,
    quantity: str | None,
    quantity_field: str | None,
    fields: tuple[str, ...],
) -> bool:
    if kind is not None and product.kind is not kind:
        return False
    variables = {variable.name: variable for variable in product.variables}
    if not set(fields) <= set(variables):
        return False
    if quantity is None:
        return True
    if quantity_field is not None:
        variable = variables.get(quantity_field)
        return variable is not None and variable.quantity == quantity
    return any(variable.quantity == quantity for variable in variables.values())
