"""qphase: Incremental Write Contracts
---------------------------------------------------------
Protocols, value types and the explicit capability query of incrementally
written products. A long-running producer declares a write layout first, writes
slices of the product at *global* axis positions while it runs, and finalizes
once. ``finalize`` returns the pending product; the single formal publication is
the Job's own save call (:meth:`qphase.data.store.save_products` through
:class:`qphase.core.artifacts.ArtifactStore`). A writer never writes files,
manifests or artifact directories itself.

Contract summary
----------------
- **Declare first.** ``open_writer(product_name, schema, layout, budget)`` fixes
  the product schema and the global index extent of every axis.
- **Write by global selection.** Every ``write(selection, view)`` call names a
  global ``[start, stop)`` interval for *every* declared axis and supplies the
  payload of each variable it touches, shaped to the selection over that
  variable's dims, with the schema dtype. Re-writing an already-written index
  range is rejected; ``finalize`` rejects a variable with any unwritten index.
- **Close at finalize.** ``finalize`` validates shape, dtype, coverage and the
  final closed schema (every axis size known, regular coordinates with a finite
  non-zero step) before returning the pending product. It succeeds exactly once
  per writer; the caller publishes that one product.
- **Borrowed buffers.** The ``view`` mapping passed to ``write`` borrows the
  caller's buffers: they are only guaranteed valid for the duration of the call.
  A *synchronous* writer must finish reading or take an independent copy before
  ``write`` returns (it returns ``None``); the caller may then overwrite or
  release the source buffer. A future *asynchronous* writer must instead return
  a :class:`WriteCompletion`; the caller must not touch the borrowed view before
  ``wait()`` returns and must ``release()`` it when it stops waiting. Buffers
  count against the writer's :class:`WriteBudget`, which is part of the job's
  device and host budget.
- **No abandoned product is published.** ``abort`` releases the writer's
  buffers, invalidates a pending product that ``finalize`` already handed out,
  and leaves nothing for the Job to publish.
- **Capabilities are explicit.** ``capabilities()`` (or
  :func:`incremental_capabilities`) states whether a provider can write
  incrementally at all, whether that support is production ready, whether
  write positions can be checkpointed and resumed, and why not. Availability is
  never inferred from the presence of a writer class.

The NPZ 3.x adapter reports ``incremental_write=False``: it persists one
finished product as chunk files and cannot append samples while a job runs (see
:meth:`qphase.data.npz.NpzStorageAdapter.incremental_capabilities`).
:class:`MemoryIncrementalStorage` is an in-memory **test double** for the
contract — it materializes the whole declared product in host memory, is never
registered as a storage adapter and always reports ``production_ready=False``.

Public API
----------
AxisExtent
    Global index extent of one product axis.
IncrementalLayout
    Declared axis extents plus the axis whose positions successive writes advance.
WriteSelection
    Global index-interval selection of one write call.
WriteBudget
    Byte budget of one writer (host and device).
WriteCompletion
    Completion/lease of an asynchronous write (V1 implements only synchronous writers).
PendingIncrementalProduct
    Finished product awaiting the single formal publication.
IncrementalWriter, IncrementalStorage
    The incremental write protocols.
IncrementalWriteCapabilities
    Explicit capability record returned by a provider.
incremental_capabilities, require_incremental_capability, open_incremental_writer
    Capability query and capability-gated writer opening.
resolve_closed_schema
    Validate a declared layout against a product schema and close its axis sizes.
MemoryIncrementalStorage, MemoryIncrementalWriter
    In-memory test double (never production).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .datasets import Dataset
from .errors import (
    IncrementalWriteBudgetError,
    IncrementalWriteContractError,
    IncrementalWriteUnsupportedError,
)
from .schema import ProductSchema, VariableSchema

__all__ = [
    "INCREMENTAL_PROTOCOL_VERSION",
    "AxisExtent",
    "IncrementalLayout",
    "IncrementalStorage",
    "IncrementalWriteCapabilities",
    "IncrementalWriter",
    "MemoryIncrementalStorage",
    "MemoryIncrementalWriter",
    "PendingIncrementalProduct",
    "WriteBudget",
    "WriteCompletion",
    "WriteSelection",
    "incremental_capabilities",
    "open_incremental_writer",
    "require_incremental_capability",
    "resolve_closed_schema",
]

#: Protocol revision recorded in the report and by adapters that embed it.
INCREMENTAL_PROTOCOL_VERSION: str = "qphase.incremental/1"


@dataclass(frozen=True)
class AxisExtent:
    """Global index extent of one product axis.

    ``[start, stop)`` is expressed in the product's global *index* space (not
    the physical coordinate value): the array index of a global position ``i``
    is ``i - start``. An extent is non-empty (``stop > start``).
    """

    name: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        """Validate the extent name and interval."""
        if not self.name:
            raise ValueError("axis extent requires an axis name")
        if self.start < 0:
            raise ValueError(
                f"axis {self.name!r}: extent start {self.start} is negative"
            )
        if self.stop <= self.start:
            raise ValueError(
                f"axis {self.name!r}: extent [{self.start}, {self.stop}) is empty "
                "or reversed"
            )

    @property
    def size(self) -> int:
        """Number of global positions covered by this extent."""
        return self.stop - self.start


@dataclass(frozen=True)
class IncrementalLayout:
    """Declared write layout of one incrementally written product.

    ``extents`` must name exactly the axes of the product schema, and
    ``write_axis`` must be one of them: it is the axis whose global positions
    successive ``write`` calls are expected to advance. The layout is declared
    before the first write and never changes afterwards.
    """

    extents: tuple[AxisExtent, ...]
    write_axis: str

    def __post_init__(self) -> None:
        """Validate extents and the write axis."""
        names = [extent.name for extent in self.extents]
        if len(set(names)) != len(names):
            raise ValueError(f"layout repeats an axis extent: {names!r}")
        if not names:
            raise ValueError("incremental layout must declare at least one axis")
        if self.write_axis not in names:
            raise ValueError(
                f"write axis {self.write_axis!r} is not among the declared axes "
                f"{sorted(names)}"
            )

    def extent(self, axis: str) -> AxisExtent:
        """Return the declared extent of one axis."""
        for extent in self.extents:
            if extent.name == axis:
                return extent
        raise KeyError(f"axis {axis!r} is not declared by the layout")

    def extent_map(self) -> dict[str, AxisExtent]:
        """Return a name→extent mapping of the declared axes."""
        return {extent.name: extent for extent in self.extents}


def resolve_closed_schema(
    schema: ProductSchema, layout: IncrementalLayout
) -> ProductSchema:
    """Validate a declared layout against a schema and close the axis sizes.

    Every schema axis must have exactly one declared extent; a size the schema
    already states must agree with the extent length. Axes whose size is still
    open (``None``) receive the extent length. The returned schema is *closed*
    only when every regular coordinate also states a finite non-zero step
    (``ProductSchema.is_closed``).
    """
    extents = layout.extent_map()
    schema_axes = {axis.name: axis for axis in schema.axes}
    missing = sorted(set(schema_axes) - set(extents))
    extra = sorted(set(extents) - set(schema_axes))
    if missing or extra:
        raise IncrementalWriteContractError(
            "declared layout must cover exactly the product schema axes: "
            f"missing {missing}, undeclared {extra}"
        )
    if layout.write_axis not in schema_axes:
        raise IncrementalWriteContractError(
            f"write axis {layout.write_axis!r} is not a schema axis "
            f"(axes: {sorted(schema_axes)})"
        )
    closed_axes = []
    for axis in schema.axes:
        extent = extents[axis.name]
        if axis.size is None:
            closed_axes.append(axis.model_copy(update={"size": extent.size}))
        elif axis.size != extent.size:
            raise IncrementalWriteContractError(
                f"axis {axis.name!r} declares size {axis.size} but the layout "
                f"extent [{extent.start}, {extent.stop}) has {extent.size} positions"
            )
        else:
            closed_axes.append(axis)
    return schema.model_copy(update={"axes": closed_axes})


@dataclass(frozen=True)
class WriteSelection:
    """Global index-interval selection of one ``write`` call.

    ``ranges`` maps every declared axis name to a non-empty global
    ``(start, stop)`` interval. The interval uses the same global index space as
    :class:`AxisExtent`; a variable payload supplied with the selection must
    have, along each of its dims, the interval length of that dim's axis.
    """

    ranges: Mapping[str, tuple[int, int]]

    def __post_init__(self) -> None:
        """Validate and freeze the per-axis intervals."""
        frozen: dict[str, tuple[int, int]] = {}
        for axis, interval in self.ranges.items():
            if not isinstance(axis, str) or not axis:
                raise ValueError(f"write selection axis name {axis!r} is invalid")
            try:
                start, stop = interval
            except (TypeError, ValueError):
                raise ValueError(
                    f"write selection for axis {axis!r} must be a (start, stop) "
                    f"pair, got {interval!r}"
                ) from None
            if start < 0 or stop <= start:
                raise ValueError(
                    f"write selection for axis {axis!r} must satisfy "
                    f"0 <= start < stop, got ({start}, {stop})"
                )
            frozen[str(axis)] = (int(start), int(stop))
        if not frozen:
            raise ValueError("write selection must name at least one axis")
        object.__setattr__(self, "ranges", MappingProxyType(frozen))

    @property
    def axes(self) -> tuple[str, ...]:
        """Declared axis names of this selection."""
        return tuple(self.ranges)

    def interval(self, axis: str) -> tuple[int, int]:
        """Return the global ``(start, stop)`` interval of one axis."""
        try:
            return self.ranges[axis]
        except KeyError:
            raise KeyError(f"write selection does not name axis {axis!r}") from None

    def lengths(self, dims: tuple[str, ...]) -> tuple[int, ...]:
        """Return the expected payload shape over a variable's dims."""
        return tuple(self.interval(dim)[1] - self.interval(dim)[0] for dim in dims)


@dataclass(frozen=True)
class WriteBudget:
    """Byte budget of one incremental writer.

    ``host_bytes`` bounds host memory (pending payload copies, staging, queues)
    and ``device_bytes`` bounds device memory; ``None`` means unbounded and is
    only acceptable for an in-memory test double. The budget is part of the job
    budget: a writer must never hold more than the caller granted.
    """

    host_bytes: int | None = None
    device_bytes: int | None = None

    def __post_init__(self) -> None:
        """Reject negative budgets."""
        for name in ("host_bytes", "device_bytes"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")


@runtime_checkable
class WriteCompletion(Protocol):
    """Completion/lease of one asynchronous write.

    Only asynchronous writers return this; a synchronous writer returns ``None``
    from ``write``, which means the borrowed view was fully consumed or copied
    before the call returned. While a completion is outstanding the caller must
    not overwrite or release the borrowed buffers.
    """

    def wait(self) -> None:
        """Block until the writer no longer reads the borrowed view."""
        ...

    def release(self) -> None:
        """Release the lease without waiting; idempotent."""
        ...


class _PendingLease:
    """Mutable invalidation flag shared by a pending product and its writer."""

    __slots__ = ("released",)

    def __init__(self) -> None:
        self.released = False


class _PendingValues(Mapping[str, Any]):
    """Mapping proxy of a pending product's payloads guarded by its lease."""

    def __init__(self, values: Mapping[str, Any], lease: _PendingLease) -> None:
        self._values = values
        self._lease = lease

    def _check(self) -> None:
        if self._lease.released:
            raise IncrementalWriteContractError(
                "the pending product was invalidated by abort() on its writer; "
                "it must not be published"
            )

    def __getitem__(self, key: str) -> Any:
        self._check()
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        self._check()
        return iter(self._values)

    def __len__(self) -> int:
        self._check()
        return len(self._values)


@dataclass(frozen=True)
class PendingIncrementalProduct:
    """Finished product handed over by ``finalize`` for its single publication.

    The product owns immutable copies of its payloads; its schema is the closed
    product schema. Publication is the Job's own save call — ``to_dataset``
    builds the typed dataset that the existing artifact pipeline persists, so no
    writer ever writes files or manifests itself. ``abort`` on the producing
    writer invalidates this object: reading its values then raises instead of
    publishing an abandoned product.
    """

    product_name: str
    schema: ProductSchema
    nbytes: int
    _values: Mapping[str, Any]
    _lease: _PendingLease = field(
        default_factory=_PendingLease, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate the closed schema and the payload mapping."""
        if not self.product_name:
            raise ValueError("a pending product requires a product name")
        if not self.schema.is_closed:
            raise IncrementalWriteContractError(
                f"pending product {self.product_name!r} must carry a closed schema"
            )
        expected = {variable.name for variable in self.schema.variables}
        if set(self._values) != expected:
            raise IncrementalWriteContractError(
                f"pending product {self.product_name!r} values {sorted(self._values)} "
                f"do not match the schema variables {sorted(expected)}"
            )

    @property
    def values(self) -> Mapping[str, Any]:
        """Variable name → payload mapping; raises once the product is invalidated."""
        return _PendingValues(self._values, self._lease)

    @property
    def released(self) -> bool:
        """Whether the producing writer aborted and invalidated this product."""
        return self._lease.released

    def to_dataset(
        self,
        *,
        owner: str,
        provenance: Mapping[str, Any] | None = None,
    ) -> Dataset:
        """Build the typed dataset the Job publishes through its artifact store."""
        return Dataset.from_arrays(
            self.schema,
            dict(self.values),
            owner=owner,
            provenance=provenance,
        )

    def _invalidate(self) -> None:
        self._lease.released = True


@runtime_checkable
class IncrementalWriter(Protocol):
    """Contract of one incrementally written product.

    See the module docstring for the full behaviour contract: declare the layout
    first, write by global selection, ``finalize`` once after checking shape,
    dtype, coverage and the closed schema, and ``abort`` to drop the work.
    """

    def write(
        self, selection: WriteSelection, view: Mapping[str, Any]
    ) -> WriteCompletion | None:
        """Write the payloads of one global selection.

        ``view`` borrows the caller's buffers for the duration of the call; a
        synchronous writer returns ``None`` after consuming or copying them, an
        asynchronous writer returns a :class:`WriteCompletion` lease.
        """
        ...

    def finalize(self) -> PendingIncrementalProduct:
        """Validate the finished product and return it for its single publication."""
        ...

    def abort(self) -> None:
        """Drop the unfinished product and release its resources; idempotent."""
        ...


@runtime_checkable
class IncrementalStorage(Protocol):
    """Contract of a provider that can open incremental writers."""

    def capabilities(self) -> IncrementalWriteCapabilities:
        """Report explicit incremental-write capabilities of this provider."""
        ...

    def open_writer(
        self,
        product_name: str,
        schema: ProductSchema,
        layout: IncrementalLayout,
        budget: WriteBudget | None = None,
    ) -> IncrementalWriter:
        """Declare a product layout and open one incremental writer."""
        ...


@dataclass(frozen=True)
class IncrementalWriteCapabilities:
    """Explicit incremental-write capability record of one provider.

    ``incremental_write`` states whether the provider can accept samples while a
    job runs at all; ``production_ready`` whether that support is usable outside
    tests (the in-memory double is not); ``resume_positions`` whether write
    positions can be checkpointed and resumed after a restart. ``reason`` always
    explains a missing capability.
    """

    provider_id: str
    incremental_write: bool
    production_ready: bool
    resume_positions: bool = False
    max_open_writers: int | None = None
    max_pending_bytes: int | None = None
    reason: str = ""

    @property
    def available(self) -> bool:
        """Whether production code may rely on incremental writing."""
        return self.incremental_write and self.production_ready


def incremental_capabilities(provider: Any) -> IncrementalWriteCapabilities:
    """Query the incremental-write capability of a provider.

    ``provider`` is a storage adapter object or a registered storage adapter id.
    A provider answers through ``incremental_capabilities()`` or through
    ``capabilities()`` returning an :class:`IncrementalWriteCapabilities`; a
    provider that answers neither reports no incremental writing — support is
    never inferred from a writer class being present.
    """
    if isinstance(provider, str):
        from .store import storage_adapter

        return incremental_capabilities(storage_adapter(provider))
    for attribute in ("incremental_capabilities", "capabilities"):
        query = getattr(provider, attribute, None)
        if not callable(query):
            continue
        capabilities = query()
        if isinstance(capabilities, IncrementalWriteCapabilities):
            return capabilities
    query = getattr(provider, "incremental_capabilities", None)
    if callable(query):
        raise IncrementalWriteContractError(
            f"{type(provider).__name__}.incremental_capabilities() must return "
            "IncrementalWriteCapabilities, got "
            f"{type(query()).__name__}"
        )
    provider_id = str(getattr(provider, "adapter_id", type(provider).__name__))
    return IncrementalWriteCapabilities(
        provider_id=provider_id,
        incremental_write=False,
        production_ready=False,
        reason=(
            f"{type(provider).__name__} does not declare incremental writing; "
            "only finished products can be persisted"
        ),
    )


def require_incremental_capability(
    provider: Any, *, require_production: bool = False
) -> IncrementalWriteCapabilities:
    """Return the provider's capability or raise a clear error.

    ``require_production=True`` additionally rejects test doubles that advertise
    the contract without being production ready; production call paths must use
    it so an injected double can never be published into a real artifact store.
    """
    capabilities = incremental_capabilities(provider)
    if not capabilities.incremental_write:
        raise IncrementalWriteUnsupportedError(
            f"storage provider {capabilities.provider_id!r} has no incremental "
            f"write capability: {capabilities.reason or 'not declared'}",
            hint=(
                "Persist the product once after the job finishes, or select a "
                "storage provider that advertises incremental writing."
            ),
        )
    if require_production and not capabilities.production_ready:
        raise IncrementalWriteUnsupportedError(
            f"storage provider {capabilities.provider_id!r} is not production "
            "ready for incremental writing",
            hint="Use it only in tests; production jobs require a provider whose "
            "capability report says production_ready.",
        )
    return capabilities


def open_incremental_writer(
    storage: Any,
    product_name: str,
    schema: ProductSchema,
    layout: IncrementalLayout,
    budget: WriteBudget | None = None,
    *,
    require_production: bool = False,
) -> IncrementalWriter:
    """Open an incremental writer through the explicit capability gate.

    Capability is checked before anything is allocated or opened, so a provider
    without incremental writing fails with
    :class:`~qphase.data.errors.IncrementalWriteUnsupportedError` rather than an
    attribute error or a silently materialized product.
    """
    require_incremental_capability(storage, require_production=require_production)
    opener = getattr(storage, "open_writer", None)
    if not callable(opener):
        raise IncrementalWriteUnsupportedError(
            f"storage provider {type(storage).__name__!r} advertises incremental "
            "writing but does not implement open_writer()"
        )
    writer = opener(product_name, schema, layout, budget)
    if not isinstance(writer, IncrementalWriter):
        raise IncrementalWriteContractError(
            f"{type(storage).__name__}.open_writer() must return an IncrementalWriter"
        )
    return writer


# -- in-memory test double ------------------------------------------------------


def _copy_into(
    target: np.ndarray, index: tuple[slice, ...], source: np.ndarray
) -> None:
    """Copy one validated payload slab into a writer buffer."""
    np.copyto(target[index], source)


class MemoryIncrementalStorage:
    """In-memory incremental storage used as a **test double**.

    It implements the contract faithfully for tests — global-position writes,
    overlap and hole detection, finalize validation, abort cleanup — but it
    materializes the entire declared product in host memory, tracks coverage
    with a dense boolean mask and holds payloads as independent NumPy copies.
    It is **never registered** as a storage adapter and its capability record
    always reports ``production_ready=False``.
    """

    #: Provider id reported by :meth:`capabilities`.
    PROVIDER_ID: str = "memory-test-double/1"

    def __init__(self) -> None:
        self._writers: dict[int, MemoryIncrementalWriter] = {}
        self._next_index = 0

    def capabilities(self) -> IncrementalWriteCapabilities:
        """Report the contract support of this test double (never production)."""
        return IncrementalWriteCapabilities(
            provider_id=self.PROVIDER_ID,
            incremental_write=True,
            production_ready=False,
            resume_positions=False,
            max_open_writers=None,
            max_pending_bytes=None,
            reason=(
                "in-memory test double for the incremental write contract; it "
                "holds the whole product in host memory and is never registered "
                "as a storage adapter"
            ),
        )

    def open_writer(
        self,
        product_name: str,
        schema: ProductSchema,
        layout: IncrementalLayout,
        budget: WriteBudget | None = None,
    ) -> MemoryIncrementalWriter:
        """Declare a layout and open one in-memory writer."""
        index = self._next_index
        self._next_index += 1
        writer = MemoryIncrementalWriter(
            product_name=product_name,
            schema=schema,
            layout=layout,
            budget=budget,
            on_release=lambda: self._writers.pop(index, None),
        )
        self._writers[index] = writer
        return writer

    @property
    def active_writers(self) -> int:
        """Number of writers that still hold buffers (diagnostics/tests)."""
        return len(self._writers)

    @property
    def pending_bytes(self) -> int:
        """Bytes currently held by open writers (diagnostics/tests)."""
        return sum(writer.pending_bytes for writer in self._writers.values())


class MemoryIncrementalWriter:
    """In-memory :class:`IncrementalWriter` used as a test double.

    It is a synchronous writer: ``write`` copies the payload into the writer's
    own buffers and returns ``None``, so the caller may overwrite the source
    buffer immediately. ``state`` is one of ``open``, ``finalized`` or
    ``aborted``; ``pending_bytes`` reports the payload bytes the writer holds.
    """

    def __init__(
        self,
        *,
        product_name: str,
        schema: ProductSchema,
        layout: IncrementalLayout,
        budget: WriteBudget | None,
        on_release: Any,
    ) -> None:
        if not product_name:
            raise IncrementalWriteContractError(
                "an incremental writer requires a product name"
            )
        self._product_name = product_name
        self._schema = schema
        self._layout = layout
        self._extents = layout.extent_map()
        self._budget = budget or WriteBudget()
        # Validate the declaration up front so a mismatched layout fails before
        # any buffer is allocated.
        self._closed_schema = resolve_closed_schema(schema, layout)
        self._on_release = on_release
        self._state = "open"
        self._pending_bytes = 0
        self._released = False
        self._pending_product: PendingIncrementalProduct | None = None
        self._variables: dict[str, VariableSchema] = {
            variable.name: variable for variable in schema.variables
        }
        self._arrays: dict[str, np.ndarray] = {}
        self._written: dict[str, np.ndarray] = {}
        for variable in schema.variables:
            shape = tuple(self._extents[dim].size for dim in variable.dims)
            self._arrays[variable.name] = np.zeros(
                shape, dtype=np.dtype(variable.dtype)
            )
            self._written[variable.name] = np.zeros(shape, dtype=bool)

    # -- diagnostics (tests) -------------------------------------------------

    @property
    def product_name(self) -> str:
        """Name of the product this writer declares."""
        return self._product_name

    @property
    def layout(self) -> IncrementalLayout:
        """Declared write layout."""
        return self._layout

    @property
    def state(self) -> str:
        """Writer state: ``open``, ``finalized`` or ``aborted``."""
        return self._state

    @property
    def pending_bytes(self) -> int:
        """Payload bytes currently held by this writer."""
        return self._pending_bytes

    @property
    def pending_product(self) -> PendingIncrementalProduct | None:
        """The product returned by ``finalize``, if the writer finalized."""
        return self._pending_product

    # -- IncrementalWriter ---------------------------------------------------

    def write(
        self, selection: WriteSelection, view: Mapping[str, Any]
    ) -> WriteCompletion | None:
        """Copy one global selection from the borrowed view into the buffers.

        The whole call is validated before any state changes, and a failure
        while copying rolls the coverage back, so a rejected write leaves the
        writer exactly as it was and the caller may retry or abort.
        """
        self._require_open("write")
        if not isinstance(selection, WriteSelection):
            raise IncrementalWriteContractError(
                f"write() expects a WriteSelection, got {type(selection).__name__}"
            )
        if set(selection.axes) != set(self._extents):
            raise IncrementalWriteContractError(
                f"write selection axes {sorted(selection.axes)} must match the "
                f"declared axes {sorted(self._extents)}"
            )
        offsets: dict[str, tuple[int, int]] = {}
        for axis, extent in self._extents.items():
            start, stop = selection.interval(axis)
            if start < extent.start or stop > extent.stop:
                raise IncrementalWriteContractError(
                    f"selection [{start}, {stop}) of axis {axis!r} leaves the "
                    f"declared extent [{extent.start}, {extent.stop})"
                )
            offsets[axis] = (start - extent.start, stop - extent.start)
        names = list(view)
        if not names:
            raise IncrementalWriteContractError(
                "write() requires at least one variable payload"
            )
        unknown = sorted(set(names) - set(self._variables))
        if unknown:
            raise IncrementalWriteContractError(
                f"write() received unknown variables {unknown}; schema declares "
                f"{sorted(self._variables)}"
            )
        prepared: list[tuple[str, np.ndarray, tuple[slice, ...], int]] = []
        total = 0
        for name in names:
            variable = self._variables[name]
            array = np.asarray(view[name])
            expected = selection.lengths(variable.dims)
            if array.shape != expected:
                raise IncrementalWriteContractError(
                    f"variable {name!r}: payload shape {array.shape} does not "
                    f"match the selection {expected} over dims {variable.dims}"
                )
            if np.dtype(array.dtype) != np.dtype(variable.dtype):
                raise IncrementalWriteContractError(
                    f"variable {name!r}: payload dtype {array.dtype} does not "
                    f"match the schema dtype {variable.dtype}"
                )
            index = tuple(slice(*offsets[axis]) for axis in variable.dims)
            if bool(self._written[name][index].any()):
                raise IncrementalWriteContractError(
                    f"variable {name!r}: selection {dict(selection.ranges)} "
                    "overlaps an already written index range"
                )
            nbytes = int(array.nbytes)
            prepared.append((name, array, index, nbytes))
            total += nbytes
        if (
            self._budget.host_bytes is not None
            and self._pending_bytes + total > self._budget.host_bytes
        ):
            raise IncrementalWriteBudgetError(
                f"writer for {self._product_name!r} would hold "
                f"{self._pending_bytes + total} host bytes, over the budget of "
                f"{self._budget.host_bytes}"
            )
        touched: list[tuple[str, tuple[slice, ...], int]] = []
        try:
            for name, array, index, nbytes in prepared:
                _copy_into(self._arrays[name], index, array)
                self._written[name][index] = True
                self._pending_bytes += nbytes
                touched.append((name, index, nbytes))
        except BaseException:
            for name, index, nbytes in reversed(touched):
                self._written[name][index] = False
                self._pending_bytes -= nbytes
            raise
        return None

    def finalize(self) -> PendingIncrementalProduct:
        """Check coverage and the closed schema, then hand over the product once."""
        self._require_open("finalize")
        for name, written in self._written.items():
            if not written.all():
                first = tuple(int(part[0]) for part in np.nonzero(~written))
                coordinates = {
                    dim: int(value) + self._extents[dim].start
                    for dim, value in zip(
                        self._variables[name].dims, first, strict=True
                    )
                }
                raise IncrementalWriteContractError(
                    f"cannot finalize {self._product_name!r}: variable {name!r} "
                    f"was never written at global position {coordinates}"
                )
        closed = resolve_closed_schema(self._schema, self._layout)
        if not closed.is_closed:
            open_axes = [axis.name for axis in closed.axes if not axis.is_closed]
            raise IncrementalWriteContractError(
                f"cannot finalize {self._product_name!r}: the schema is not "
                f"closed, open axes {open_axes}; every axis needs a size and "
                "every regular coordinate a finite non-zero step"
            )
        values: dict[str, np.ndarray] = {}
        nbytes = 0
        for name, array in self._arrays.items():
            payload = array.copy()
            payload.flags.writeable = False
            values[name] = payload
            nbytes += int(payload.nbytes)
        product = PendingIncrementalProduct(
            product_name=self._product_name,
            schema=closed,
            nbytes=nbytes,
            _values=MappingProxyType(values),
        )
        self._release_buffers()
        self._state = "finalized"
        self._pending_product = product
        return product

    def abort(self) -> None:
        """Drop the unfinished product, release buffers and invalidate a pending one."""
        if self._state == "aborted":
            return
        if self._pending_product is not None:
            self._pending_product._invalidate()
            self._pending_product = None
        self._release_buffers()
        self._state = "aborted"

    # -- internals -----------------------------------------------------------

    def _require_open(self, action: str) -> None:
        if self._state != "open":
            raise IncrementalWriteContractError(
                f"cannot {action} the writer for {self._product_name!r}: it is "
                f"{self._state}"
            )

    def _release_buffers(self) -> None:
        if self._released:
            return
        self._released = True
        self._arrays = {}
        self._written = {}
        self._pending_bytes = 0
        self._on_release()
