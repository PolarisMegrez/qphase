"""Tests of the incremental write contract (core data layer).

The contract is exercised through the in-memory test double and through the
honest capability report of the NPZ 3.x adapter; no production writer exists in
V1. The scenarios follow the plan's T12 obligations: capability query, global
position writes, overlap and hole detection, finalize validation, abort cleanup,
resource return after a failed write, and the borrowed-view lifetime.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from qphase.data import (
    AxisExtent,
    AxisRole,
    AxisSchema,
    DataKind,
    Dataset,
    IncrementalLayout,
    IncrementalStorage,
    IncrementalWriteBudgetError,
    IncrementalWriteCapabilities,
    IncrementalWriteContractError,
    IncrementalWriter,
    IncrementalWriteUnsupportedError,
    MemoryIncrementalStorage,
    MemoryIncrementalWriter,
    ProductSchema,
    VariableSchema,
    WriteBudget,
    WriteCompletion,
    WriteSelection,
    incremental_capabilities,
    load_products,
    open_incremental_writer,
    require_incremental_capability,
    resolve_closed_schema,
    save_products,
    storage_adapter,
    storage_adapter_available,
)
from qphase.data import incremental as incremental_module
from qphase.data.errors import ArtifactAdapterError

TIME_SIZE = 8
N_TRAJ = 2
N_CHANNEL = 2


def _schema(*, time_size: int | None = TIME_SIZE, time_step: float | None = 0.1):
    return ProductSchema(
        kind=DataKind.TIME_SERIES,
        axes=[
            AxisSchema(
                name="trajectory",
                role=AxisRole.REALIZATION,
                size=N_TRAJ,
                coordinate="explicit",
            ),
            AxisSchema(
                name="time",
                role=AxisRole.COORDINATE,
                size=time_size,
                coordinate="regular",
                units="time",
                start=0.0,
                step=time_step,
            ),
            AxisSchema(
                name="channel",
                role=AxisRole.COMPONENT,
                size=N_CHANNEL,
                coordinate="explicit",
            ),
        ],
        variables=[
            VariableSchema(
                name="alpha",
                dtype="complex128",
                value_domain="complex",
                dims=("trajectory", "time", "channel"),
            ),
            VariableSchema(
                name="valid_length",
                dtype="int64",
                value_domain="real",
                dims=("trajectory",),
            ),
        ],
    )


def _layout(*, time_size: int = TIME_SIZE, time_start: int = 0) -> IncrementalLayout:
    return IncrementalLayout(
        extents=(
            AxisExtent(name="trajectory", start=0, stop=N_TRAJ),
            AxisExtent(name="time", start=time_start, stop=time_start + time_size),
            AxisExtent(name="channel", start=0, stop=N_CHANNEL),
        ),
        write_axis="time",
    )


def _selection(time_start: int, time_stop: int) -> WriteSelection:
    return WriteSelection(
        {
            "trajectory": (0, N_TRAJ),
            "time": (time_start, time_stop),
            "channel": (0, N_CHANNEL),
        }
    )


def _alpha(time_start: int, time_stop: int) -> np.ndarray:
    """Payload whose values depend on the global time position."""
    trajectory = np.arange(N_TRAJ)[:, None, None]
    time = np.arange(time_start, time_stop)[None, :, None]
    channel = np.arange(N_CHANNEL)[None, None, :]
    base = (trajectory * 1000 + time * 10 + channel).astype(np.float64)
    return base + 1j * (base + 0.5)


def _write_complete(writer: MemoryIncrementalWriter) -> None:
    writer.write(
        _selection(0, TIME_SIZE),
        {
            "alpha": _alpha(0, TIME_SIZE),
            "valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64),
        },
    )


# -- capability query ---------------------------------------------------------


def test_npz_adapter_honestly_reports_no_incremental_write():
    """NPZ 3.x persists finished products; it must not claim append support."""
    capabilities = incremental_capabilities("npz/3")
    assert capabilities.provider_id == "npz/3"
    assert capabilities.incremental_write is False
    assert capabilities.production_ready is False
    assert capabilities.available is False
    assert "append" in capabilities.reason

    adapter = storage_adapter("npz/3")
    assert incremental_capabilities(adapter) == capabilities
    # The capability query refuses before any layout or buffer work happens.
    with pytest.raises(IncrementalWriteUnsupportedError, match="npz/3"):
        require_incremental_capability(adapter)
    with pytest.raises(IncrementalWriteUnsupportedError, match="npz/3"):
        open_incremental_writer(adapter, "alpha_product", _schema(), _layout())
    # ... and NPZ does not pretend to be an IncrementalStorage either.
    assert not isinstance(adapter, IncrementalStorage)


def test_provider_without_declaration_reports_unsupported():
    class Bare:
        pass

    capabilities = incremental_capabilities(Bare())
    assert capabilities.incremental_write is False
    assert "does not declare incremental writing" in capabilities.reason
    with pytest.raises(IncrementalWriteUnsupportedError, match="Bare"):
        require_incremental_capability(Bare())
    with pytest.raises(ArtifactAdapterError, match="unknown storage adapter"):
        incremental_capabilities("no-such-adapter/1")


def test_memory_double_is_never_available_in_production():
    storage = MemoryIncrementalStorage()
    capabilities = storage.capabilities()

    assert capabilities.incremental_write is True
    assert capabilities.production_ready is False
    assert capabilities.available is False
    assert "test double" in capabilities.reason
    # The double is a test object: never registered, never production ready.
    assert not storage_adapter_available(MemoryIncrementalStorage.PROVIDER_ID)
    assert isinstance(storage, IncrementalStorage)
    require_incremental_capability(storage)
    with pytest.raises(IncrementalWriteUnsupportedError, match="production"):
        require_incremental_capability(storage, require_production=True)
    with pytest.raises(IncrementalWriteUnsupportedError, match="production"):
        open_incremental_writer(
            storage, "alpha_product", _schema(), _layout(), require_production=True
        )


def test_open_writer_gate_requires_a_real_writer():
    class ClaimsButSilent:
        def capabilities(self) -> IncrementalWriteCapabilities:
            return IncrementalWriteCapabilities(
                provider_id="claims/1",
                incremental_write=True,
                production_ready=False,
                reason="claims support without an opener",
            )

    with pytest.raises(IncrementalWriteUnsupportedError, match="open_writer"):
        open_incremental_writer(ClaimsButSilent(), "p", _schema(), _layout())

    class ReturnsGarbage:
        def capabilities(self) -> IncrementalWriteCapabilities:
            return MemoryIncrementalStorage().capabilities()

        def open_writer(self, product_name, schema, layout, budget=None):
            return object()

    with pytest.raises(IncrementalWriteContractError, match="IncrementalWriter"):
        open_incremental_writer(ReturnsGarbage(), "p", _schema(), _layout())


# -- global position writes ---------------------------------------------------


def test_global_position_writes_assemble_the_declared_product():
    storage = MemoryIncrementalStorage()
    writer = open_incremental_writer(storage, "alpha_product", _schema(), _layout())
    assert isinstance(writer, IncrementalWriter)
    assert storage.active_writers == 1

    # Out-of-order slabs, addressed by global time positions.
    storage_tail = _alpha(4, TIME_SIZE)
    writer.write(_selection(4, TIME_SIZE), {"alpha": storage_tail})
    writer.write(
        _selection(0, 4),
        {
            "alpha": _alpha(0, 4),
            "valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64),
        },
    )
    expected_bytes = _alpha(0, TIME_SIZE).nbytes + 2 * 8
    assert writer.pending_bytes == expected_bytes

    pending = writer.finalize()
    assert writer.state == "finalized"
    assert storage.active_writers == 0
    assert storage.pending_bytes == 0

    assert pending.product_name == "alpha_product"
    assert pending.schema.is_closed
    assert pending.schema.axis("time").size == TIME_SIZE
    assert pending.nbytes == expected_bytes
    np.testing.assert_array_equal(pending.values["alpha"], _alpha(0, TIME_SIZE))
    np.testing.assert_array_equal(
        pending.values["valid_length"], np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64)
    )
    # The handed-over payloads are immutable copies.
    assert pending.values["alpha"].flags.writeable is False

    dataset = pending.to_dataset(owner="job.test")
    assert isinstance(dataset, Dataset)
    np.testing.assert_array_equal(
        dataset.handle("alpha").materialize("cpu"), _alpha(0, TIME_SIZE)
    )


def test_global_positions_are_relative_to_the_declared_extent_start():
    """A layout may start at a non-zero global index (e.g. a time-chunk offset)."""
    storage = MemoryIncrementalStorage()
    layout = _layout(time_size=4, time_start=100)
    schema = _schema(time_size=4)
    writer = open_incremental_writer(storage, "windows", schema, layout)
    writer.write(
        _selection(102, 104),
        {
            "alpha": _alpha(102, 104),
            "valid_length": np.array([4, 4], dtype=np.int64),
        },
    )
    writer.write(_selection(100, 102), {"alpha": _alpha(100, 102)})
    pending = writer.finalize()
    np.testing.assert_array_equal(pending.values["alpha"], _alpha(100, 104))


def test_published_pending_product_round_trips_through_npz(tmp_path):
    """The single publish is the ordinary artifact save, not a writer duty."""
    storage = MemoryIncrementalStorage()
    writer = open_incremental_writer(storage, "alpha_product", _schema(), _layout())
    _write_complete(writer)
    pending = writer.finalize()

    dataset = pending.to_dataset(owner="job.test")
    save_products(tmp_path, {"alpha_product": dataset}, layout="single")
    reloaded = load_products(tmp_path)["alpha_product"]
    np.testing.assert_array_equal(
        reloaded.handle("alpha").materialize("cpu"), _alpha(0, TIME_SIZE)
    )


# -- coverage, overlap and payload validation ---------------------------------


def test_finalize_rejects_a_hole_and_names_the_missing_position():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    writer.write(
        _selection(0, 4),
        {
            "alpha": _alpha(0, 4),
            "valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64),
        },
    )
    with pytest.raises(IncrementalWriteContractError, match="never written") as info:
        writer.finalize()
    assert "'alpha'" in str(info.value)
    assert "'time': 4" in str(info.value)
    assert writer.state == "open"
    assert storage.active_writers == 1
    # Filling the hole makes the same writer finalize cleanly.
    writer.write(_selection(4, TIME_SIZE), {"alpha": _alpha(4, TIME_SIZE)})
    assert writer.finalize().schema.is_closed


def test_overlapping_writes_are_rejected():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    writer.write(_selection(0, 6), {"alpha": _alpha(0, 6)})
    with pytest.raises(IncrementalWriteContractError, match="overlaps"):
        writer.write(_selection(4, TIME_SIZE), {"alpha": _alpha(4, TIME_SIZE)})
    # A rejected overlap changes nothing: the untouched tail still finalizes.
    writer.write(
        _selection(6, TIME_SIZE),
        {
            "alpha": _alpha(6, TIME_SIZE),
            "valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64),
        },
    )
    writer.finalize()


def test_write_validates_selection_shape_dtype_and_names():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())

    with pytest.raises(IncrementalWriteContractError, match="declared extent"):
        writer.write(_selection(4, TIME_SIZE + 1), {"alpha": _alpha(4, TIME_SIZE + 1)})
    with pytest.raises(IncrementalWriteContractError, match="declared axes"):
        writer.write(
            WriteSelection({"trajectory": (0, N_TRAJ), "time": (0, 2)}),
            {"alpha": _alpha(0, 2)},
        )
    with pytest.raises(IncrementalWriteContractError, match="at least one variable"):
        writer.write(_selection(0, 2), {})
    with pytest.raises(IncrementalWriteContractError, match="unknown variables"):
        writer.write(_selection(0, 2), {"beta": _alpha(0, 2)})
    with pytest.raises(IncrementalWriteContractError, match="payload shape"):
        writer.write(_selection(0, 2), {"alpha": _alpha(0, 3)})
    with pytest.raises(IncrementalWriteContractError, match="payload dtype"):
        writer.write(
            _selection(0, 2),
            {"alpha": np.zeros((N_TRAJ, 2, N_CHANNEL), dtype=np.complex64)},
        )
    with pytest.raises(IncrementalWriteContractError, match="WriteSelection"):
        writer.write({"trajectory": (0, N_TRAJ)}, {"alpha": _alpha(0, 2)})
    # Nothing was written by any rejected call.
    assert writer.pending_bytes == 0
    assert writer.state == "open"
    assert storage.active_writers == 1


def test_selection_rejects_malformed_intervals():
    with pytest.raises(ValueError, match="0 <= start < stop"):
        WriteSelection({"time": (4, 4)})
    with pytest.raises(ValueError, match="0 <= start < stop"):
        WriteSelection({"time": (-1, 4)})
    with pytest.raises(ValueError, match="at least one axis"):
        WriteSelection({})
    with pytest.raises(ValueError, match="\\(start, stop\\) pair"):
        WriteSelection({"time": (1, 2, 3)})


# -- finalize validation -------------------------------------------------------


def test_finalize_requires_a_closed_schema():
    open_schema = _schema(time_size=None, time_step=None)
    layout = _layout()
    writer = MemoryIncrementalStorage().open_writer("open", open_schema, layout)
    _write_complete(writer)
    with pytest.raises(IncrementalWriteContractError, match="not closed"):
        writer.finalize()
    assert writer.state == "open"

    closed = resolve_closed_schema(open_schema, layout)
    assert closed.axis("time").size == TIME_SIZE
    assert closed.axis("time").step is None


def test_layout_must_agree_with_the_schema_sizes_and_axes():
    with pytest.raises(IncrementalWriteContractError, match="declares size 6"):
        resolve_closed_schema(_schema(time_size=6), _layout())
    missing_channel = IncrementalLayout(
        extents=(
            AxisExtent("trajectory", 0, N_TRAJ),
            AxisExtent("time", 0, TIME_SIZE),
        ),
        write_axis="time",
    )
    with pytest.raises(IncrementalWriteContractError, match="missing"):
        resolve_closed_schema(_schema(), missing_channel)
    with pytest.raises(ValueError, match="write axis"):
        IncrementalLayout(
            extents=(AxisExtent("time", 0, TIME_SIZE),), write_axis="scan"
        )
    with pytest.raises(ValueError, match="repeats an axis extent"):
        IncrementalLayout(
            extents=(
                AxisExtent("time", 0, 4),
                AxisExtent("time", 0, 4),
            ),
            write_axis="time",
        )
    with pytest.raises(ValueError, match="empty"):
        AxisExtent("time", 4, 4)


def test_finalize_succeeds_only_once_and_shuts_the_writer_down():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    _write_complete(writer)
    first = writer.finalize()
    with pytest.raises(IncrementalWriteContractError, match="finalize"):
        writer.finalize()
    with pytest.raises(IncrementalWriteContractError, match="finalized"):
        writer.write(_selection(0, 1), {"alpha": _alpha(0, 1)})
    assert writer.pending_product is first


# -- abort, resources and failed writes ---------------------------------------


def test_abort_releases_buffers_and_never_publishes():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    writer.write(_selection(0, 4), {"alpha": _alpha(0, 4)})
    assert storage.active_writers == 1
    assert storage.pending_bytes > 0

    writer.abort()
    assert writer.state == "aborted"
    assert writer.pending_bytes == 0
    assert storage.active_writers == 0
    assert storage.pending_bytes == 0
    assert writer.pending_product is None

    with pytest.raises(IncrementalWriteContractError, match="aborted"):
        writer.write(_selection(0, 2), {"alpha": _alpha(0, 2)})
    with pytest.raises(IncrementalWriteContractError, match="aborted"):
        writer.finalize()
    writer.abort()  # idempotent


def test_abort_after_finalize_invalidates_the_pending_product():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    _write_complete(writer)
    pending = writer.finalize()
    assert pending.released is False

    writer.abort()
    assert pending.released is True
    with pytest.raises(IncrementalWriteContractError, match="invalidated"):
        _ = pending.values["alpha"]
    with pytest.raises(IncrementalWriteContractError, match="invalidated"):
        pending.to_dataset(owner="job.test")
    assert storage.active_writers == 0


def test_write_failure_returns_resources_and_keeps_the_writer_usable():
    storage = MemoryIncrementalStorage()
    tight = storage.open_writer(
        "alpha_product", _schema(), _layout(), WriteBudget(host_bytes=400)
    )
    # Over budget: the write is rejected before anything is copied.
    tight.write(_selection(0, 4), {"valid_length": np.array([TIME_SIZE, TIME_SIZE])})
    with pytest.raises(IncrementalWriteBudgetError, match="budget of 400"):
        tight.write(_selection(0, TIME_SIZE), {"alpha": _alpha(0, TIME_SIZE)})
    assert tight.pending_bytes == 2 * 8
    assert tight.state == "open"
    assert storage.active_writers == 1
    tight.abort()
    assert storage.active_writers == 0
    assert storage.pending_bytes == 0

    # A budget that covers the whole product lets the same product finalize.
    expected = _alpha(0, TIME_SIZE).nbytes + 2 * 8
    writer = storage.open_writer(
        "alpha_product",
        _schema(),
        _layout(),
        WriteBudget(host_bytes=expected),
    )

    # A failure while copying two variables rolls the first one back.
    calls = {"count": 0}
    original = incremental_module._copy_into

    def flaky(target, index, source):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("injected copy failure")
        original(target, index, source)

    incremental_module._copy_into = flaky
    try:
        with pytest.raises(RuntimeError, match="injected copy failure"):
            writer.write(
                _selection(0, 4),
                {
                    "alpha": _alpha(0, 4),
                    "valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64),
                },
            )
    finally:
        incremental_module._copy_into = original

    assert writer.pending_bytes == 0
    assert writer.state == "open"
    # Rolled back: the same selection may be written again, and it finalizes.
    _write_complete(writer)
    pending = writer.finalize()
    np.testing.assert_array_equal(pending.values["alpha"], _alpha(0, TIME_SIZE))
    assert pending.nbytes == expected
    assert storage.active_writers == 0


# -- borrowed-buffer lifetime --------------------------------------------------


def test_synchronous_writer_owns_an_independent_copy_before_returning():
    storage = MemoryIncrementalStorage()
    writer = storage.open_writer("alpha_product", _schema(), _layout())
    source = _alpha(0, TIME_SIZE)
    reference = source.copy()

    assert writer.write(_selection(0, TIME_SIZE), {"alpha": source}) is None
    # The borrowed buffer is the caller's again the moment write returns.
    source[...] = 0
    del source

    writer.write(
        _selection(0, TIME_SIZE),
        {"valid_length": np.array([TIME_SIZE, TIME_SIZE], dtype=np.int64)},
    )
    pending = writer.finalize()
    np.testing.assert_array_equal(pending.values["alpha"], reference)


class _DeferredCompletion:
    """Completion of a deliberately asynchronous test writer."""

    def __init__(self, sink: dict[str, np.ndarray], view: dict[str, Any]) -> None:
        self._sink = sink
        self._view = view
        self._done = False
        self._released = False

    def wait(self) -> None:
        if self._done or self._released:
            return
        self._done = True
        for name, payload in self._view.items():
            self._sink[name] = np.array(payload, copy=True)

    def release(self) -> None:
        self._released = True


class _DeferredWriter:
    """Async-style writer used to prove the borrowed-view lease semantics."""

    def __init__(self) -> None:
        self.copied: dict[str, np.ndarray] = {}
        self.completions: list[_DeferredCompletion] = []

    def write(self, selection, view) -> _DeferredCompletion:
        completion = _DeferredCompletion(self.copied, dict(view))
        self.completions.append(completion)
        return completion

    def finalize(self) -> Any:
        raise AssertionError("not part of this scenario")

    def abort(self) -> None:
        for completion in self.completions:
            completion.release()


def test_asynchronous_writer_must_return_a_lease_for_the_borrowed_view():
    """A deferred reader is only safe while the caller honours the lease."""
    writer = _DeferredWriter()
    assert isinstance(writer, IncrementalWriter)
    borrowed = np.full((N_TRAJ, 4, N_CHANNEL), 1.0 + 0.0j, dtype=np.complex128)
    original = borrowed.copy()

    completion = writer.write(_selection(0, 4), {"alpha": borrowed})
    assert isinstance(completion, WriteCompletion)
    # Caller honours the lease: the buffer stays untouched until wait() returns.
    completion.wait()
    np.testing.assert_array_equal(writer.copied["alpha"], original)
    completion.release()  # idempotent after completion
    completion.wait()

    # Breaching the lease silently changes what the writer stored.
    borrowed[...] = 9.0 + 9.0j
    second = writer.write(_selection(0, 4), {"alpha": borrowed})
    np.testing.assert_array_equal(writer.copied["alpha"], original)
    second.wait()
    np.testing.assert_array_equal(
        writer.copied["alpha"], np.full((N_TRAJ, 4, N_CHANNEL), 9.0 + 9.0j)
    )

    # A released lease drops the borrowed view instead of reading it later.
    third = writer.write(_selection(0, 4), {"alpha": borrowed})
    borrowed[...] = -1.0
    third.release()
    third.wait()
    np.testing.assert_array_equal(
        writer.copied["alpha"], np.full((N_TRAJ, 4, N_CHANNEL), 9.0 + 9.0j)
    )


def test_storage_bookkeeping_survives_many_writers():
    storage = MemoryIncrementalStorage()
    writers = [storage.open_writer("p", _schema(), _layout()) for _ in range(3)]
    assert storage.active_writers == 3
    writers[0].abort()
    writers[1].write(_selection(0, 2), {"alpha": _alpha(0, 2)})
    writers[1].abort()
    _write_complete(writers[2])
    writers[2].finalize()
    assert storage.active_writers == 0
    assert storage.pending_bytes == 0
