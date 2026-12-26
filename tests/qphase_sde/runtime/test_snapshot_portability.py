"""C3: the SDE snapshot boundary converts device state, core refuses the rest.

Two layers, one contract: this layer materializes backend arrays to the host and
validates the payload, and the core store re-validates before it commits. A
device handle is therefore either converted or refused — never committed, even
though it would pickle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.checkpoint import CheckpointError, CheckpointStore
from qphase.core.system_config import CheckpointConfig
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.contracts.snapshot import (
    SnapshotPortabilityError,
    portable_snapshot_payload,
)
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)

FINGERPRINT = {"config_sha256": "snapshot", "backend": "cupy", "dtype": "float64"}


class _DeviceBuffer:
    """A device array stand-in that pickles successfully but never restorably."""

    __cuda_array_interface__: dict[str, object] = {}

    def __reduce__(self):
        return (_DeviceBuffer, ())

    def copy(self):  # pragma: no cover - only reached through convert_to_numpy
        return _DeviceBuffer()

    def __array__(self, dtype=None):  # pragma: no cover - host conversion hook
        return np.zeros(2, dtype=dtype or np.float64)


def _consumer_state(analyser: MomentStatisticsAnalyser, data: np.ndarray, backend):
    config = analyser.config
    assert isinstance(config, MomentStatisticsConfig)
    modes = tuple(config.modes or range(data.shape[2]))
    consumer = analyser.time_consumer()
    schema = TimeConsumerSchema(
        label="moment_statistics",
        modes=modes,
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=1.0,
        t0=0.0,
        planned_samples=int(data.shape[1]),
        point_index=0,
        statistical_blocks=int(config.time_blocks),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label="moment_statistics")
    chunk = TimeChunk(
        samples=backend.asarray(data),
        modes=modes,
        sample_start=0,
        sample_stop=int(data.shape[1]),
        t0=0.0,
        dt=1.0,
        valid_length=int(data.shape[1]),
        end=TimeChunkEnd(final=True, valid_samples=int(data.shape[1])),
    )
    consumer.consume(chunk, state, context)
    return consumer, state


def _analyser() -> MomentStatisticsAnalyser:
    return MomentStatisticsAnalyser(
        config=MomentStatisticsConfig(modes=(0, 1), time_blocks=2, min_block_samples=2)
    )


def test_device_arrays_are_materialized_before_they_can_be_committed(tmp_path: Path):
    """C3: the boundary converts a device array to a host array and core takes it."""
    payload = portable_snapshot_payload({"sums": _DeviceBuffer(), "count": 3})
    assert isinstance(payload["sums"], np.ndarray)
    assert payload["count"] == 3

    store = CheckpointStore(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    with store.transaction() as transaction:
        transaction.put("state", payload)
    snapshot = store.load_latest()
    assert snapshot is not None
    np.testing.assert_array_equal(snapshot["state"]["sums"], np.zeros(2))


def test_a_value_that_cannot_be_made_portable_is_refused_with_its_path():
    with pytest.raises(SnapshotPortabilityError, match=r"\$\.state\[0\]"):
        portable_snapshot_payload({"state": [object()]})
    with pytest.raises(SnapshotPortabilityError, match="object-dtype array"):
        portable_snapshot_payload(
            {"state": np.array([object()], dtype=object)}  # noqa: NPY002
        )


def test_core_still_refuses_a_device_buffer_that_skipped_the_boundary(tmp_path: Path):
    """C3: core re-validates, so a raw device buffer never reaches a blob."""
    store = CheckpointStore(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    transaction = store.transaction()
    with pytest.raises(CheckpointError, match="device buffer"):
        transaction.put("state", {"accumulator": _DeviceBuffer()})
    assert store.latest_generation is None


def test_the_consumer_checkpoint_payload_round_trips_through_a_store(tmp_path: Path):
    """C3: what the consumer checkpoints is already portable and restores equal."""
    analyser = _analyser()
    data = np.random.default_rng(3).normal(size=(3, 9, 2))
    consumer, state = _consumer_state(analyser, data, NumpyBackend())

    payload = consumer.checkpoint(state)
    assert all(
        isinstance(value, (np.ndarray, int, float, str, list))
        for value in payload.values()
    )
    store = CheckpointStore(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    with store.transaction() as transaction:
        transaction.put("consumer", payload)
    stored = store.load_latest()
    assert stored is not None
    restored = consumer.restore(stored["consumer"], None, NumpyBackend())
    np.testing.assert_array_equal(np.asarray(restored.sums), np.asarray(state.sums))
    np.testing.assert_array_equal(
        np.asarray(restored.block_sums), np.asarray(state.block_sums)
    )


@pytest.mark.gpu
def test_cupy_state_checkpoint_is_host_only(tmp_path: Path):
    """C3: on the GPU backend the checkpoint payload holds host arrays only."""
    pytest.importorskip("cupy")
    from qphase.backend.cupy_backend import CuPyBackend

    analyser = _analyser()
    data = np.random.default_rng(5).normal(size=(3, 9, 2))
    consumer, state = _consumer_state(analyser, data, CuPyBackend())
    payload = consumer.checkpoint(state)
    assert type(payload["sums"]) is np.ndarray
    for value in payload.values():
        # Nothing in the payload is a device buffer any more.
        assert type(value) is not type(state.sums)
        if isinstance(value, np.ndarray):
            assert type(value) is np.ndarray
    store = CheckpointStore(
        tmp_path,
        CheckpointConfig(enabled=True, keep_on_success=True),
        dict(FINGERPRINT),
    )
    with store.transaction() as transaction:
        transaction.put("consumer", payload)
    assert store.load_latest() is not None
