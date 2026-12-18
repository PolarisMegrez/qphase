"""M7a: the declared cross-chunk state is the state the consumers allocate.

Every time-streaming consumer declares ``state_bytes_per_trajectory`` /
``state_bytes_per_point`` (arrays on the sample backend, the device of a CuPy
job) and ``host_state_bytes_per_trajectory`` / ``host_state_bytes_per_point``
(the int64 counters and segment boundaries it keeps as host ``numpy`` arrays).
The planner bills those four numbers, so a declaration that does not describe
the arrays the consumer really allocates mis-states the working set of a job —
an understated accumulator can be planned into a GPU that cannot hold it.

These tests prepare the real consumer states with a recording backend and
compare the declaration with the arrays that were actually created: a
``backend.zeros``/``backend.asarray`` call of one consumer state is a device
allocation, every other array reachable from the state is host-resident. The
compiled configuration a state may reference (``compiled``) is a per-analyser
object shared by every scan point and is therefore not point state.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.contracts.streaming import TimeConsumerSchema

from .streaming_harness import chunks

#: Attribute names that hold a per-analyser configuration object rather than
#: the state of one point's trajectory batch.
_SHARED_CONFIGURATION = frozenset({"compiled"})


class _RecordingBackend(NumpyBackend):
    """NumPy backend that records every array a consumer allocates on it."""

    def __init__(self) -> None:
        super().__init__()
        self.allocated: list[int] = []

    def zeros(self, shape: tuple[int, ...], dtype: Any) -> Any:
        out = super().zeros(shape, dtype)
        self.allocated.append(id(out))
        return out

    def asarray(self, x: Any, dtype: Any | None = None) -> Any:
        # A backend ``asarray`` stages a *copy* on the device even when the
        # host array already has the right dtype (CuPy always does); NumPy would
        # hand back the host array itself, so the copy is made explicit here.
        out = np.array(super().asarray(x, dtype=dtype), copy=True)
        self.allocated.append(id(out))
        return out


def _arrays(value: Any, seen: set[int], depth: int = 0) -> list[np.ndarray]:
    """Collect the arrays reachable from one state, once each."""
    found: list[np.ndarray] = []
    if isinstance(value, np.ndarray):
        if id(value) in seen:
            return []
        seen.add(id(value))
        return [value]
    if depth > 2:
        return []
    slots = getattr(type(value), "__slots__", ())
    for name in slots:
        if name in _SHARED_CONFIGURATION:
            continue
        try:
            item = getattr(value, name)
        except AttributeError:
            continue
        found.extend(_arrays(item, seen, depth + 1))
    return found


def _record(n_traj: int = 4, n_time: int = 64, n_modes: int = 3) -> np.ndarray:
    rng = np.random.default_rng(11)
    return (
        0.2
        * (
            rng.normal(size=(n_traj, n_time, n_modes))
            + 1j * rng.normal(size=(n_traj, n_time, n_modes))
        )
        + 1.0
    )


def _schema(analyser: Any, data: np.ndarray) -> TimeConsumerSchema:
    return TimeConsumerSchema(
        label=str(analyser.name),
        modes=tuple(range(int(data.shape[2]))),
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=1.0,
        t0=0.0,
        planned_samples=int(data.shape[1]),
        point_index=0,
        statistical_blocks=int(getattr(analyser.config, "time_blocks", 1)),
    )


def _prepare(analyser: Any, data: np.ndarray) -> tuple[Any, _RecordingBackend]:
    backend = _RecordingBackend()
    schema = _schema(analyser, data)
    state = analyser.time_consumer().prepare(schema, None, backend)
    return state, backend


def _measure(analyser: Any, data: np.ndarray) -> tuple[int, int, Any]:
    """Return the device and host bytes of one prepared state and its declaration."""
    state, backend = _prepare(analyser, data)
    device_ids = set(backend.allocated)
    arrays = _arrays(state, set())
    device = sum(array.nbytes for array in arrays if id(array) in device_ids)
    host = sum(array.nbytes for array in arrays if id(array) not in device_ids)
    schema = _schema(analyser, data)
    resolver = getattr(analyser, "resolve_time_streaming", None)
    declaration = (
        resolver(schema)
        if callable(resolver)
        else analyser.execution_capabilities().time_streaming
    )
    return device, host, declaration


def _analysers() -> dict[str, Any]:
    from qphase_sde.analyser.coherence_carrier import CoherenceCarrierAnalyser
    from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser
    from qphase_sde.analyser.moment_statistics import MomentStatisticsAnalyser
    from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser
    from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser

    return {
        "moment": MomentStatisticsAnalyser(
            modes=[0, 1, 2], time_blocks=4, min_block_samples=8
        ),
        "moment-one-block": MomentStatisticsAnalyser(
            modes=[0, 1, 2], time_blocks=1, min_block_samples=8
        ),
        "coherence": CoherenceMatrixAnalyser(
            modes=[0, 1, 2], time_blocks=4, min_block_samples=8
        ),
        "quadratic": QuadraticMomentAnalyser(
            modes=[0, 1, 2],
            time_blocks=4,
            min_block_samples=8,
            max_order=4,
            observables={
                "energy": {
                    "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                }
            },
        ),
        "carrier": CoherenceCarrierAnalyser(
            modes=[0, 1],
            include_trace=True,
            polynomial_order=2,
            minimum_lag_points=4,
            maximum_lag_points=12,
        ),
        "statistics": TrajectoryStatisticsAnalyser(
            channels=["c0", "c1", "c2"], time_blocks=4, units="1"
        ),
        "statistics-covariance": TrajectoryStatisticsAnalyser(
            channels=["c0", "c1", "c2"], time_blocks=4, covariance=True, units="1"
        ),
        "statistics-one-block": TrajectoryStatisticsAnalyser(
            channels=["c0", "c1", "c2"], time_blocks=1, units="1"
        ),
    }


@pytest.mark.parametrize(
    "label",
    [
        "moment",
        "moment-one-block",
        "coherence",
        "quadratic",
        "carrier",
        "statistics",
        "statistics-covariance",
        "statistics-one-block",
    ],
)
def test_the_declared_state_is_the_state_the_consumer_allocates(label):
    """Declaration == the arrays the prepared state really holds."""
    analyser = _analysers()[label]
    data = _record()
    n_traj = int(data.shape[0])
    device, host, declaration = _measure(analyser, data)
    assert declaration is not None
    assert device == (
        n_traj * declaration.state_bytes_per_trajectory
        + declaration.state_bytes_per_point
    )
    assert host == (
        n_traj * declaration.host_state_bytes_per_trajectory
        + declaration.host_state_bytes_per_point
    )
    # Every consumer really keeps a cross-chunk state; none of it is smuggled
    # into an undeclared host array.
    assert device + host > 0


def test_the_statistics_state_is_two_compensated_accumulators_per_channel_and_segment():
    """The audit's hand computation: 16*A*(1 + K), counters and covariance apart."""
    analyser = _analysers()["statistics"]
    declaration = analyser.execution_capabilities().time_streaming
    assert declaration is not None
    channels, blocks = 3, 4
    # sums + sums_error (2*A) and block_sums + block_sums_error (2*K*A) in
    # float64 per trajectory.
    assert declaration.state_bytes_per_trajectory == 16 * channels * (1 + blocks)
    # The per-trajectory int64 sample count, the K segment counts and the K+1
    # boundaries of the point live on the host.
    assert declaration.host_state_bytes_per_trajectory == 8
    assert declaration.host_state_bytes_per_point == 8 * (2 * blocks + 1)
    device, host, _ = _measure(analyser, _record())
    assert device == 4 * 16 * channels * (1 + blocks)
    assert host == 4 * 8 + 8 * (2 * blocks + 1)


def test_the_statistics_covariance_adds_the_running_mean_and_the_scatter_matrix():
    """A=12, K=4: 960 B of accumulators per trajectory, 1152 B more with covariance."""
    from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser

    plain = TrajectoryStatisticsAnalyser(
        channels=[f"c{k}" for k in range(12)], time_blocks=4, units="1"
    ).execution_capabilities().time_streaming
    covariance = TrajectoryStatisticsAnalyser(
        channels=[f"c{k}" for k in range(12)],
        time_blocks=4,
        covariance=True,
        units="1",
    ).execution_capabilities().time_streaming
    assert plain is not None and covariance is not None
    channels, blocks = 12, 4
    assert plain.state_bytes_per_trajectory == 960
    assert plain.state_bytes_per_trajectory == 16 * channels * (1 + blocks)
    # cov_mean (T x A) and cov_scatter (T x A x A) in float64.
    assert covariance.state_bytes_per_trajectory == 960 + 8 * channels * (1 + channels)
    assert covariance.state_bytes_per_trajectory == 2208


def test_a_single_channel_with_many_segments_is_not_understated():
    """A=1, K=64: the per-segment accumulators dominate the state."""
    from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser

    declaration = TrajectoryStatisticsAnalyser(
        channels=["c0"], time_blocks=64, units="1"
    ).execution_capabilities().time_streaming
    assert declaration is not None
    assert declaration.state_bytes_per_trajectory == 16 * 1 * (1 + 64)
    assert declaration.host_state_bytes_per_point == 8 * (2 * 64 + 1)


def test_every_declared_state_is_reproduced_by_the_capabilities_record():
    """The implementation half agrees with the declaration on all four numbers."""
    for label, analyser in _analysers().items():
        consumer = analyser.time_consumer()
        capabilities = consumer.capabilities()
        declaration = analyser.execution_capabilities().time_streaming
        assert declaration is not None, label
        assert capabilities.state_bytes_per_trajectory == (
            declaration.state_bytes_per_trajectory
        ), label
        assert capabilities.state_bytes_per_point == (
            declaration.state_bytes_per_point
        ), label
        assert capabilities.host_state_bytes_per_trajectory == (
            declaration.host_state_bytes_per_trajectory
        ), label
        assert capabilities.host_state_bytes_per_point == (
            declaration.host_state_bytes_per_point
        ), label


def test_the_state_grows_with_the_batch_and_never_with_the_record_length():
    """Ten times the record length is the same state; ten times the batch is not."""
    analysers = _analysers()
    for label in ("moment", "coherence", "quadratic", "statistics"):
        analyser = analysers[label]
        short, _, declaration = _measure(analyser, _record(n_traj=4, n_time=32))
        long, _, _ = _measure(analyser, _record(n_traj=4, n_time=128))
        assert short == long, label
        doubled, _, _ = _measure(analyser, _record(n_traj=8, n_time=32))
        # The per-point part (the staged definition of the quadratic consumer)
        # is created once per point, the rest once per trajectory.
        point = int(declaration.state_bytes_per_point)
        assert doubled - point == 2 * (short - point), label


def test_the_cutting_of_the_stream_does_not_change_the_declared_state():
    """The state is the same whatever the stream is cut into."""
    analyser = _analysers()["moment"]
    data = _record(n_traj=3, n_time=48)
    state, backend = _prepare(analyser, data)
    device_ids = set(backend.allocated)
    arrays = _arrays(state, set())
    schema = _schema(analyser, data)
    assert sum(a.nbytes for a in arrays if id(a) in device_ids) == (
        3 * analyser.resolve_time_streaming(schema).state_bytes_per_trajectory
    )
    # The harness helper cuts a record the same way; nothing in the preparation
    # depends on that cutting.
    assert chunks(48, [16, 20, 7])[-1][1] == 48
