"""M7a: the billed persistent product is the product the analyser publishes.

``AnalyserWorkspaceEstimate.product_host_bytes`` is what the planner charges a
scan point for its published product, so it has to be the sum of the arrays that
product really holds. M7a found it understated for every time-reduction
analyser: ``trajectory_statistics`` published ``per_trajectory_sum``,
``per_trajectory_mean`` *and* ``per_trajectory_integral`` while being billed for
one of the three (192 B per trajectory at 12 channels, 4.87 MB across the
eleven-bias scenario), and ``moment_statistics``, ``coherence_matrix``,
``quadratic_moments`` and ``coherence_carrier`` were billed almost only for
their per-trajectory payload, leaving the ensemble, segment and candidate rows
of the final output out of the estimate.

These tests run the real streaming consumers over a synthetic record, take the
product they publish and sum the ``nbytes`` of every variable, then compare that
number with the estimate. Nothing is recomputed from a formula, so an estimate
and a test that repeat the same mistake cannot both pass.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest
from qphase_sde.contracts.streaming import (
    ChunkHistory,
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerContext,
    TimeConsumerSchema,
)


def _record(
    n_traj: int = 4, n_time: int = 96, n_modes: int = 3, seed: int = 5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (
        0.25
        * (
            rng.normal(size=(n_traj, n_time, n_modes))
            + 1j * rng.normal(size=(n_traj, n_time, n_modes))
        )
        + 1.0
    )


def _publish(
    analyser: Any,
    data: np.ndarray,
    *,
    label: str,
    history: int = 0,
    cutting: tuple[int, ...] = (16, 20, 7),
    real_record: bool = False,
) -> Any:
    """Drive one consumer over ``data`` and return the product it published."""
    name = label
    if real_record:
        # The ``channels`` path reduces real sampled observables.
        data = np.ascontiguousarray(np.real(data))
    modes = tuple(range(int(data.shape[2])))
    consumer = analyser.time_consumer()
    backend = NumpyBackend()
    schema = TimeConsumerSchema(
        label=name,
        modes=modes,
        dtype=str(data.dtype),
        n_traj=int(data.shape[0]),
        dt=1.0,
        t0=0.0,
        planned_samples=int(data.shape[1]),
        point_index=0,
        statistical_blocks=int(getattr(analyser.config, "time_blocks", 1)),
    )
    state = consumer.prepare(schema, None, backend)
    context = TimeConsumerContext(backend=backend, label=name)
    previous: tuple[int, int] | None = None
    start = 0
    sequence = 0
    while start < int(data.shape[1]):
        stop = min(int(data.shape[1]), start + cutting[sequence % len(cutting)])
        history_view = None
        if history > 0 and previous is not None and start == previous[1]:
            keep_start = max(0, start - history)
            history_view = ChunkHistory(
                samples=data[:, keep_start:start, :],
                modes=modes,
                sample_start=keep_start,
                sample_stop=start,
                t0=float(keep_start),
                dt=1.0,
            )
        chunk = TimeChunk(
            samples=data[:, start:stop, :],
            modes=modes,
            sample_start=start,
            sample_stop=stop,
            t0=float(start),
            dt=1.0,
            valid_length=stop - start,
            end=TimeChunkEnd(
                final=stop >= int(data.shape[1]),
                steps_completed=stop,
                total_steps=int(data.shape[1]),
                valid_samples=stop,
            ),
            sequence=sequence,
            point_index=0,
            step_range=(start, stop),
            history=history_view,
        )
        sequence += 1
        consumer.consume(chunk, state, context)
        previous = (start, stop)
        start = stop
    end = TimeChunkEnd(
        final=True,
        steps_completed=int(data.shape[1]),
        total_steps=int(data.shape[1]),
        valid_samples=int(data.shape[1]),
    )
    return consumer.finalize(state, end)[name]


def _nbytes(product: Any) -> tuple[int, dict[str, int]]:
    """Sum the ``nbytes`` of every published variable of one product."""
    sizes: dict[str, int] = {}
    for variable in product.variables:
        array = np.asarray(product.handle(variable.name).materialize())
        sizes[variable.name] = int(array.nbytes)
    return sum(sizes.values()), sizes


def _estimate(
    analyser: Any,
    *,
    n_traj: int,
    total_n_traj: int,
    n_channels: int = 3,
) -> Any:
    return analyser.workspace(
        AnalyserWorkspaceRequest(
            trajectory_bytes=1,
            n_traj=n_traj,
            total_n_traj=total_n_traj,
            saved_samples=64,
            n_channels=n_channels,
            real_itemsize=8,
            backend_name="numpy",
            chunk_samples=16,
            time_streamed=True,
        )
    )


def _cases() -> dict[str, tuple[Any, dict[str, Any], int]]:
    """Return ``label -> (analyser, publish kwargs, incoming channels)``."""
    from qphase_sde.analyser.coherence_carrier import CoherenceCarrierAnalyser
    from qphase_sde.analyser.coherence_matrix import CoherenceMatrixAnalyser
    from qphase_sde.analyser.moment_statistics import MomentStatisticsAnalyser
    from qphase_sde.analyser.quadratic_moments import QuadraticMomentAnalyser
    from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser

    return {
        "moment": (
            MomentStatisticsAnalyser(
                modes=[0, 1, 2], time_blocks=4, min_block_samples=8
            ),
            {},
            3,
        ),
        "coherence": (
            CoherenceMatrixAnalyser(
                modes=[0, 1, 2], time_blocks=4, min_block_samples=8
            ),
            {},
            3,
        ),
        "quadratic": (
            QuadraticMomentAnalyser(
                modes=[0, 1, 2],
                time_blocks=4,
                min_block_samples=8,
                max_order=4,
                observables={
                    "energy": {
                        "matrix": [
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                        ]
                    }
                },
            ),
            {},
            3,
        ),
        "carrier": (
            CoherenceCarrierAnalyser(
                modes=[0, 1],
                include_trace=True,
                polynomial_order=2,
                minimum_lag_points=4,
                maximum_lag_points=12,
            ),
            {"history": 13},
            3,
        ),
        "statistics": (
            TrajectoryStatisticsAnalyser(
                channels=["c0", "c1", "c2"], time_blocks=4, units="1"
            ),
            {"real_record": True},
            3,
        ),
        "statistics-covariance": (
            TrajectoryStatisticsAnalyser(
                channels=["c0", "c1", "c2"],
                time_blocks=4,
                covariance=True,
                units="1",
            ),
            {"real_record": True},
            3,
        ),
        "statistics-one-block": (
            TrajectoryStatisticsAnalyser(
                channels=["c0", "c1", "c2"], time_blocks=1, units="1"
            ),
            {"real_record": True},
            3,
        ),
    }


@pytest.mark.parametrize(
    "label",
    [
        "moment",
        "coherence",
        "quadratic",
        "carrier",
        "statistics",
        "statistics-covariance",
        "statistics-one-block",
    ],
)
def test_the_billed_product_is_the_sum_of_the_published_variables(label):
    """The estimate equals the published product's variable sizes, byte for byte."""
    analyser, options, n_channels = _cases()[label]
    data = _record(n_traj=4)
    product = _publish(analyser, data, label=label, **options)
    total, sizes = _nbytes(product)
    estimate = _estimate(
        analyser, n_traj=4, total_n_traj=4, n_channels=n_channels
    )
    assert total > 0
    assert estimate.product_host_bytes == total, sizes


@pytest.mark.parametrize(
    "label",
    ["moment", "coherence", "quadratic", "carrier", "statistics"],
)
def test_the_billed_product_scales_with_the_whole_ensemble(label):
    """A second trajectory batch is billed, not averaged away."""
    analyser, options, n_channels = _cases()[label]
    single = _estimate(analyser, n_traj=4, total_n_traj=4, n_channels=n_channels)
    doubled = _estimate(analyser, n_traj=4, total_n_traj=8, n_channels=n_channels)
    data = _record(n_traj=8)
    product = _publish(analyser, data, label=label, **options)
    total, sizes = _nbytes(product)
    # One point of eight trajectories, delivered as two batches of four.
    assert doubled.product_host_bytes == total, sizes
    assert doubled.product_host_bytes > single.product_host_bytes
    # Every per-trajectory array doubles; the fixed rows do not.
    assert doubled.product_host_bytes < 2 * single.product_host_bytes


def test_the_statistics_product_publishes_three_per_trajectory_arrays():
    """The audit's numbers: sum, mean and integral are three arrays, not one."""
    from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser

    analyser = TrajectoryStatisticsAnalyser(
        channels=[f"c{k}" for k in range(12)], time_blocks=4, units="1"
    )
    data = _record(n_traj=4, n_modes=12)
    product = _publish(
        analyser, data, label="statistics", real_record=True
    )
    total, sizes = _nbytes(product)
    channels, blocks, trajectories = 12, 4, 4
    for name in (
        "per_trajectory_sum",
        "per_trajectory_mean",
        "per_trajectory_integral",
    ):
        assert sizes[name] == trajectories * channels * 8, name
    assert sizes["block_mean"] == trajectories * blocks * channels * 8
    assert total == (
        3 * trajectories * channels * 8
        + trajectories * blocks * channels * 8
        + blocks * 8
        + 2 * channels * 8
        + 4 * 8
    )
    # 672 B per trajectory at A=12, K=4 (288 B of sums/means/integrals plus
    # 384 B of segment means), not the 480 B the pre-M7a budget claimed.
    assert 3 * channels * 8 + blocks * channels * 8 == 672
    assert channels * 8 + blocks * channels * 8 == 480
    estimate = _estimate(
        analyser, n_traj=4, total_n_traj=4, n_channels=12
    )
    assert estimate.product_host_bytes == total


def test_the_eleven_bias_scenario_was_understated_by_one_triad_per_trajectory():
    """11 points x 2304 trajectories x 2 arrays x 12 channels x 8 B = 4.87 MB."""
    missing_per_trajectory = 2 * 12 * 8
    assert 11 * 2304 * missing_per_trajectory == 4_866_048
    megabytes = 11 * 2304 * missing_per_trajectory / 1_000_000
    assert megabytes == pytest.approx(4.87, abs=0.01)
