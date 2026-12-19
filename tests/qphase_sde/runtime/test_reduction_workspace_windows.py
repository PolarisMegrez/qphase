"""M10a P1-1/P1-3: the window bound is ``time_chunk_samples`` on both paths.

Two facts are fixed here:

* the generic workspace of a node is billed from the node's **own** trajectory
  batch and delivery capacity, never from the planning schema's point total
  (P1-1): the reduction description carries the rule and its parameters, the
  resolved :class:`AnalyserWorkspaceRequest` carries the numbers;
* ``time_chunk_samples`` is the largest number of anchors one backend operation
  folds — for the generated kernel (per point and batched) and for the generic
  fold alike — while the statistical segment boundaries stay each plugin's own
  grid (P1-3).

A configuration change of ``time_chunk_samples`` must not change a published
product, and neither may the width of one delivery.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerSchema,
)
from qphase_sde.numerics.reduction_cuda import forced_reduction_implementation
from qphase_sde.runtime.streaming import forced_batched_delivery

from tests.conftest import cuda_available

from .test_tile_batched_dispatch import (
    DT,
    _close_payload,
    _compiled,
    _drive,
    _payload,
)

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)


def _readout(modes: int = 3, lag: int = 1) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for k in range(modes):
        for part in ("real", "imag"):
            out[f"left_{k}_{part}"] = [
                dict(
                    factors=[dict(mode=0, conjugate=True), dict(mode=k, lag=lag)],
                    scale=1.0,
                    part=part,
                )
            ]
            out[f"delta_{k}_{part}"] = [
                dict(
                    factors=[dict(mode=0, conjugate=True), dict(mode=k, lag=lag)],
                    scale=1.0,
                    part=part,
                ),
                dict(
                    factors=[dict(mode=0, conjugate=True), dict(mode=k, lag=0)],
                    scale=-1.0,
                    part=part,
                ),
            ]
    return out


def _statistics(*, chunk_samples: int, blocks: int = 4):
    return TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables=_readout(),
            time_blocks=blocks,
            time_chunk_samples=int(chunk_samples),
        )
    )


# ---------------------------------------------------------------------------
# P1-1: the node's own batch and delivery capacity decide the generic workspace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plugin", ["moment", "trajectory"])
def test_the_generic_workspace_follows_the_node_batch_and_delivery(plugin):
    if plugin == "moment":
        analyser = MomentStatisticsAnalyser(
            MomentStatisticsConfig(
                modes=[0, 1, 2],
                time_blocks=4,
                min_block_samples=2,
                time_chunk_samples=32,
            )
        )
        channels = 3
        covariance = False
    else:
        analyser = _statistics(chunk_samples=32)
        channels = 12
        covariance = False
    # The planning schema describes the whole point (640 trajectories) and the
    # complete record; the resolved request describes the physical batch (128)
    # and one delivery (48 samples).
    schema = TimeConsumerSchema(
        label="node",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=640,
        dt=DT,
        t0=0.0,
        planned_samples=8193,
        statistical_blocks=4,
    )
    spec = analyser.reduction_spec(schema)
    facts = spec.to_dict()["facts"]
    assert "generic_scratch_bytes" not in facts
    rule = facts["generic_workspace_rule"]
    assert rule["reference_n_traj"] == 640
    assert rule["window_samples"] == 32

    request = AnalyserWorkspaceRequest(
        trajectory_bytes=128 * 48 * 3 * 16,
        n_traj=128,
        saved_samples=8193,
        n_channels=channels,
        real_itemsize=8,
        backend_name="numpy",
        total_n_traj=640,
        chunk_samples=48,
        time_streamed=True,
        reduction=spec.to_dict(),
    )
    estimate = analyser.workspace(request)
    window = min(32, 48)
    if plugin == "moment":
        expected = 128 * window * channels * 8 * 4
    else:
        expected = 128 * (
            window * channels * 8
            + window * channels * 8
            + channels * channels * 8 * (4 if covariance else 1)
        )
    assert estimate.host_bytes == expected
    # The description's own reference figure is the planning schema's, not the
    # node's bill: they differ by exactly batch and delivery capacity.
    assert estimate.host_bytes != rule["reference_bytes"]


@pytest.mark.parametrize("plugin", ["moment", "trajectory"])
def test_a_smaller_batch_bills_less_than_the_point_total(plugin):
    """52 scan points of 640 trajectories bill one batch of 128."""
    analyser = (
        MomentStatisticsAnalyser(
            MomentStatisticsConfig(
                modes=[0, 1, 2], time_blocks=4, min_block_samples=2,
                time_chunk_samples=128,
            )
        )
        if plugin == "moment"
        else _statistics(chunk_samples=128)
    )
    channels = 3 if plugin == "moment" else 12
    schema = TimeConsumerSchema(
        label="node",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=640,
        dt=DT,
        t0=0.0,
        planned_samples=8193,
        statistical_blocks=4,
    )
    reduction = analyser.reduction_spec(schema).to_dict()

    def estimate(n_traj):
        return analyser.workspace(
            AnalyserWorkspaceRequest(
                trajectory_bytes=n_traj * 128 * 3 * 16,
                n_traj=n_traj,
                saved_samples=8193,
                n_channels=channels,
                real_itemsize=8,
                backend_name="numpy",
                total_n_traj=640,
                chunk_samples=128,
                time_streamed=True,
                reduction=reduction,
            )
        ).host_bytes

    one_batch = estimate(128)
    whole_point = estimate(640)
    assert one_batch * 5 == whole_point


# ---------------------------------------------------------------------------
# P1-3: time_chunk_samples windows both implementations
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_trajectory_product_does_not_depend_on_the_fold_window():
    """One delivery, several segment boundaries, three window widths."""
    import cupy as cp

    rng = np.random.default_rng(21)
    points, n_traj, n_modes, n_samples = 2, 3, 3, 48
    record = (
        rng.standard_normal((points * n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((points * n_traj, n_samples, n_modes))
    ) * 0.4
    # Four statistical segments over 47 anchors: the delivery crosses three
    # segment boundaries at once.
    bounds = [(0, 7), (7, 19), (19, 31), (31, n_samples)]
    payloads = {}
    for window in (4, 17, 512):
        analyser = _statistics(chunk_samples=window, blocks=4)
        compiled = (
            _compiled(analyser, "statistics", modes=(0, 1, 2), planned=n_samples,
                      n_traj=n_traj),
        )
        with forced_reduction_implementation("cupy_fused"):
            with forced_batched_delivery("tile"):
                products = _drive(
                    compiled,
                    cp.asarray(record),
                    bounds=bounds,
                    points=tuple(range(points)),
                    n_traj=n_traj,
                )
        payloads[window] = [_payload(entry) for entry in products["statistics"]]
    for row in range(points):
        _close_payload(payloads[4][row], payloads[512][row], rtol=1e-11, atol=1e-13)
        _close_payload(payloads[17][row], payloads[512][row], rtol=1e-11, atol=1e-13)


@requires_cuda
def test_the_pointwise_trajectory_entry_windows_like_the_batched_one():
    """Both entries share ``time_chunk_samples`` and publish the same product."""
    import cupy as cp

    rng = np.random.default_rng(22)
    n_traj, n_modes, n_samples = 3, 3, 40
    record = (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.4
    bounds = [(0, 5), (5, 13), (13, 27), (27, n_samples)]
    analyser = _statistics(chunk_samples=6, blocks=4)
    compiled = (
        _compiled(analyser, "statistics", modes=(0, 1, 2), planned=n_samples,
                  n_traj=n_traj),
    )
    with forced_reduction_implementation("cupy_fused"):
        with forced_batched_delivery("point"):
            point = _drive(
                compiled,
                cp.asarray(record),
                bounds=bounds,
                points=(0,),
                n_traj=n_traj,
            )
        with forced_batched_delivery("tile"):
            tiled = _drive(
                compiled,
                cp.asarray(record),
                bounds=bounds,
                points=(0,),
                n_traj=n_traj,
            )
    _close_payload(
        _payload(point["statistics"][0]),
        _payload(tiled["statistics"][0]),
        rtol=1e-11,
        atol=1e-13,
    )


@requires_cuda
def test_the_generic_trajectory_fold_windows_the_same_way():
    """The generic streaming fold reduces the same windows as the kernel."""
    import cupy as cp

    rng = np.random.default_rng(23)
    n_traj, n_modes, n_samples = 3, 3, 36
    record = (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.4
    bounds = [(0, 6), (6, 15), (15, 24), (24, n_samples)]
    outputs = {}
    for window in (5, 256):
        analyser = _statistics(chunk_samples=window, blocks=4)
        compiled = (
            _compiled(analyser, "statistics", modes=(0, 1, 2), planned=n_samples,
                      n_traj=n_traj),
        )
        with forced_reduction_implementation("generic"):
            with forced_batched_delivery("point"):
                products = _drive(
                    compiled,
                    cp.asarray(record),
                    bounds=bounds,
                    points=(0,),
                    n_traj=n_traj,
                )
        outputs[window] = _payload(products["statistics"][0])
    _close_payload(outputs[5], outputs[256], rtol=1e-12, atol=1e-14)


@requires_cuda
def test_a_moment_delivery_spanning_several_segments_keeps_its_windows():
    """The moment tile keeps both its window bound and its segment grid."""
    import cupy as cp

    rng = np.random.default_rng(24)
    points, n_traj, n_modes, n_samples = 2, 3, 3, 44
    record = (
        rng.standard_normal((points * n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((points * n_traj, n_samples, n_modes))
    ) * 0.5
    bounds = [(0, 9), (9, 20), (20, n_samples)]
    payloads = {}
    for window in (5, 1024):
        analyser = MomentStatisticsAnalyser(
            MomentStatisticsConfig(
                modes=[0, 1, 2],
                time_blocks=4,
                min_block_samples=2,
                time_chunk_samples=window,
            )
        )
        compiled = (
            _compiled(analyser, "moments", modes=(0, 1, 2), planned=n_samples,
                      n_traj=n_traj),
        )
        with forced_reduction_implementation("cupy_fused"):
            with forced_batched_delivery("tile"):
                products = _drive(
                    compiled,
                    cp.asarray(record),
                    bounds=bounds,
                    points=tuple(range(points)),
                    n_traj=n_traj,
                )
        payloads[window] = [_payload(entry) for entry in products["moments"]]
    for row in range(points):
        _close_payload(payloads[5][row], payloads[1024][row], rtol=1e-12, atol=1e-14)


def test_the_pointwise_generic_consumer_reduces_the_same_product():
    """One numpy streaming pass, windowed by ``time_chunk_samples``."""
    from qphase.backend.numpy_backend import NumpyBackend
    from qphase_sde.contracts.streaming import time_consumer_support
    from qphase_sde.runtime.streaming import CompiledTimeConsumer, TimeConsumerSchedule

    rng = np.random.default_rng(25)
    n_traj, n_modes, n_samples = 4, 3, 33
    record = (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.3
    products = []
    for window in (4, 33):
        analyser = MomentStatisticsAnalyser(
            MomentStatisticsConfig(
                modes=[0, 1, 2],
                time_blocks=3,
                min_block_samples=2,
                time_chunk_samples=window,
            )
        )
        schema = TimeConsumerSchema(
            label="moments",
            modes=(0, 1, 2),
            dtype="complex128",
            n_traj=n_traj,
            dt=DT,
            t0=0.0,
            planned_samples=n_samples,
            statistical_blocks=3,
        )
        support = time_consumer_support(analyser, label="moments", schema=schema)
        assert support is not None
        compiled = CompiledTimeConsumer(
            node_id="analyser.moments",
            label="moments",
            output_name="moments",
            consumer=support.consumer,
            declaration=support.declaration,
            capabilities=support.capabilities,
            columns=(0, 1, 2),
            modes=(0, 1, 2),
            recorded_channels=3,
            input_modes=(0, 1, 2),
            input_dtype="complex128",
            planned_samples=n_samples,
            input_samples=n_samples,
            history_capacity=0,
            anchor_lag_samples=0,
            output_modes=(),
            output_dtype=None,
            output_samples=0,
        )
        schedule = TimeConsumerSchedule(
            (compiled,),
            plan=SimpleNamespace(),
            backend=NumpyBackend(),
            point_indices=(0,),
            n_traj_per_point=n_traj,
            dt=DT,
            t0=0.0,
            planned_samples=n_samples,
            dtype="complex128",
            trajectory_start=0,
        )
        for index, (start, stop) in enumerate([(0, 11), (11, 22), (22, n_samples)]):
            schedule.consume(
                TimeChunk(
                    samples=record[:, start:stop, :],
                    modes=(0, 1, 2),
                    sample_start=start,
                    sample_stop=stop,
                    t0=start * DT,
                    dt=DT,
                    valid_length=stop - start,
                    end=TimeChunkEnd(
                        final=index == 2,
                        steps_completed=n_samples,
                        total_steps=n_samples,
                        valid_samples=n_samples,
                    ),
                    sequence=index,
                    point_index=0,
                    trajectory_start=0,
                    step_range=(start, stop),
                )
            )
        products.append(
            _payload(
                schedule.finalize(
                    TimeChunkEnd(
                        final=True,
                        steps_completed=n_samples,
                        total_steps=n_samples,
                        valid_samples=n_samples,
                    )
                )["moments"][0]
            )
        )
        schedule.release()
    _close_payload(products[0], products[1], rtol=1e-12, atol=1e-14)
