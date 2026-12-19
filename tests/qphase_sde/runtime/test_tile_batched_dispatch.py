"""M10: same-plugin batched dispatch across the scan points of a tile (§5.1).

These tests drive the real :class:`TimeConsumerSchedule` and the real two
producers on a CUDA device with synthetic records, so the batched tile entry
is exercised without an integration pass: the same fixed record is handed to
the batched tile schedule, to the original per-point schedule (forced
``generic``) and to an independent NumPy expression. Covered facts:

* A1: per-trajectory and per-segment agreement of both plugins with N and
  N+1 sample grids, bounded history, tail chunks and strongly cancelling
  samples;
* A2: non-paper modes, channel reordering/selection, longer lags and a
  third-party consumer without the new interface;
* A3: launch counts independent of the scan point count, per-point validation
  of missing/crossed/duplicated points and blocks, and a mixed graph whose
  shared transform is evaluated once;
* A4: the declared state bytes match the real arrays leaf by leaf;
* A5: a mid-stream checkpoint/restore continues the same products.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
    block_boundaries,
)
from qphase_sde.contracts.analyser import TimeStreamingDeclaration
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
    TimeConsumerSchema,
    TimeTileChunk,
    time_consumer_support,
)
from qphase_sde.numerics.multitime import compile_multitime, evaluate_multitime
from qphase_sde.numerics.reduction_cuda import (
    forced_reduction_implementation,
    reduction_launch_counts,
    reset_reduction_launch_counts,
)
from qphase_sde.runtime.streaming import (
    CompiledTimeConsumer,
    StreamedPlanUnavailableError,
    TimeConsumerSchedule,
    batched_dispatch_counts,
    forced_batched_delivery,
    point_dispatch_counts,
    reset_batched_dispatch_counts,
)

from tests.conftest import cuda_available

from ..conftest import product_payload

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

DT = 0.5
RTOL = 1e-10
ATOL = 1e-12


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _moment(modes=(0, 1, 2), *, blocks=4, min_block=2):
    return MomentStatisticsAnalyser(
        MomentStatisticsConfig(
            modes=list(modes) if modes is not None else None,
            time_blocks=int(blocks),
            min_block_samples=int(min_block),
        )
    )


def _trajectory(observables, *, blocks=4):
    return TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=int(blocks))
    )


def _readout(j=1, modes=3, *, lag=1, parts=("real", "imag"), scale=1.0):
    outputs: dict[str, list[dict]] = {}
    for k in range(modes):
        for part in parts:
            outputs[f"left_{k}_{part}"] = [
                dict(
                    factors=[dict(mode=j, conjugate=True), dict(mode=k, lag=lag)],
                    scale=scale,
                    part=part,
                )
            ]
            outputs[f"delta_{k}_{part}"] = [
                dict(
                    factors=[dict(mode=j, conjugate=True), dict(mode=k, lag=lag)],
                    scale=scale,
                    part=part,
                ),
                dict(
                    factors=[dict(mode=j, conjugate=True), dict(mode=k, lag=0)],
                    scale=-scale,
                    part=part,
                ),
            ]
    return outputs


def _compiled(
    analyser,
    label,
    *,
    modes,
    planned,
    n_traj,
    input_modes=None,
    history_capacity=None,
):
    input_modes = tuple(modes) if input_modes is None else tuple(input_modes)
    schema = TimeConsumerSchema(
        label=label,
        modes=tuple(modes),
        dtype="complex128",
        n_traj=int(n_traj),
        dt=DT,
        t0=0.0,
        planned_samples=int(planned),
        statistical_blocks=int(getattr(analyser.config, "time_blocks", 1)),
    )
    support = time_consumer_support(analyser, label=label, schema=schema)
    assert support is not None
    if history_capacity is None:
        holds = bool(
            support.capabilities.retains_history
            or support.capabilities.max_lookahead_samples > 0
        )
        history_capacity = (
            1
            + max(
                int(support.capabilities.max_history_samples),
                int(support.capabilities.max_lookahead_samples),
            )
            if holds
            else 0
        )
    return CompiledTimeConsumer(
        node_id=f"analyser.{label}",
        label=label,
        output_name=label,
        consumer=support.consumer,
        declaration=support.declaration,
        capabilities=support.capabilities,
        columns=tuple(range(len(modes))),
        modes=tuple(modes),
        recorded_channels=len(input_modes),
        input_modes=input_modes,
        input_dtype="complex128",
        planned_samples=int(planned),
        input_samples=int(planned),
        history_capacity=int(history_capacity),
        anchor_lag_samples=int(support.capabilities.max_lookahead_samples),
        output_modes=(),
        output_dtype=None,
        output_samples=0,
    )


def _chunk_data(
    data,
    *,
    columns,
    modes,
    source_modes,
    start,
    stop,
    sequence,
    final,
    valid_samples=None,
    point_indices=None,
    t0=None,
):
    return TimeTileChunk(
        samples=data[:, start:stop, :],
        modes=tuple(modes),
        columns=tuple(columns),
        source_modes=tuple(source_modes),
        point_indices=(
            (0,) if point_indices is None else tuple(point_indices)
        ),
        sample_start=int(start),
        sample_stop=int(stop),
        t0=float(start * DT) if t0 is None else float(t0),
        dt=DT,
        valid_length=int(stop - start),
        end=TimeChunkEnd(
            final=bool(final),
            steps_completed=int(stop),
            total_steps=int(valid_samples or stop),
            valid_samples=int(valid_samples or stop),
        ),
        sequence=int(sequence),
        trajectory_start=0,
        step_range=(int(start), int(stop)),
    )


def _payload(product):
    if isinstance(product, dict):
        product = next(iter(product.values()))
    return product_payload(product)


def _close_value(left, right, *, key, rtol, atol):
    if isinstance(left, dict) or isinstance(right, dict):
        assert set(left) == set(right), key
        for sub in left:
            _close_value(
                left[sub], right[sub], key=f"{key}.{sub}", rtol=rtol, atol=atol
            )
        return
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        assert len(left) == len(right), key
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _close_value(a, b, key=f"{key}[{index}]", rtol=rtol, atol=atol)
        return
    a = np.asarray(left)
    b = np.asarray(right)
    if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
        if a.dtype.kind == "b" or b.dtype.kind == "b":
            assert np.array_equal(a, b), key
        else:
            np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=key)
    else:
        assert repr(a.tolist()) == repr(b.tolist()), key


def _close_payload(left, right, *, rtol=RTOL, atol=ATOL):
    shared = [key for key in left if key in right]
    assert shared, "no shared leaves"
    for key in shared:
        _close_value(left[key], right[key], key=key, rtol=rtol, atol=atol)


def _drive(
    compiled,
    data,
    *,
    bounds,
    points,
    n_traj,
    backend=None,
    columns=None,
    source_modes=None,
    modes=None,
    planned=None,
    forced=None,
    restore_at=None,
    base_planned=None,
):
    """Drive one schedule over one point-major record and return products."""
    backend = CuPyBackend() if backend is None else backend
    if str(getattr(backend, "name", backend)) == "cupy":
        import cupy as cp

        if not isinstance(data, cp.ndarray):
            data = cp.asarray(data)
    P = len(points)
    planned = int(planned if planned is not None else (bounds[-1][1] if bounds else 0))
    modes = (
        tuple(compiled[0].modes) if modes is None else tuple(modes)
    )
    columns = (
        tuple(range(len(modes))) if columns is None else tuple(columns)
    )
    source_modes = (
        tuple(compiled[0].input_modes)
        if source_modes is None
        else tuple(source_modes)
    )

    def make_schedule():
        return TimeConsumerSchedule(
            compiled,
            plan=SimpleNamespace(),
            backend=backend,
            point_indices=tuple(points),
            n_traj_per_point=int(n_traj),
            dt=DT,
            t0=0.0,
            planned_samples=int(planned),
            dtype="complex128",
            trajectory_start=0,
        )

    schedule = make_schedule()
    if base_planned is not None:
        pass
    products = None
    for index, (start, stop) in enumerate(bounds):
        final = index == len(bounds) - 1
        chunk = _chunk_data(
            data,
            columns=columns,
            modes=modes,
            source_modes=source_modes,
            start=start,
            stop=stop,
            sequence=index,
            final=final,
            valid_samples=stop,
            point_indices=tuple(range(P)),
        )
        schedule.consume_tile(chunk)
        if restore_at is not None and index + 1 == restore_at:
            payload = schedule.checkpoint_states()
            schedule.release()
            schedule = make_schedule()
            schedule.restore_states(payload)
    end = TimeChunkEnd(
        final=True,
        steps_completed=int(bounds[-1][1]),
        total_steps=int(planned),
        valid_samples=int(bounds[-1][1]),
    )
    products = schedule.finalize(end)
    schedule.release()
    return products


def _point_payloads(products, label, points):
    """Per-point payloads from a schedule's finalize result."""
    entries = products[label]
    out = []
    for index, point in enumerate(points):
        del point
        out.append(_payload(entries[index]))
    return out


def _generic_point_payloads(
    compiled,
    data,
    *,
    bounds,
    points,
    n_traj,
    columns=None,
    modes=None,
    source_modes=None,
    planned,
):
    """Run the per-point generic path on every point of the tile."""
    out = []
    for row in range(len(points)):
        subset = data[row * n_traj : (row + 1) * n_traj]
        with forced_reduction_implementation("generic"):
            products = _drive(
                compiled,
                subset,
                bounds=bounds,
                points=(0,),
                n_traj=n_traj,
                columns=columns,
                source_modes=source_modes,
                modes=modes,
                planned=planned,
            )
        out.append(_payload(products[compiled[0].label][0]))
    return out


# ---------------------------------------------------------------------------
# A1: scientific consistency
# ---------------------------------------------------------------------------


@requires_cuda
def test_moment_tile_matches_numpy_and_the_generic_path_for_n_and_n_plus_one():
    """P=3 points share one tiled record; every point is independent."""
    rng = np.random.default_rng(17)
    P, B, n_modes = 3, 4, 3
    for n_samples in (48, 49):  # N+1 and N sample grids
        data = (
            rng.standard_normal((P * B, n_samples, n_modes))
            + 1j * rng.standard_normal((P * B, n_samples, n_modes))
        ) * 0.55
        analyser = _moment((0, 1, 2), blocks=4, min_block=2)
        compiled = (
            _compiled(
                analyser,
                "moments",
                modes=(0, 1, 2),
                planned=n_samples,
                n_traj=B,
            ),
        )
        bounds = [
            (0, 1),
            (1, 7),
            (7, min(19, n_samples)),
            (min(19, n_samples), min(33, n_samples)),
            (min(33, n_samples), n_samples),
        ]
        reset_batched_dispatch_counts()
        reset_reduction_launch_counts()
        products = _drive(
            compiled,
            data,
            bounds=bounds,
            points=tuple(range(P)),
            n_traj=B,
            planned=n_samples,
        )
        tile_launches = reduction_launch_counts()
        assert batched_dispatch_counts()["moments"] == len(bounds)
        assert point_dispatch_counts().get("moments", 0) == 0
        assert tile_launches and all(k.startswith("moment:") for k in tile_launches)
        generic = _generic_point_payloads(
            compiled,
            data,
            bounds=bounds,
            points=tuple(range(P)),
            n_traj=B,
            planned=n_samples,
        )
        for row in range(P):
            point_data = data[row * B : (row + 1) * B]
            intensity = np.abs(point_data) ** 2
            expected_sum = intensity.sum(axis=1)
            expected_prod = np.einsum("rti,rtj->rij", intensity, intensity)
            boundaries = block_boundaries(n_samples, 4)
            reference = {
                "per_trajectory_occupation": expected_sum / n_samples,
                "per_trajectory_occupation_product": expected_prod / n_samples,
            }
            tile_payload = _payload(products["moments"][row])
            _close_payload(tile_payload, generic[row])
            np.testing.assert_allclose(
                tile_payload["per_trajectory_occupation"],
                reference["per_trajectory_occupation"],
                rtol=RTOL,
                atol=ATOL,
            )
            np.testing.assert_allclose(
                tile_payload["per_trajectory_occupation_product"],
                reference["per_trajectory_occupation_product"],
                rtol=RTOL,
                atol=ATOL,
            )
            counts = np.asarray(tile_payload["time_blocks"]["stop_index"]) - np.asarray(
                tile_payload["time_blocks"]["start_index"]
            )
            expected_counts = np.diff(boundaries)
            np.testing.assert_array_equal(counts, expected_counts)


@requires_cuda
def test_trajectory_tile_matches_numpy_history_and_tail_deliveries():
    """The batched delayed-product reduction reads history across chunks."""
    rng = np.random.default_rng(23)
    P, B, n_modes = 2, 3, 3
    n_samples = 61
    data = (
        rng.standard_normal((P * B, n_samples, n_modes))
        + 1j * rng.standard_normal((P * B, n_samples, n_modes))
    ) * 0.55
    analyser = _trajectory(_readout(1, 3, lag=1), blocks=4)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    # A one-sample first chunk, a two-sample second chunk, a chunk longer
    # than the plain segment grid and a tail shorter than a chunk.
    bounds = [(0, 1), (1, 2), (2, 5), (5, 18), (18, 37), (37, 56), (56, 61)]
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    config = analyser.config_of()
    for row in range(P):
        point = data[row * B : (row + 1) * B]
        c = compile_multitime(config.observables, stream_modes=[0, 1, 2])
        values = evaluate_multitime(c, point)
        anchors = values.shape[1]
        assert anchors == n_samples - 1
        boundaries = block_boundaries(anchors, 4)
        reference = {
            "per_trajectory_sum": values.sum(axis=1),
            "per_trajectory_mean": values.mean(axis=1),
            "block_mean": np.stack(
                [
                    values[:, int(boundaries[k]) : int(boundaries[k + 1]), :]
                    .mean(axis=1)
                    for k in range(4)
                ],
                axis=1,
            ),
        }
        tile_payload = _payload(products["observables"][row])
        _close_payload(tile_payload, generic[row])
        np.testing.assert_allclose(
            tile_payload["per_trajectory_sum"],
            reference["per_trajectory_sum"],
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            tile_payload["block_mean"],
            reference["block_mean"],
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_array_equal(
            np.asarray(tile_payload["block_count"]), np.diff(boundaries)
        )


@requires_cuda
def test_a_strongly_cancelling_difference_channel_stays_accurate_in_a_tile():
    """A near-constant record with a large cancellation in the delta channel."""
    rng = np.random.default_rng(29)
    P, B, n_samples = 2, 3, 73
    base = np.ones((P * B, n_samples, 3), dtype=np.complex128) * 1.0e3
    perturb = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 1e-6
    data = base + perturb
    # Only the delta channel (lag 1 minus lag 0) strongly cancels.
    observables = {
        "delta_real": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            ),
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=0)],
                scale=-1.0,
                part="real",
            ),
        ]
    }
    analyser = _trajectory(observables, blocks=4)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 9), (9, 34), (34, n_samples)]
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    config = analyser.config_of()
    for row in range(P):
        point = data[row * B : (row + 1) * B]
        c = compile_multitime(config.observables, stream_modes=[0, 1, 2])
        reference = evaluate_multitime(c, point).sum(axis=1)
        tile_payload = _payload(products["observables"][row])
        assert np.asarray(tile_payload["per_trajectory_sum"]).shape == (
            B,
            1,
        )
        # This is the V1 strong-cancellation tolerance for the readout Y.
        np.testing.assert_allclose(
            tile_payload["per_trajectory_sum"],
            reference,
            rtol=1e-9,
            atol=1e-8,
        )
        _close_payload(tile_payload, generic[row], rtol=1e-9, atol=1e-8)


# ---------------------------------------------------------------------------
# A2: generality
# ---------------------------------------------------------------------------


@requires_cuda
def test_explicit_mode_subset_and_reordering_in_a_tile_uses_the_columns():
    """Selected modes (2, 0) read the record columns without copying."""
    rng = np.random.default_rng(31)
    P, B, n_samples = 2, 3, 41
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 0.4
    analyser = _moment((2, 0), blocks=3, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(2, 0),
            input_modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 12), (12, 27), (27, n_samples)]
    reset_batched_dispatch_counts()
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        columns=(2, 0),
        source_modes=(0, 1, 2),
        modes=(2, 0),
        planned=n_samples,
    )
    assert batched_dispatch_counts()["moments"] == len(bounds)
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        columns=(2, 0),
        source_modes=(0, 1, 2),
        modes=(2, 0),
        planned=n_samples,
    )
    for row in range(P):
        point = data[row * B : (row + 1) * B][:, :, [2, 0]]
        intensity = np.abs(np.asarray(point)) ** 2
        tile_payload = _payload(products["moments"][row])
        assert list(tile_payload["modes"]) == [2, 0]
        np.testing.assert_allclose(
            tile_payload["per_trajectory_occupation"],
            intensity.sum(axis=1) / n_samples,
            rtol=RTOL,
            atol=ATOL,
        )
        _close_payload(tile_payload, generic[row])


@requires_cuda
def test_non_paper_modes_longer_lag_and_three_factor_products_are_batched():
    """Non-paper structure still takes the tile path and matches NumPy."""
    rng = np.random.default_rng(37)
    P, B, n_samples = 2, 2, 53
    data = (
        rng.standard_normal((P * B, n_samples, 4))
        + 1j * rng.standard_normal((P * B, n_samples, 4))
    ) * 0.4
    observables = {
        "triple": [
            dict(
                factors=[
                    dict(mode=3, conjugate=True),
                    dict(mode=1, lag=2),
                    dict(mode=0, lag=0),
                ],
                scale=-0.75,
                part="real",
            ),
            dict(
                factors=[
                    dict(mode=3, conjugate=True),
                    dict(mode=1, lag=2),
                ],
                scale=1.25,
                part="imag",
            ),
        ]
    }
    analyser = _trajectory(observables, blocks=3)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1, 2, 3),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 5), (5, 21), (21, 44), (44, n_samples)]
    reset_reduction_launch_counts()
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    launches = reduction_launch_counts()
    assert launches and all(k.startswith("multitime:") for k in launches)
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    config = analyser.config_of()
    for row in range(P):
        point = data[row * B : (row + 1) * B]
        c = compile_multitime(config.observables, stream_modes=[0, 1, 2, 3])
        reference = evaluate_multitime(c, point).sum(axis=1)
        tile_payload = _payload(products["observables"][row])
        np.testing.assert_allclose(
            tile_payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
        )
        _close_payload(tile_payload, generic[row])


@requires_cuda
def test_an_unsupported_structure_falls_back_to_the_point_schedule():
    """``abs`` projection is a declared fallback, never a silent batch."""
    rng = np.random.default_rng(41)
    P, B, n_samples = 2, 2, 32
    data = (
        rng.standard_normal((P * B, n_samples, 2))
        + 1j * rng.standard_normal((P * B, n_samples, 2))
    )
    observables = {
        "modulus": [
            dict(
                factors=[dict(mode=0), dict(mode=1, lag=1)],
                scale=1.0,
                part="abs",
            )
        ]
    }
    analyser = _trajectory(observables, blocks=2)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 16), (16, n_samples)]
    reset_batched_dispatch_counts()
    reset_reduction_launch_counts()
    import cupy as cp

    data = cp.asarray(data)
    schedule = TimeConsumerSchedule(
        compiled,
        plan=SimpleNamespace(),
        backend=CuPyBackend(),
        point_indices=(0, 1),
        n_traj_per_point=B,
        dt=DT,
        t0=0.0,
        planned_samples=n_samples,
        dtype="complex128",
        trajectory_start=0,
    )
    assert schedule.batch_fallback_reasons["analyser.observables"] == (
        "projection_not_generated:abs"
    )
    assert not schedule._tile_states
    products = []
    for index, (start, stop) in enumerate(bounds):
        chunk = _chunk_data(
            data,
            columns=(0, 1),
            modes=(0, 1),
            source_modes=(0, 1),
            start=start,
            stop=stop,
            sequence=index,
            final=index == len(bounds) - 1,
            point_indices=(0, 1),
        )
        schedule.consume_tile(chunk)
    end = TimeChunkEnd(
        final=True,
        steps_completed=n_samples,
        total_steps=n_samples,
        valid_samples=n_samples,
    )
    products = schedule.finalize(end)
    schedule.release()
    assert batched_dispatch_counts().get("observables", 0) == 0
    assert point_dispatch_counts()["observables"] == 2 * len(bounds)
    assert reduction_launch_counts() == {}
    assert len(products["observables"]) == P


def test_a_third_party_consumer_keeps_the_point_schedule():
    """A consumer without prepare_tile/consume_tile runs per point unchanged."""
    backend = NumpyBackend()

    class ThirdParty:
        def capabilities(self):
            return TimeConsumerCapabilities(
                kind="time_reduction",
                bounded_state=True,
                supports_restore=True,
            )

        def prepare(self, schema, plan, backend):
            del plan
            return {"n": 0, "total": None}

        def consume(self, chunk, state, context):
            del context
            values = chunk.samples.sum(axis=1)
            state["total"] = (
                values if state["total"] is None else state["total"] + values
            )
            state["n"] += int(chunk.n_new)

        def finalize(self, state, end):
            del end
            return {"sum": state["total"], "n": int(state["n"])}

        def checkpoint(self, state):
            return {"n": state["n"]}

        def restore(self, snapshot, plan, backend):
            del plan, backend
            return {"n": int(snapshot["n"]), "total": None}

    consumer = ThirdParty()
    compiled = CompiledTimeConsumer(
        node_id="analyser.third",
        label="third",
        output_name="third",
        consumer=consumer,
        declaration=TimeStreamingDeclaration(real_channels=2),
        capabilities=consumer.capabilities(),
        columns=(0, 1),
        modes=(0, 1),
        recorded_channels=2,
        input_modes=(0, 1),
        input_dtype="complex128",
        planned_samples=12,
        input_samples=12,
        history_capacity=0,
        output_modes=(),
        output_dtype=None,
        output_samples=0,
    )
    data = np.ones((4, 12, 2), dtype=np.complex128) * (1 + 1j)
    reset_batched_dispatch_counts()
    with forced_batched_delivery(None):
        schedule = TimeConsumerSchedule(
            (compiled,),
            plan=SimpleNamespace(),
            backend=backend,
            point_indices=(0, 1),
            n_traj_per_point=2,
            dt=DT,
            t0=0.0,
            planned_samples=12,
            dtype="complex128",
            trajectory_start=0,
        )
        assert schedule.batch_fallback_reasons["analyser.third"] == (
            "not_a_batchable_root"
        )
        for index, (start, stop) in enumerate([(0, 5), (5, 12)]):
            schedule.consume_tile(
                _chunk_data(
                    data,
                    columns=(0, 1),
                    modes=(0, 1),
                    source_modes=(0, 1),
                    start=start,
                    stop=stop,
                    sequence=index,
                    final=index == 1,
                    point_indices=(0, 1),
                )
            )
        products = schedule.finalize(
            TimeChunkEnd(
                final=True,
                steps_completed=12,
                total_steps=12,
                valid_samples=12,
            )
        )
        schedule.release()
    assert point_dispatch_counts()["third"] == 2 * 2
    assert batched_dispatch_counts() == {}
    assert len(products["third"]) == 2
    for point in range(2):
        assert float(np.asarray(products["third"][point]["n"])) == 12
        np.testing.assert_allclose(
            np.asarray(products["third"][point]["sum"]),
            data[point * 2 : (point + 1) * 2].sum(axis=1),
        )


# ---------------------------------------------------------------------------
# A3: batched scheduling, tails and mixed graphs
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_batched_call_count_does_not_grow_with_the_point_count():
    """The same chunk geometry launches once per segment, not once per point."""
    rng = np.random.default_rng(43)
    n_modes, n_samples = 3, 41
    bounds = [(0, 13), (13, 29), (29, n_samples)]
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=3,
        ),
    )
    counts = {}
    for P in (1, 3):
        B = 3
        data = (
            rng.standard_normal((P * B, n_samples, n_modes))
            + 1j * rng.standard_normal((P * B, n_samples, n_modes))
        )
        reset_reduction_launch_counts()
        reset_batched_dispatch_counts()
        _drive(
            compiled,
            data,
            bounds=bounds,
            points=tuple(range(P)),
            n_traj=B,
            planned=n_samples,
        )
        counts[P] = (
            sum(reduction_launch_counts().values()),
            batched_dispatch_counts()["moments"],
            point_dispatch_counts().get("moments", 0),
        )
    # Same segments and chunks on the same sample grid: the launch count per
    # delivery is independent of how many points share the tile.
    assert counts[1][0] == counts[3][0] > 0
    assert counts[3][1] == len(bounds)
    assert counts[3][2] == 0


@requires_cuda
def test_forced_point_delivery_matches_the_tile_and_transfers_every_point():
    rng = np.random.default_rng(47)
    P, B, n_samples = 3, 3, 37
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 0.3
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 17), (17, n_samples)]
    with forced_batched_delivery("tile"):
        reset_batched_dispatch_counts()
        tile = _drive(
            compiled,
            data,
            bounds=bounds,
            points=tuple(range(P)),
            n_traj=B,
            planned=n_samples,
        )
        assert batched_dispatch_counts()["moments"] == len(bounds)
    with forced_batched_delivery("point"):
        reset_batched_dispatch_counts()
        point = _drive(
            compiled,
            data,
            bounds=bounds,
            points=tuple(range(P)),
            n_traj=B,
            planned=n_samples,
        )
        assert point_dispatch_counts()["moments"] == P * len(bounds)
    for row in range(P):
        _close_payload(_payload(tile["moments"][row]), _payload(point["moments"][row]))


@requires_cuda
def test_a_single_point_single_trajectory_and_a_strided_view_are_legal():
    rng = np.random.default_rng(53)
    n_samples = 19
    parent = (
        rng.standard_normal((1 * 1, n_samples * 2, 3))
        + 1j * rng.standard_normal((1 * 1, n_samples * 2, 3))
    )
    data = parent[:, ::2, :]  # legal non-contiguous sample-axis view
    assert not data.flags["C_CONTIGUOUS"]
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=1,
        ),
    )
    bounds = [(0, 7), (7, n_samples)]
    reset_batched_dispatch_counts()
    import cupy as cp

    parent_cp = cp.asarray(parent)
    view_cp = parent_cp[:, ::2, :]
    assert int(view_cp.strides[1]) != 3 * int(view_cp.dtype.itemsize)
    tile = _drive(
        compiled,
        view_cp,
        bounds=bounds,
        points=(0,),
        n_traj=1,
        planned=n_samples,
    )
    assert batched_dispatch_counts()["moments"] == len(bounds)
    generic = _generic_point_payloads(
        compiled,
        view_cp,
        bounds=bounds,
        points=(0,),
        n_traj=1,
        planned=n_samples,
    )
    _close_payload(_payload(tile["moments"][0]), generic[0])


@requires_cuda
def test_a_tail_batch_of_a_different_size_is_reduced_with_its_real_length():
    rng = np.random.default_rng(59)
    async_cfg = _moment((0, 1, 2), blocks=2, min_block=2)
    for n_traj in (3, 5):  # full batch and a shorter tail batch
        data = (
            rng.standard_normal((2 * n_traj, 25, 3))
            + 1j * rng.standard_normal((2 * n_traj, 25, 3))
        )
        compiled = (
            _compiled(
                async_cfg,
                "moments",
                modes=(0, 1, 2),
                planned=25,
                n_traj=n_traj,
            ),
        )
        out = _drive(
            compiled,
            data,
            bounds=[(0, 11), (11, 25)],
            points=(0, 1),
            n_traj=n_traj,
            planned=25,
        )
        for row in range(2):
            assert _payload(out["moments"][row])["per_trajectory_occupation"].shape[
                0
            ] == n_traj


@requires_cuda
def test_a_mixed_graph_delivers_one_copy_and_shared_transforms_once():
    """A batchable root next to a shared transform and its two successors."""
    rng = np.random.default_rng(61)
    P, B, n_samples = 2, 2, 20
    data = (
        rng.standard_normal((P * B, n_samples, 2))
        + 1j * rng.standard_normal((P * B, n_samples, 2))
    )

    class Doubling:
        def __init__(self):
            self.calls = 0

        def capabilities(self):
            return TimeConsumerCapabilities(
                kind="transform",
                bounded_state=True,
                supports_restore=True,
                output_dtype="complex128",
                output_modes=(0, 1),
            )

        def prepare(self, schema, plan, backend):
            del schema, plan, backend
            return {"calls": 0}

        def consume(self, chunk, state, context):
            del context
            state["calls"] += 1
            self.calls += 1
            return TimeChunk(
                samples=chunk.samples * 2,
                modes=chunk.modes,
                sample_start=chunk.sample_start,
                sample_stop=chunk.sample_stop,
                t0=chunk.t0,
                dt=chunk.dt,
                valid_length=chunk.valid_length,
                end=chunk.end,
                sequence=chunk.sequence,
                point_index=chunk.point_index,
                trajectory_start=chunk.trajectory_start,
                step_range=chunk.step_range,
                channel_names=chunk.channel_names,
                units=chunk.units,
            )

        def finalize(self, state, end):
            del state, end
            return None

        def checkpoint(self, state):
            return {"calls": state["calls"]}

        def restore(self, snapshot, plan, backend):
            del plan, backend
            return {"calls": int(snapshot["calls"])}

    class ChannelSum:
        def __init__(self, label):
            self.label = label
            self.calls = 0

        def capabilities(self):
            return TimeConsumerCapabilities(
                kind="time_reduction",
                bounded_state=True,
                supports_restore=True,
            )

        def prepare(self, schema, plan, backend):
            self.n_traj = int(schema.n_traj)
            return {"total": None, "n": 0}

        def consume(self, chunk, state, context):
            del context
            self.calls += 1
            value = chunk.samples.real.sum(axis=1)
            state["total"] = (
                value if state["total"] is None else state["total"] + value
            )
            state["n"] += int(chunk.n_new)

        def finalize(self, state, end):
            del end
            return {"sum": state["total"], "n": int(state["n"])}

        def checkpoint(self, state):
            return {"n": state["n"]}

        def restore(self, snapshot, plan, backend):
            del plan, backend
            return {"n": int(snapshot["n"]), "total": None}

    transform_double = Doubling()
    transform = CompiledTimeConsumer(
        node_id="analyser.transform",
        label="transform",
        output_name="transform",
        consumer=transform_double,
        declaration=TimeStreamingDeclaration(
            real_channels=2,
            output_dtype="complex128",
            output_modes=(0, 1),
        ),
        capabilities=transform_double.capabilities(),
        columns=(0, 1),
        modes=(0, 1),
        recorded_channels=2,
        input_modes=(0, 1),
        input_dtype="complex128",
        planned_samples=n_samples,
        input_samples=n_samples,
        history_capacity=0,
        successors=("analyser.left", "analyser.right"),
        output_modes=(0, 1),
        output_dtype="complex128",
        output_samples=n_samples,
    )

    def reducer(label):
        c = ChannelSum(label)
        return CompiledTimeConsumer(
            node_id=f"analyser.{label}",
            label=label,
            output_name=label,
            consumer=c,
            declaration=TimeStreamingDeclaration(real_channels=2),
            capabilities=c.capabilities(),
            columns=(0, 1),
            modes=(0, 1),
            recorded_channels=2,
            predecessor="analyser.transform",
            input_modes=(0, 1),
            input_dtype="complex128",
            planned_samples=n_samples,
            input_samples=n_samples,
            history_capacity=0,
            output_modes=(),
            output_dtype=None,
            output_samples=0,
        )

    moment_analyser = _moment((0, 1), blocks=2, min_block=2)
    moment = _compiled(
        moment_analyser,
        "moments",
        modes=(0, 1),
        input_modes=(0, 1),
        planned=n_samples,
        n_traj=B,
    )
    left = reducer("left")
    right = reducer("right")
    compiled = (transform, left, right, moment)
    import cupy as cp

    data = cp.asarray(data)
    schedule = TimeConsumerSchedule(
        compiled,
        plan=SimpleNamespace(),
        backend=CuPyBackend(),
        point_indices=(0, 1),
        n_traj_per_point=B,
        dt=DT,
        t0=0.0,
        planned_samples=n_samples,
        dtype="complex128",
        trajectory_start=0,
    )
    assert "analyser.moments" in schedule._tile_states
    assert "analyser.transform" not in schedule._tile_states
    bounds = [(0, 9), (9, n_samples)]
    reset_batched_dispatch_counts()
    for index, (start, stop) in enumerate(bounds):
        schedule.consume_tile(
            _chunk_data(
                data,
                columns=(0, 1),
                modes=(0, 1),
                source_modes=(0, 1),
                start=start,
                stop=stop,
                sequence=index,
                final=index == 1,
                point_indices=(0, 1),
            )
        )
    products = schedule.finalize(
        TimeChunkEnd(
            final=True,
            steps_completed=n_samples,
            total_steps=n_samples,
            valid_samples=n_samples,
        )
    )
    schedule.release()
    assert batched_dispatch_counts()["moments"] == len(bounds)
    # The shared transform is evaluated once per (chunk, point), and each of
    # its two successors receives that one output exactly once.
    assert transform_double.calls == len(bounds) * P
    assert left.consumer.calls == len(bounds) * P
    assert right.consumer.calls == len(bounds) * P
    for row in range(P):
        point = data[row * B : (row + 1) * B]
        expected = cp.asnumpy((point * 2).real.sum(axis=1))
        np.testing.assert_allclose(
            np.asarray(products["left"][row]["sum"].get()), expected, rtol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(products["right"][row]["sum"].get()), expected, rtol=1e-12
        )
        intensity = cp.asnumpy(cp.abs(point) ** 2)
        tile_payload = _payload(products["moments"][row])
        np.testing.assert_allclose(
            tile_payload["per_trajectory_occupation"],
            intensity.sum(axis=1) / n_samples,
            rtol=RTOL,
            atol=ATOL,
        )


@requires_cuda
def test_injected_point_and_block_faults_are_rejected():
    rng = np.random.default_rng(67)
    P, B, n_samples = 2, 2, 20
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    )
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    import cupy as cp

    data = cp.asarray(data)

    def fresh():
        return TimeConsumerSchedule(
            compiled,
            plan=SimpleNamespace(),
            backend=CuPyBackend(),
            point_indices=(0, 1),
            n_traj_per_point=B,
            dt=DT,
            t0=0.0,
            planned_samples=n_samples,
            dtype="complex128",
            trajectory_start=0,
        )

    schedule = fresh()
    # A missing scan point.
    with pytest.raises(StreamedPlanUnavailableError):
        schedule.consume_tile(
            TimeTileChunk(
                samples=data[:, :5, :],
                modes=(0, 1, 2),
                columns=(0, 1, 2),
                source_modes=(0, 1, 2),
                point_indices=(0,),
                sample_start=0,
                sample_stop=5,
                t0=0.0,
                dt=DT,
                valid_length=5,
                end=TimeChunkEnd(final=False, total_steps=n_samples, valid_samples=5),
                sequence=0,
            )
        )
    schedule.release()

    schedule = fresh()
    chunk0 = _chunk_data(
        data, columns=(0, 1, 2), modes=(0, 1, 2), source_modes=(0, 1, 2),
        start=0, stop=5, sequence=0, final=False, point_indices=(0, 1),
    )
    schedule.consume_tile(chunk0)
    # A missing block: the stream jumps to sample 7.
    with pytest.raises(StreamedPlanUnavailableError):
        schedule.consume_tile(
            _chunk_data(
                data, columns=(0, 1, 2), modes=(0, 1, 2),
                source_modes=(0, 1, 2), start=7, stop=12, sequence=1,
                final=False, point_indices=(0, 1),
            )
        )
    # A duplicated block (same range and sequence) is refused.
    with pytest.raises(StreamedPlanUnavailableError):
        schedule.consume_tile(chunk0)
    # A crossed time origin is refused.
    with pytest.raises(StreamedPlanUnavailableError):
        schedule.consume_tile(
            _chunk_data(
                data, columns=(0, 1, 2), modes=(0, 1, 2),
                source_modes=(0, 1, 2), start=5, stop=10, sequence=1,
                final=False, point_indices=(0, 1), t0=123.0,
            )
        )
    schedule.release()

    # A normal end missing the planned tail is refused by finalize.
    schedule = fresh()
    schedule.consume_tile(
        _chunk_data(
            data, columns=(0, 1, 2), modes=(0, 1, 2), source_modes=(0, 1, 2),
            start=0, stop=5, sequence=0, final=False, point_indices=(0, 1),
        )
    )
    with pytest.raises(StreamedPlanUnavailableError):
        schedule.finalize(
            TimeChunkEnd(
                final=True,
                steps_completed=n_samples,
                total_steps=n_samples,
                valid_samples=n_samples,
            )
        )
    schedule.release()


@requires_cuda
def test_a_non_contiguous_anchor_state_is_refused():
    """A corrupted per-point next anchor cannot silently skip anchors."""
    rng = np.random.default_rng(71)
    P, B, n_samples = 2, 2, 24
    data = (
        rng.standard_normal((P * B, n_samples, 2))
        + 1j * rng.standard_normal((P * B, n_samples, 2))
    )
    analyser = _trajectory(_readout(0, 2, lag=1), blocks=2)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1),
            planned=n_samples,
            n_traj=B,
        ),
    )
    import cupy as cp

    data = cp.asarray(data)
    schedule = TimeConsumerSchedule(
        compiled,
        plan=SimpleNamespace(),
        backend=CuPyBackend(),
        point_indices=(0, 1),
        n_traj_per_point=B,
        dt=DT,
        t0=0.0,
        planned_samples=n_samples,
        dtype="complex128",
        trajectory_start=0,
    )
    schedule.consume_tile(
        _chunk_data(
            data, columns=(0, 1), modes=(0, 1), source_modes=(0, 1),
            start=0, stop=10, sequence=0, final=False, point_indices=(0, 1),
        )
    )
    state = schedule._states[("analyser.observables", 0)]
    state.next_anchor = int(state.next_anchor) - 1
    with pytest.raises(ValueError, match="disagree on the next anchor"):
        schedule.consume_tile(
            _chunk_data(
                data, columns=(0, 1), modes=(0, 1), source_modes=(0, 1),
                start=10, stop=14, sequence=1, final=False, point_indices=(0, 1),
            )
        )
    schedule.release()


# ---------------------------------------------------------------------------
# A4: declared bytes match the real arrays
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_declared_state_bytes_equal_the_real_tile_arrays():
    P, B = 3, 4
    backend = CuPyBackend()
    moment_analyser = _moment((0, 1, 2), blocks=4, min_block=2)
    moment = (
        _compiled(
            moment_analyser,
            "moments",
            modes=(0, 1, 2),
            planned=33,
            n_traj=B,
        ),
    )
    trajectory_analyser = _trajectory(_readout(1, 3, lag=1), blocks=4)
    trajectory = (
        _compiled(
            trajectory_analyser,
            "observables",
            modes=(0, 1, 2),
            planned=33,
            n_traj=B,
        ),
    )
    schedule = TimeConsumerSchedule(
        moment + trajectory,
        plan=SimpleNamespace(),
        backend=backend,
        point_indices=tuple(range(P)),
        n_traj_per_point=B,
        dt=DT,
        t0=0.0,
        planned_samples=33,
        dtype="complex128",
        trajectory_start=0,
    )
    for compiled in moment + trajectory:
        declaration = compiled.declaration
        state = schedule._states[(compiled.node_id, schedule.point_indices[0])]
        if compiled.label == "moments":
            backend_arrays = (
                state.sums,
                state.sums_error,
                state.products,
                state.products_error,
                state.block_sums,
                state.block_sums_error,
                state.block_products,
                state.block_products_error,
            )
            host_arrays = (state.counts, state.block_counts, state.boundaries)
            assert sum(int(a.nbytes) for a in backend_arrays) == (
                B * declaration.state_bytes_per_trajectory
            )
            host_total = sum(int(np.asarray(a).nbytes) for a in host_arrays)
            assert host_total == (
                B * declaration.host_state_bytes_per_trajectory
                + declaration.host_state_bytes_per_point
            )
        else:
            core = state.core
            backend_arrays = (
                core.sums,
                core.sums_error,
                core.block_sums,
                core.block_sums_error,
            )
            host_arrays = (core.counts, core.block_counts, core.boundaries)
            assert sum(int(a.nbytes) for a in backend_arrays) == (
                B * declaration.state_bytes_per_trajectory
            )
            host_total = sum(int(np.asarray(a).nbytes) for a in host_arrays)
            assert host_total == (
                B * declaration.host_state_bytes_per_trajectory
                + declaration.host_state_bytes_per_point
            )
    schedule.release()


def test_the_workspace_reads_the_selected_reduction_scratch_facts():
    """Planner, node plan and runtime share one selected description."""
    from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest

    analyser = _moment((0, 1, 2), blocks=4, min_block=2)
    schema = TimeConsumerSchema(
        label="moments",
        modes=(0, 1, 2),
        dtype="complex128",
        n_traj=8,
        dt=0.01,
        t0=0.0,
        planned_samples=257,
        statistical_blocks=4,
    )
    spec = analyser.reduction_spec(schema)
    assert spec.facts["batched_delivery"] is True
    items = list(spec.facts["workspace_items"])
    assert any(item["name"] == "reduction.selected_scratch" for item in items)
    base = dict(
        trajectory_bytes=8 * 257 * 3 * 16,
        n_traj=8,
        saved_samples=257,
        n_channels=3,
        real_itemsize=8,
        total_n_traj=8,
        chunk_samples=128,
        time_streamed=True,
    )
    fused = analyser.workspace(
        AnalyserWorkspaceRequest(
            **base, backend_name="cupy", reduction=spec.to_dict()
        )
    )
    generic = analyser.workspace(
        AnalyserWorkspaceRequest(
            **base, backend_name="numpy", reduction=spec.to_dict()
        )
    )
    assert fused.device_bytes == 0
    # The description carries the rule, not the node's bill: the generic fold
    # is billed from this request's own batch size and delivery capacity.
    rule = spec.facts["generic_workspace_rule"]
    # The description keeps its own reference figure (its planning window);
    # the node is billed on the window its delivery capacity allows.
    assert rule["window_samples"] == 257
    assert rule["reference_bytes"] == (
        rule["reference_n_traj"] * 257 * 3 * 8 * 4
    )
    assert generic.host_bytes == (
        base["n_traj"] * 128 * 3 * base["real_itemsize"] * 4
    )
    assert generic.host_bytes < rule["reference_bytes"]
    assert generic.host_bytes > 0


@requires_cuda
def test_a_short_and_a_long_record_bill_the_same_batched_state_and_scratch():
    analyser = _moment((0, 1, 2), blocks=4, min_block=2)
    from qphase_sde.contracts.analyser import AnalyserWorkspaceRequest

    def workspace(samples):
        schema = TimeConsumerSchema(
            label="moments",
            modes=(0, 1, 2),
            dtype="complex128",
            n_traj=8,
            dt=0.01,
            t0=0.0,
            planned_samples=samples,
            statistical_blocks=4,
        )
        spec = analyser.reduction_spec(schema)
        return analyser.workspace(
            AnalyserWorkspaceRequest(
                trajectory_bytes=8 * samples * 3 * 16,
                n_traj=8,
                saved_samples=samples,
                n_channels=3,
                real_itemsize=8,
                total_n_traj=8,
                chunk_samples=2048,
                time_streamed=True,
                backend_name="cupy",
                reduction=spec.to_dict(),
            )
        )

    short = workspace(2049)
    long = workspace(50_000_001)
    assert short.device_bytes == long.device_bytes == 0
    assert short.retained_host_bytes == long.retained_host_bytes
    assert short.finalize_host_bytes == long.finalize_host_bytes


# ---------------------------------------------------------------------------
# A5: checkpoint/restore continues the same products
# ---------------------------------------------------------------------------


def test_a_mid_stream_checkpoint_continues_the_point_stream_exactly():
    """The scheduler's mid-stream snapshot resumes the point fold seamlessly."""
    rng = np.random.default_rng(73)
    P, B, n_samples = 2, 3, 37
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 0.4
    moment = (
        _compiled(
            _moment((0, 1, 2), blocks=2, min_block=2),
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    trajectory = (
        _compiled(
            _trajectory(_readout(1, 3, lag=1), blocks=2),
            "observables",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    compiled = moment + trajectory
    bounds = [(0, 5), (5, 13), (13, 26), (26, n_samples)]
    backend = NumpyBackend()
    full = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
        backend=backend,
    )
    resumed = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
        backend=backend,
        restore_at=2,
    )
    for label in ("moments", "observables"):
        for row in range(P):
            _close_payload(
                _payload(full[label][row]),
                _payload(resumed[label][row]),
                rtol=RTOL,
                atol=ATOL,
            )


@requires_cuda
def test_an_engine_tile_with_two_points_and_two_batches_dispatches_per_tile():
    """The real streamed loop hands one tile descriptor to both batches."""
    from qphase.core.scan import ScanSpec
    from qphase_sde.engine import Engine, EngineConfig

    from .test_time_streaming_gpu import (
        _CountingCayley,
        _graph,
        _kerr_model,
        _moment_analyser,
    )

    steps, dt = 8, 0.01
    grid = ScanSpec.model_validate(
        {
            "axes": {
                "omega_b": {
                    "target": "model.kerr_2mode.omega_b",
                    "values": [-0.02, -0.01],
                }
            }
        }
    ).compile()

    def run(dispatch):
        engine = Engine(
            config=EngineConfig(
                t0=0.0,
                t1=steps * dt,
                dt=dt,
                n_traj=8,
                seed=91,
                ic=[["1.0+0.0j", "0.2+0.0j"]],
                rng_group_size=4,
                trajectory_output=None,
                time_streaming="required",
                trajectory_batching="required",
                trajectory_batch_size=4,
            ),
            plugins={
                "backend": CuPyBackend(),
                "model": _kerr_model(),
                "integrator": _CountingCayley(chunk_steps=4),
                "analyser": {"moments": _moment_analyser()},
            },
            product_graph=_graph(),
        )
        context = SimpleNamespace(
            parameter_grid=grid,
            product_graph=None,
            progress=None,
            cancellation=None,
            metadata={},
            resources=None,
        )
        reset_batched_dispatch_counts()
        with forced_batched_delivery(dispatch):
            return engine.run(context=context)

    tiled = run("tile")
    plan = tiled.metadata["execution_plan"]
    assert plan["scan_tile_size"] == 2
    assert plan["trajectory_batch_count"] == 2
    assert batched_dispatch_counts()["moments"] == 3 * 2
    assert point_dispatch_counts().get("moments", 0) == 0
    pointed = run("point")
    assert point_dispatch_counts()["moments"] == 2 * (3 * 2)
    assert batched_dispatch_counts() == {}
    for variable in tiled.products["moments"].variables:
        left = tiled.products["moments"].handle(variable.name).materialize()
        right = pointed.products["moments"].handle(variable.name).materialize()
        if np.asarray(left).dtype.kind in "biufc":
            np.testing.assert_allclose(
                np.asarray(left), np.asarray(right), rtol=RTOL, atol=ATOL,
                err_msg=variable.name,
            )
        else:
            assert np.array_equal(np.asarray(left), np.asarray(right))


@requires_cuda
def test_a_reordered_channel_selection_in_a_trajectory_tile_reads_by_label():
    """Selected modes (2, 0, 1) map onto the record columns without copying."""
    rng = np.random.default_rng(79)
    P, B, n_samples = 2, 3, 43
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 0.5
    observables = _readout(1, 3, lag=1, parts=("real",))
    analyser = _trajectory(observables, blocks=3)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(2, 0, 1),
            input_modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 6), (6, 19), (19, n_samples)]
    reset_batched_dispatch_counts()
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        columns=(2, 0, 1),
        source_modes=(0, 1, 2),
        modes=(2, 0, 1),
        planned=n_samples,
    )
    assert batched_dispatch_counts()["observables"] == len(bounds)
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        columns=(2, 0, 1),
        source_modes=(0, 1, 2),
        modes=(2, 0, 1),
        planned=n_samples,
    )
    config = analyser.config_of()
    for row in range(P):
        point = data[row * B : (row + 1) * B][:, :, [2, 0, 1]]
        c = compile_multitime(config.observables, stream_modes=[2, 0, 1])
        reference = evaluate_multitime(c, point).sum(axis=1)
        tile_payload = _payload(products["observables"][row])
        np.testing.assert_allclose(
            tile_payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
        )
        _close_payload(tile_payload, generic[row])


@requires_cuda
def test_a_tile_reproduces_a_hand_calculation_of_two_points():
    """Two points, one trajectory, three samples: every number by hand."""
    z = np.array(
        [
            [[1 + 0j, 2 + 1j, 0j], [0 + 1j, 1 - 1j, 0j], [2 + 0j, 0 + 2j, 0j]],
            [[0.5 + 0.5j, 1 + 0j, 0j], [1 + 0j, 0 + 1j, 0j], [0 + 0j, 1 + 1j, 0j]],
        ],
        dtype=np.complex128,
    )
    analyser = _moment((0, 1, 2), blocks=1, min_block=2)
    compiled = (
        _compiled(analyser, "moments", modes=(0, 1, 2), planned=3, n_traj=1),
    )
    out = _drive(
        compiled,
        z,
        bounds=[(0, 2), (2, 3)],
        points=(0, 1),
        n_traj=1,
        planned=3,
    )
    intensity = np.abs(z) ** 2
    expected = intensity.sum(axis=1) / 3.0
    # Occupancy per trajectory per mode and the symmetric pair products.
    pairs = np.einsum("pti,ptj->pij", intensity, intensity) / 3.0
    for point in range(2):
        payload = _payload(out["moments"][point])
        np.testing.assert_allclose(
            payload["per_trajectory_occupation"],
            expected[point][None, :],
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            payload["per_trajectory_occupation_product"],
            pairs[point][None, :, :],
            rtol=RTOL,
            atol=ATOL,
        )


@requires_cuda
def test_a_lag_longer_than_a_chunk_keeps_every_anchor_in_a_tile():
    """L=2 with one-sample chunks: history accumulates before the first anchor."""
    rng = np.random.default_rng(83)
    P, B, n_samples = 2, 2, 21
    data = (
        rng.standard_normal((P * B, n_samples, 2))
        + 1j * rng.standard_normal((P * B, n_samples, 2))
    ) * 0.4
    observables = {
        "lag2": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=2)],
                scale=1.0,
                part="real",
            )
        ]
    }
    analyser = _trajectory(observables, blocks=3)
    compiled = (
        _compiled(
            analyser,
            "observables",
            modes=(0, 1),
            planned=n_samples,
            n_traj=B,
        ),
    )
    bounds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 7), (7, 15), (15, n_samples)]
    reset_batched_dispatch_counts()
    products = _drive(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    assert batched_dispatch_counts()["observables"] == len(bounds)
    generic = _generic_point_payloads(
        compiled,
        data,
        bounds=bounds,
        points=tuple(range(P)),
        n_traj=B,
        planned=n_samples,
    )
    config = analyser.config_of()
    for row in range(P):
        point = data[row * B : (row + 1) * B]
        c = compile_multitime(config.observables, stream_modes=[0, 1])
        reference = evaluate_multitime(c, point).sum(axis=1)
        tile_payload = _payload(products["observables"][row])
        assert int(tile_payload["n_samples"]) == n_samples - 2
        np.testing.assert_allclose(
            tile_payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
        )
        _close_payload(tile_payload, generic[row])


@requires_cuda
def test_an_empty_delivery_in_a_tile_advances_only_the_block_sequence():
    rng = np.random.default_rng(89)
    P, B, n_samples = 2, 2, 16
    data = (
        rng.standard_normal((P * B, n_samples, 3))
        + 1j * rng.standard_normal((P * B, n_samples, 3))
    ) * 0.4
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (
        _compiled(
            analyser,
            "moments",
            modes=(0, 1, 2),
            planned=n_samples,
            n_traj=B,
        ),
    )
    schedule = TimeConsumerSchedule(
        compiled,
        plan=SimpleNamespace(),
        backend=CuPyBackend(),
        point_indices=(0, 1),
        n_traj_per_point=B,
        dt=DT,
        t0=0.0,
        planned_samples=n_samples,
        dtype="complex128",
        trajectory_start=0,
    )
    import cupy as cp

    rows = cp.asarray(data)
    for index, (start, stop) in enumerate([(0, 8), (8, 8), (8, n_samples)]):
        schedule.consume_tile(
            TimeTileChunk(
                samples=rows[:, start:stop, :],
                modes=(0, 1, 2),
                columns=(0, 1, 2),
                source_modes=(0, 1, 2),
                point_indices=(0, 1),
                sample_start=start,
                sample_stop=stop,
                t0=float(start * DT),
                dt=DT,
                valid_length=stop - start,
                end=TimeChunkEnd(
                    final=index == 2,
                    steps_completed=stop,
                    total_steps=n_samples,
                    valid_samples=stop,
                ),
                sequence=index,
            )
        )
    products = schedule.finalize(
        TimeChunkEnd(
            final=True,
            steps_completed=n_samples,
            total_steps=n_samples,
            valid_samples=n_samples,
        )
    )
    schedule.release()
    intensity = cp.asnumpy(cp.abs(rows) ** 2)
    for row in range(P):
        payload = _payload(products["moments"][row])
        np.testing.assert_allclose(
            payload["per_trajectory_occupation"],
            intensity[row * B : (row + 1) * B].sum(axis=1) / n_samples,
            rtol=RTOL,
            atol=ATOL,
        )
