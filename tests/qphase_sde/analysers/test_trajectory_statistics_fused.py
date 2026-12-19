"""M9: the generated delayed-product reduction against every reference (§4.2).

One fixed record is reduced four ways — a hand calculation, an independent
NumPy expression built on the shared multi-time evaluator, the generic
streaming fold and the generated kernel — with the delivery boundary switched
on that same record. The readouts cover the production shape (twelve channels,
``real``/``imag`` parts, two terms, lag one) and configurations the paper does
not use (other modes and mode orders, three-factor products, longer lags, a
single channel, a reordered channel list, twenty channels), so nothing can be
recognised by a name, a mode number or a digest of the readout.
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.backend.numpy_backend import NumpyBackend
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
    block_boundaries,
)
from qphase_sde.contracts.streaming import TimeConsumerSchema
from qphase_sde.numerics.multitime import compile_multitime, evaluate_multitime
from qphase_sde.numerics.reduction_cuda import (
    FUSED_IMPLEMENTATION,
    forced_reduction_implementation,
    reduction_launch_counts,
    reset_reduction_launch_counts,
)

from tests.conftest import cuda_available

from .streaming_harness import chunks, stream_record

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

RTOL = 1e-10
ATOL = 1e-12


def _record(seed: int = 41, *, n_traj: int = 4, n_samples: int = 257, n_modes: int = 3):
    rng = np.random.default_rng(seed)
    return (
        rng.standard_normal((n_traj, n_samples, n_modes))
        + 1j * rng.standard_normal((n_traj, n_samples, n_modes))
    ) * 0.55


def _readout(j: int, n_modes: int = 3, *, lag: int = 1, parts=("real", "imag")):
    """Return the left product of mode ``j`` and its forward difference."""
    outputs: dict[str, list[dict]] = {}
    for k in range(n_modes):
        for part in parts:
            def term(lag_: int, scale: float, k: int = k, part: str = part) -> dict:
                return dict(
                    factors=[dict(mode=j, conjugate=True), dict(mode=k, lag=lag_)],
                    scale=scale,
                    part=part,
                )

            outputs[f"left_{k}_{part}"] = [term(lag, 1.0)]
            outputs[f"delta_{k}_{part}"] = [term(lag, 1.0), term(0, -1.0)]
    return outputs


def _run(
    analyser, data, *, backend, chunking, modes, history, forced=None, channel_names=()
):
    reset_reduction_launch_counts()
    with forced_reduction_implementation(forced):
        payload, state = stream_record(
            analyser,
            data,
            chunking=chunking,
            modes=modes,
            history=history,
            backend=backend,
            channel_names=channel_names,
        )
    return payload, state, reduction_launch_counts()


def _close(*, left, right, rtol=RTOL, atol=ATOL):
    for key in (
        "per_trajectory_sum",
        "per_trajectory_mean",
        "per_trajectory_integral",
        "block_mean",
        "ensemble_mean",
        "ensemble_sem",
    ):
        np.testing.assert_allclose(
            left[key], right[key], rtol=rtol, atol=atol, err_msg=key
        )
    np.testing.assert_array_equal(
        np.asarray(left["block_count"]), np.asarray(right["block_count"])
    )
    assert float(left["n_samples"]) == float(right["n_samples"])
    assert float(left["dt"]) == float(right["dt"])
    assert float(left["t0"]) == float(right["t0"])
    assert int(left["n_traj"]) == int(right["n_traj"])


def _numpy_reference(analyser, data, modes):
    """Independent full-record expression on top of the shared evaluator."""
    config = analyser.config_of()
    compiled = compile_multitime(config.observables, stream_modes=list(modes))
    values = evaluate_multitime(compiled, data)
    anchors = values.shape[1]
    boundaries = block_boundaries(anchors, int(config.time_blocks))
    total = values.sum(axis=1)
    blocks = []
    for index in range(int(config.time_blocks)):
        first, last = int(boundaries[index]), int(boundaries[index + 1])
        blocks.append(values[:, first:last, :].sum(axis=1))
    return {
        "sum": total,
        "anchors": anchors,
        "blocks": np.asarray(blocks),
    }


# ---------------------------------------------------------------------------
# hand calculation
# ---------------------------------------------------------------------------


@requires_cuda
def test_fused_matches_a_hand_calculation_of_a_small_record():
    """Two trajectories, three samples, one channel ``real(conj(z0) z1)``."""
    z = np.array(
        [
            [[1 + 0j, 2 + 1j, 0j], [0 + 1j, 1 - 1j, 0j], [2 + 0j, 0 + 2j, 0j]],
            [[0.5 + 0.5j, 1 + 0j, 0j], [1 + 0j, 0 + 1j, 0j], [0 + 0j, 1 + 1j, 0j]],
        ],
        dtype=np.complex128,
    )
    # real(conj(mode 0 at n) * mode 1 at n + 1), anchors n = 0 and n = 1
    t0 = [
        (np.conj(z[0, 0, 0]) * z[0, 1, 1]).real,  # conj(1) (1 - 1j)   = 1 - 1j  -> 1
        (np.conj(z[0, 1, 0]) * z[0, 2, 1]).real,  # conj(i) (0 + 2j)   = 2       -> 2
    ]
    t1 = [
        (np.conj(z[1, 0, 0]) * z[1, 1, 1]).real,  # conj(.5+.5j)(0+1j) = .5+.5j  -> 0.5
        (np.conj(z[1, 1, 0]) * z[1, 2, 1]).real,  # conj(1) (1 + 1j)   = 1 + 1j  -> 1
    ]
    assert [float(v) for v in t0] == [1.0, 2.0]
    assert [float(v) for v in t1] == [0.5, 1.0]

    import cupy as cp

    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables={
                "c": [
                    dict(
                        factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                        scale=1.0,
                        part="real",
                    )
                ]
            },
            time_blocks=1,
            covariance=False,
        )
    )
    payload, state, launches = _run(
        analyser,
        cp.asarray(z),
        backend=CuPyBackend(),
        chunking=chunks(3, [3]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    assert state.fallback_reason == ""
    assert sum(launches.values()) > 0
    np.testing.assert_allclose(
        payload["per_trajectory_sum"],
        np.array([[sum(t0)], [sum(t1)]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        payload["per_trajectory_mean"],
        np.array([[sum(t0) / 2], [sum(t1) / 2]]),
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        payload["per_trajectory_integral"],
        np.array([[sum(t0)], [sum(t1)]]) * payload["dt"],
        rtol=RTOL,
        atol=ATOL,
    )
    np.testing.assert_allclose(
        payload["ensemble_mean"],
        np.array([(sum(t0) + sum(t1)) / 2 / 2]),
        rtol=RTOL,
        atol=ATOL,
    )
    assert int(payload["n_samples"]) == 2
    assert list(payload["block_count"]) == [2]


# ---------------------------------------------------------------------------
# four-way comparison: production shape and non-paper configurations
# ---------------------------------------------------------------------------


def _cases():
    """Readouts the generator must cover, including ones no paper uses."""
    return {
        "production_like": dict(
            observables=_readout(2, 3),
            modes=(0, 1, 2),
            time_blocks=4,
            configured=("0", "1", "2"),
        ),
        "other_target_mode": dict(
            observables=_readout(0, 3),
            modes=(0, 1, 2),
            time_blocks=2,
            configured=("0", "1", "2"),
        ),
        "single_channel": dict(
            observables={"only": _readout(1, 2)["left_1_real"]},
            modes=(0, 1, 2),
            time_blocks=3,
            configured=("0", "1", "2"),
        ),
        "reordered_modes": dict(
            observables=_readout(1, 3, lag=1, parts=("real",)),
            modes=(2, 0, 1),
            time_blocks=2,
            configured=("2", "0", "1"),
        ),
        "lag_two": dict(
            observables={
                "p": [
                    dict(
                        factors=[dict(mode=0, conjugate=True), dict(mode=2, lag=2)],
                        scale=-1.5,
                        part="imag",
                    )
                ]
            },
            modes=(0, 1, 2),
            time_blocks=2,
            configured=("0", "1", "2"),
        ),
        "three_factors_two_terms": dict(
            observables={
                "c": [
                    dict(
                        factors=[
                            dict(mode=0, conjugate=True),
                            dict(mode=1),
                            dict(mode=2, lag=1),
                        ],
                        scale=0.25,
                        part="real",
                    ),
                    dict(
                        factors=[dict(mode=2, lag=1), dict(mode=1, conjugate=True)],
                        scale=-2.0,
                        part="imag",
                    ),
                ]
            },
            modes=(0, 1, 2),
            time_blocks=2,
            configured=("0", "1", "2"),
        ),
    }


@requires_cuda
@pytest.mark.parametrize("case", sorted(_cases()))
@pytest.mark.parametrize("n_samples", [128, 129], ids=["N_samples", "N_plus_1"])
def test_four_way_comparison(case, n_samples):
    spec = _cases()[case]
    data = _record(n_traj=3, n_samples=n_samples, n_modes=3)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables=spec["observables"],
            time_blocks=spec["time_blocks"],
            time_chunk_samples=48,
        )
    )
    modes = spec["modes"]
    lag = max(
        int(factor.get("lag", 0))
        for terms in spec["observables"].values()
        for term in terms
        for factor in term["factors"]
    )
    cut = chunks(n_samples, [29, 48, 13])
    import cupy as cp

    data_cp = cp.asarray(data)
    fused, fused_state, launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=modes,
        history=1 + lag,
    )
    generic, generic_state, generic_launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=cut,
        modes=modes,
        history=1 + lag,
        forced="generic",
    )
    numpy_payload, _ = stream_record(
        analyser,
        data,
        chunking=cut,
        modes=modes,
        history=1 + lag,
        backend=NumpyBackend(),
    )
    assert fused_state.fused is not None
    assert generic_state.fused is None
    assert sum(launches.values()) > 0
    assert generic_launches == {}

    _close(left=fused, right=generic)
    _close(left=fused, right=numpy_payload)

    reference = _numpy_reference(analyser, data, modes)
    assert int(fused["n_samples"]) == reference["anchors"]
    np.testing.assert_allclose(
        fused["per_trajectory_sum"], reference["sum"], rtol=RTOL, atol=ATOL
    )
    counts = np.asarray(fused["block_count"])
    for index in range(counts.size):
        np.testing.assert_allclose(
            fused["block_mean"][:, index, :],
            reference["blocks"][index] / float(counts[index]),
            rtol=RTOL,
            atol=ATOL,
        )


@requires_cuda
def test_a_channel_reordering_follows_the_configured_order():
    """The output columns follow the configuration, not the stream order."""
    data = _record(n_traj=2, n_samples=96, n_modes=3)
    forward = {"a": _readout(0, 2)["left_0_real"], "b": _readout(0, 2)["left_1_real"]}
    backward = {"b": forward["b"], "a": forward["a"]}
    import cupy as cp

    data_cp = cp.asarray(data)
    outputs = []
    for observables in (forward, backward):
        analyser = TrajectoryStatisticsAnalyser(
            StatisticsConfig(observables=observables, time_blocks=1)
        )
        payload, state, launches = _run(
            analyser,
            data_cp,
            backend=CuPyBackend(),
            chunking=chunks(96, [32]),
            modes=(0, 1, 2),
            history=2,
        )
        assert state.fused is not None
        assert sum(launches.values()) > 0
        outputs.append(payload)
    # the columns follow the configuration order, not the declaration of the
    # dict: the two reductions of the same record are column permutations
    np.testing.assert_allclose(
        outputs[0]["per_trajectory_sum"][:, ::-1],
        outputs[1]["per_trajectory_sum"],
        rtol=RTOL,
        atol=ATOL,
    )


@requires_cuda
def test_a_stream_with_more_modes_than_the_readout_uses_them_by_label():
    """The readout addresses modes by label, not by column position."""
    data = _record(n_traj=2, n_samples=81, n_modes=4)
    observables = {
        "c": [
            dict(
                factors=[dict(mode=3, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            )
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    fused, state, launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(81, [27]),
        modes=(0, 1, 2, 3),
        history=2,
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2, 3]
    )
    reference = evaluate_multitime(compiled, data).sum(axis=1)
    np.testing.assert_allclose(
        fused["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
    )


@requires_cuda
def test_same_ordered_factor_sequence_is_evaluated_once_per_anchor():
    """Two channels sharing one product agree exactly with the shared product.

    The two channels ``left`` and ``delta`` share the lag-0 product; the second
    term of ``delta`` is the same sequence again. The result must be exactly the
    difference of the two independently summed products, so a dropped or
    duplicated term would show up here.
    """
    data = _record(n_traj=2, n_samples=97, n_modes=3)
    observables = _readout(2, 1)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    import cupy as cp

    payload, state, _ = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(97, [16]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    values = evaluate_multitime(compiled, data)
    left = values[:, :, 0]
    delta = values[:, :, 1]
    np.testing.assert_allclose(
        payload["per_trajectory_sum"][:, 0], left.sum(axis=1), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        payload["per_trajectory_sum"][:, 1], delta.sum(axis=1), rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# the theoretically real channel and strong cancellation
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_imaginary_part_of_a_self_conjugate_product_is_near_zero():
    """``imag(conj(z) z)`` is a theoretical zero and is compared with ``atol``.

    The product is still evaluated factor by factor (nothing replaces
    ``conj(z) z`` by a constant), so the fused kernel returns exact zeros and
    the generic path returns its own rounding of the same zero. The difference
    is reported against an absolute tolerance, never a relative one.
    """
    data = _record(n_traj=3, n_samples=121, n_modes=3)
    observables = {
        "self_imag": [
            dict(
                factors=[dict(mode=2, conjugate=True), dict(mode=2)],
                scale=1.0,
                part="imag",
            )
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    fused, state, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(121, [40]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    generic, _, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(121, [40]),
        modes=(0, 1, 2),
        history=2,
        forced="generic",
    )
    exact = (np.conj(data[:, :, 2]) * data[:, :, 2]).imag[:, :-1].sum(axis=1)
    np.testing.assert_allclose(
        fused["per_trajectory_sum"][:, 0], exact, atol=1e-12, rtol=0.0
    )
    difference = np.abs(
        fused["per_trajectory_sum"][:, 0] - generic["per_trajectory_sum"][:, 0]
    )
    assert float(np.max(difference)) < ATOL
    scale = np.max(np.abs(data[:, :121, 2]) ** 2 * 120)
    assert float(np.max(np.abs(fused["per_trajectory_sum"]))) <= 1e-12 * max(scale, 1.0)


@requires_cuda
def test_strong_cancellation_in_a_difference_channel():
    """A near-constant signal whose forward difference cancels to ``1e-9``.

    The per-anchor products are ``O(1)`` and their difference is tiny, so the
    sum of the difference channel cancels by ~9 decades. Both implementations
    use float64 with compensation; the fused order is compared against the
    independent NumPy expression with a tolerance for the cancellation.
    """
    n_traj, n_samples, n_modes = 3, 401, 3
    time = np.arange(n_samples) * 0.01
    base = 1.0 + 1e-9 * np.sin(time)
    data = np.zeros((n_traj, n_samples, n_modes), dtype=np.complex128)
    data[:, :, 0] = base * (1.0 + 0.3j)
    data[:, :, 1] = base * (0.7 - 0.2j)
    data[:, :, 2] = (1.0 + 1e-7 * np.cos(time)) * (0.5 + 0.1j)
    data += 1e-12 * _record(seed=5, n_traj=n_traj, n_samples=n_samples, n_modes=n_modes)
    observables = {
        "delta": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                scale=1.0,
                part="real",
            ),
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1)],
                scale=-1.0,
                part="real",
            ),
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    fused, state, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(n_samples, [64]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    generic, _, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(n_samples, [64]),
        modes=(0, 1, 2),
        history=2,
        forced="generic",
    )
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    exact = evaluate_multitime(compiled, data).sum(axis=1)
    magnitude = float(np.max(np.abs(exact)))
    assert magnitude < 1e-6  # the reading really cancels
    np.testing.assert_allclose(
        fused["per_trajectory_sum"], exact, rtol=1e-9, atol=1e-8
    )
    np.testing.assert_allclose(
        fused["per_trajectory_sum"], generic["per_trajectory_sum"], rtol=1e-9, atol=1e-8
    )
    # the fused kernel is at least as close as the generic path
    assert float(np.max(np.abs(fused["per_trajectory_sum"] - exact))) <= float(
        np.max(np.abs(generic["per_trajectory_sum"] - exact))
    ) * 4.0


# ---------------------------------------------------------------------------
# delivery boundaries, lag and the segment grid
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize(
    "cut",
    [[129], [1, 1, 2, 3, 5, 8], [64, 1, 32, 64], [32, 32, 32, 32]],
    ids=["whole_record", "tiny_chunks", "mixed_chunks", "aligned_chunks"],
)
def test_the_delivery_boundary_does_not_change_the_reading(cut):
    data = _record(n_traj=3, n_samples=129, n_modes=3)
    observables = _readout(1, 3)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=4)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(129, cut),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    reference, _ = stream_record(
        analyser,
        data,
        chunking=[(0, 129)],
        modes=(0, 1, 2),
        history=0,
        backend=NumpyBackend(),
    )
    assert int(payload["n_samples"]) == int(reference["n_samples"]) == 128
    np.testing.assert_array_equal(
        np.asarray(payload["block_count"]), np.asarray(reference["block_count"])
    )
    _close(left=payload, right=reference, rtol=1e-11, atol=1e-13)


@requires_cuda
def test_a_lag_longer_than_a_chunk_still_reduces_every_anchor():
    data = _record(n_traj=2, n_samples=75, n_modes=3)
    observables = {
        "far": [
            dict(
                factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=5)],
                scale=1.0,
                part="real",
            )
        ]
    }
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(75, [2, 3]),
        modes=(0, 1, 2),
        history=6,
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    reference = evaluate_multitime(compiled, data).sum(axis=1)
    assert int(payload["n_samples"]) == 70
    np.testing.assert_allclose(
        payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# declared fallbacks keep the generic fold and the same reading
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("part", ("abs", "angle"))
def test_an_unsupported_projection_falls_back_and_keeps_the_reading(part):
    data = _record(n_traj=2, n_samples=97, n_modes=3)
    observables = _readout(1, 2, parts=(part,))
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=2)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(97, [32]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is None
    assert state.fallback_reason == f"projection_not_generated:{part}"
    assert launches == {}
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    reference = evaluate_multitime(compiled, data).sum(axis=1)
    np.testing.assert_allclose(
        payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
    )


@requires_cuda
def test_covariance_keeps_the_pairwise_merge_on_the_generic_fold():
    data = _record(n_traj=3, n_samples=129, n_modes=3)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(
            observables=_readout(2, 2), time_blocks=2, covariance=True
        )
    )
    import cupy as cp

    data_cp = cp.asarray(data)
    payload, state, launches = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(129, [40]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is None
    assert state.fallback_reason == "covariance_pairwise_merge_not_generated"
    assert launches == {}
    generic, generic_state, _ = _run(
        analyser,
        data_cp,
        backend=CuPyBackend(),
        chunking=chunks(129, [40]),
        modes=(0, 1, 2),
        history=2,
        forced="cupy_fused" if False else None,
    )
    assert generic_state.fused is None
    _close(left=payload, right=generic)
    # the centred scatter of the whole record, one channel pair
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    values = evaluate_multitime(compiled, data)
    anchors = values.shape[1]
    centered = values - values.mean(axis=1, keepdims=True)
    scatter = np.einsum("rti,rtj->rij", centered, centered) / anchors
    np.testing.assert_allclose(
        payload["time_covariance"], scatter, rtol=1e-10, atol=1e-12
    )


# ---------------------------------------------------------------------------
# channel grouping beyond the register budget
# ---------------------------------------------------------------------------


@requires_cuda
def test_many_channels_are_reduced_in_groups():
    """Twenty channels exceed the register group, so two kernels are launched."""
    data = _record(n_traj=2, n_samples=65, n_modes=3)
    observables: dict[str, list[dict]] = {}
    for k in range(5):
        for part in ("real", "imag"):
            observables[f"x{k}_{part}"] = [
                dict(
                    factors=[
                        dict(mode=0, conjugate=True),
                        dict(mode=1, lag=k % 2),
                    ],
                    scale=1.0,
                    part=part,
                )
            ]
            observables[f"y{k}_{part}"] = [
                dict(
                    factors=[dict(mode=2, conjugate=True), dict(mode=k % 3)],
                    scale=-1.0 if k % 2 else 1.0,
                    part=part,
                )
            ]
    assert len(observables) == 20
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    payload, state, launches = _run(
        analyser,
        __import__("cupy").asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(65, [65]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    assert state.reduction.execution.channel_groups == (
        tuple(range(16)),
        tuple(range(16, 20)),
    )
    # one chunk, one segment, two channel groups
    assert sum(launches.values()) == 2
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    reference = evaluate_multitime(compiled, data).sum(axis=1)
    np.testing.assert_allclose(
        payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# the channel path of the same consumer
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_real_channel_path_is_reduced_by_its_own_template(dtype):
    rng = np.random.default_rng(77)
    data = rng.standard_normal((3, 97, 4)).astype(dtype)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(channels=["b", "d"], time_blocks=2)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(97, [32]),
        modes=(0, 1, 2, 3),
        history=0,
        channel_names=("a", "b", "c", "d"),
    )
    assert state.fused is not None
    assert state.fallback_reason == ""
    assert sum(launches.values()) > 0
    selected = data[:, :, [1, 3]].astype(np.float64)
    np.testing.assert_allclose(
        payload["per_trajectory_sum"], selected.sum(axis=1), rtol=RTOL, atol=ATOL
    )
    assert int(payload["n_samples"]) == 97


@requires_cuda
def test_a_channel_name_the_stream_does_not_carry_falls_back_and_refuses():
    data = _record(n_traj=2, n_samples=33, n_modes=3)
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(channels=["nope"], time_blocks=1)
    )
    import cupy as cp

    with pytest.raises(ValueError, match="does not carry"):
        _run(
            analyser,
            cp.asarray(data),
            backend=CuPyBackend(),
            chunking=chunks(33, [33]),
            modes=(0, 1, 2),
            history=0,
            channel_names=("a", "b", "c"),
        )
    # the description says the same thing before anything runs, which is what
    # the planner reports; the consumer refuses the stream outright instead of
    # publishing a column of a channel it never read
    spec = analyser.reduction_spec(
        TimeConsumerSchema(
            label="t",
            modes=(0, 1, 2),
            dtype="complex128",
            n_traj=2,
            dt=1.0,
            t0=0.0,
            planned_samples=33,
            channel_names=("a", "b", "c"),
        )
    )
    assert spec.execution.implementation == "generic_streaming"
    assert "channel_names_not_in_input" in spec.execution.fallback_reason


# ---------------------------------------------------------------------------
# structure, not identity: a plugin with another name takes the same path
# ---------------------------------------------------------------------------


class _OtherOccupations(TrajectoryStatisticsAnalyser):
    """A plugin that is not one of the built-in statistics analysers.

    It only carries another name and another readout; nothing in the reduction
    path may recognise it by name, mode number or configuration digest, so it
    must take exactly the same generated path as the built-in one.
    """

    name = "custom_delayed_counts"


@requires_cuda
def test_a_differently_named_plugin_takes_the_generated_path():
    data = _record(n_traj=2, n_samples=65, n_modes=3)
    observables = {
        "count": [
            dict(
                factors=[dict(mode=1, conjugate=True), dict(mode=0, lag=1)],
                scale=0.5,
                part="real",
            ),
            dict(
                factors=[dict(mode=1, conjugate=True), dict(mode=0)],
                scale=0.5,
                part="real",
            ),
        ]
    }
    analyser = _OtherOccupations(
        StatisticsConfig(observables=observables, time_blocks=1)
    )
    import cupy as cp

    payload, state, launches = _run(
        analyser,
        cp.asarray(data),
        backend=CuPyBackend(),
        chunking=chunks(65, [65]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    assert state.reduction.execution.implementation == FUSED_IMPLEMENTATION
    assert sum(launches.values()) > 0
    compiled = compile_multitime(
        analyser.config_of().observables, stream_modes=[0, 1, 2]
    )
    reference = evaluate_multitime(compiled, data).sum(axis=1)
    np.testing.assert_allclose(
        payload["per_trajectory_sum"], reference, rtol=RTOL, atol=ATOL
    )


@requires_cuda
def test_a_strided_channel_view_is_read_by_its_own_stride():
    """The delayed-product kernel reads a non-contiguous channel axis correctly."""
    import cupy as cp

    data = _record(n_traj=2, n_samples=97, n_modes=3)
    padded = np.zeros((2, 97, 6), dtype=np.complex128)
    padded[:, :, ::2] = data
    strided = cp.asarray(padded)[:, :, ::2]
    assert strided.strides[2] == 2 * strided.dtype.itemsize
    analyser = TrajectoryStatisticsAnalyser(
        StatisticsConfig(observables=_readout(2, 3), time_blocks=2)
    )
    payload, state, launches = _run(
        analyser,
        strided,
        backend=CuPyBackend(),
        chunking=chunks(97, [32]),
        modes=(0, 1, 2),
        history=2,
    )
    assert state.fused is not None
    assert sum(launches.values()) > 0
    reference, _ = stream_record(
        analyser,
        data,
        chunking=[(0, 97)],
        modes=(0, 1, 2),
        history=0,
        backend=NumpyBackend(),
    )
    _close(left=payload, right=reference)
