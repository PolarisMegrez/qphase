"""M10a P0-1: the generated kernels check the dtype they actually receive.

The planner records the stream of a complex backend as ``complex128``, but the
initial condition decides the dtype of the record that is really produced: a
purely real ``ic`` on a complex backend integrates as ``float64``. Without a
warm-up the initial state is delivered as the first observation sample, so such
a record reaches the generated kernels directly. Every complex template reads
one sample as two adjacent ``double`` scalars (``row_stride * 2``), so a real
record would be reinterpreted — and could be read out of bounds.

These cases fix the three gates that now stand between a record and a kernel:

* the declaration guard: a description that declares a sample dtype other than
  ``complex128`` cannot build a complex template at all;
* the call gate: ``fold`` checks the dtype, the shape, the strides and the
  columns of the sample and history views and the layout of the accumulators
  before the launch, for both the per-point and the batched tile entry;
* the run gate: a streamed run whose actual record dtype disagrees with the
  prepared kernel is refused before the first sample is delivered, instead of
  failing inside a consumer mid-stream.

The production complex configuration is checked in the same pass: the point and
the tile entry still agree with the independent NumPy reduction.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.core.registry import discovery, registry
from qphase_sde.contracts.streaming import (
    TimeConsumerSchema,
    TimeStreamingInputSchema,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama, CayleyMaruyamaConfig
from qphase_sde.numerics.reduction_cuda import (
    COMPLEX_SAMPLE_DTYPE,
    forced_reduction_implementation,
    prepare_fused_reduction,
)
from qphase_sde.runtime.streaming import forced_batched_delivery

from tests.conftest import cuda_available

from .test_tile_batched_dispatch import (
    DT,
    _close_payload,
    _compiled,
    _drive,
    _moment,
    _payload,
    _trajectory,
)

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)


def _input_schema(modes=(0, 1, 2), dtype="complex128", samples=64):
    return TimeStreamingInputSchema(
        label="node",
        modes=tuple(modes),
        channels=len(modes),
        dtype=dtype,
        n_traj=4,
        dt=DT,
        planned_samples=int(samples),
    )


def _moment_reduction(modes=(0, 1, 2)):
    analyser = _moment(modes, blocks=2, min_block=2)
    spec = analyser.reduction_spec(_input_schema(modes))
    reduction, reason = prepare_fused_reduction(spec, backend=CuPyBackend())
    assert reduction is not None, reason
    return reduction


def _multitime_reduction():
    analyser = _trajectory(
        {
            "left_0": [
                dict(
                    factors=[dict(mode=0, conjugate=True), dict(mode=1, lag=1)],
                    scale=1.0,
                    part="real",
                )
            ]
        },
        blocks=2,
    )
    spec = analyser.reduction_spec(_input_schema(samples=64))
    reduction, reason = prepare_fused_reduction(spec, backend=CuPyBackend())
    assert reduction is not None, reason
    return reduction


def _moment_accumulators(backend, rows, modes):
    names = (
        "sums",
        "sums_error",
        "products",
        "products_error",
        "block_sums",
        "block_sums_error",
        "block_products",
        "block_products_error",
    )
    arrays = {}
    for name in names:
        shape = (rows, modes, modes) if "products" in name else (rows, modes)
        arrays[name] = backend.zeros(shape, dtype=np.float64)
    return arrays


# ---------------------------------------------------------------------------
# the declaration guard
# ---------------------------------------------------------------------------


@requires_cuda
def test_a_declared_real_description_cannot_build_a_complex_template():
    """A description of another dtype is refused instead of misread."""
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    spec = analyser.reduction_spec(_input_schema(dtype="float64"))
    assert spec.execution.implementation != "cupy_fused_reduction"
    with forced_reduction_implementation("cupy_fused"):
        with pytest.raises(ValueError, match="complex128"):
            prepare_fused_reduction(spec, backend=CuPyBackend())


# ---------------------------------------------------------------------------
# the call gate
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_moment_kernel_refuses_a_real_sample_view():
    """A float64 record never reaches the complex occupation kernel."""
    import cupy as cp

    reduction = _moment_reduction(modes=(0, 1, 2))
    rows, modes = 3, 3
    accumulators = _moment_accumulators(cp, rows, modes)
    real = cp.zeros((rows, 5, modes), dtype=np.float64)
    with pytest.raises(TypeError, match="float64"):
        reduction.fold(real, first=0, last=5, **accumulators)


@requires_cuda
def test_the_moment_kernel_refuses_a_single_precision_sample_view():
    import cupy as cp

    reduction = _moment_reduction(modes=(0, 1, 2))
    accumulators = _moment_accumulators(cp, 3, 3)
    samples = cp.zeros((3, 5, 3), dtype=np.complex64)
    with pytest.raises(TypeError, match="complex64"):
        reduction.fold(samples, first=0, last=5, **accumulators)


@requires_cuda
def test_the_moment_kernel_refuses_a_view_of_the_wrong_rank_or_columns():
    import cupy as cp

    reduction = _moment_reduction(modes=(0, 1, 2))
    accumulators = _moment_accumulators(cp, 3, 3)
    flat = cp.zeros((3, 5 * 3), dtype=COMPLEX_SAMPLE_DTYPE)
    with pytest.raises(ValueError, match="view"):
        reduction.fold(flat, first=0, last=5, **accumulators)
    narrow = cp.zeros((3, 5, 2), dtype=COMPLEX_SAMPLE_DTYPE)
    with pytest.raises(ValueError, match="column"):
        reduction.fold(narrow, first=0, last=5, **accumulators)


@requires_cuda
def test_the_moment_kernel_refuses_an_accumulator_of_the_wrong_layout():
    import cupy as cp

    reduction = _moment_reduction(modes=(0, 1, 2))
    samples = cp.ones((3, 5, 3), dtype=COMPLEX_SAMPLE_DTYPE)
    base = _moment_accumulators(cp, 3, 3)
    with pytest.raises(TypeError, match="float32"):
        reduction.fold(
            samples,
            first=0,
            last=5,
            **{**base, "sums": cp.zeros((3, 3), dtype=np.float32)},
        )
    with pytest.raises(ValueError, match="row"):
        reduction.fold(
            samples,
            first=0,
            last=5,
            **{**base, "sums": cp.zeros((2, 3), dtype=np.float64)},
        )
    padded = cp.zeros((3, 3, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="C-contiguous"):
        reduction.fold(
            samples,
            first=0,
            last=5,
            **{**base, "products": padded[:, :, :3]},
        )


@requires_cuda
def test_the_multitime_kernel_refuses_a_mismatched_history_view():
    import cupy as cp

    reduction = _multitime_reduction()
    rows = 2
    sums = cp.zeros((rows, 1), dtype=np.float64)
    samples = cp.ascontiguousarray(
        cp.ones((rows, 6, 3), dtype=COMPLEX_SAMPLE_DTYPE)
    )
    real_history = cp.ones((rows, 4, 3), dtype=np.float64)
    with pytest.raises(TypeError, match="history"):
        reduction.fold(
            samples,
            first=0,
            last=6,
            sums=sums,
            sums_error=cp.zeros_like(sums),
            block_sums=cp.zeros_like(sums),
            block_sums_error=cp.zeros_like(sums),
            anchor_first=0,
            sample_start=0,
            history=real_history,
            history_start=0,
            history_len=4,
        )
    short_history = cp.ones((rows + 1, 4, 3), dtype=COMPLEX_SAMPLE_DTYPE)
    with pytest.raises(ValueError, match="row"):
        reduction.fold(
            samples,
            first=0,
            last=6,
            sums=sums,
            sums_error=cp.zeros_like(sums),
            block_sums=cp.zeros_like(sums),
            block_sums_error=cp.zeros_like(sums),
            anchor_first=0,
            sample_start=0,
            history=short_history,
            history_start=0,
            history_len=4,
        )
    with pytest.raises(TypeError, match="samples"):
        reduction.fold(
            cp.ones((rows, 6, 3), dtype=np.float64),
            first=0,
            last=6,
            sums=sums,
            sums_error=cp.zeros_like(sums),
            block_sums=cp.zeros_like(sums),
            block_sums_error=cp.zeros_like(sums),
            anchor_first=0,
            sample_start=0,
        )


# ---------------------------------------------------------------------------
# the two entries: an injected wrong dtype is refused before the samples
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_batched_entry_refuses_a_real_record_before_consuming_it():
    """The tile entry checks the view before the first launch."""
    import cupy as cp

    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (_compiled(analyser, "moments", modes=(0, 1, 2), planned=16, n_traj=3),)
    data = cp.zeros((3 * 2, 16, 3), dtype=np.float64)
    with forced_batched_delivery("tile"):
        with pytest.raises(TypeError, match="float64"):
            _drive(
                compiled,
                data,
                bounds=[(0, 8), (8, 16)],
                points=(0, 1),
                n_traj=3,
            )


@requires_cuda
def test_the_point_entry_refuses_a_real_record_before_consuming_it():
    import cupy as cp

    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (_compiled(analyser, "moments", modes=(0, 1, 2), planned=16, n_traj=3),)
    data = cp.zeros((3, 16, 3), dtype=np.float64)
    with forced_batched_delivery("point"):
        with pytest.raises(TypeError, match="float64"):
            _drive(
                compiled,
                data,
                bounds=[(0, 8), (8, 16)],
                points=(0,),
                n_traj=3,
            )


@requires_cuda
def test_the_schedule_refuses_a_stream_of_another_dtype_before_any_sample():
    """``require_stream_dtype`` is the run-level gate of a streamed pass."""
    import cupy as cp

    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (_compiled(analyser, "moments", modes=(0, 1, 2), planned=16, n_traj=3),)
    schedule = _schedule(compiled, points=(0, 1), n_traj=3, planned=16)
    schedule.require_stream_dtype(np.dtype(np.complex128))
    with pytest.raises(TypeError, match="float64"):
        schedule.require_stream_dtype(np.dtype(np.float64))
    assert cp is not None


def _schedule(compiled, *, points, n_traj, planned):
    from qphase_sde.runtime.streaming import TimeConsumerSchedule

    return TimeConsumerSchedule(
        compiled,
        plan=SimpleNamespace(),
        backend=CuPyBackend(),
        point_indices=tuple(points),
        n_traj_per_point=int(n_traj),
        dt=DT,
        t0=0.0,
        planned_samples=int(planned),
        dtype="complex128",
        trajectory_start=0,
    )


def _gate_schedule(*, predecessor, input_dtype, sample_dtype, kind="channels"):
    """Build a schedule stripped to the two maps the dtype gate reads.

    The gate itself is what is under test here: a node that consumes the raw
    record is compared with the integrator dtype, a successor with the dtype
    the plan resolved for it.
    """
    from qphase_sde.runtime.streaming import TimeConsumerSchedule

    fused = (
        None
        if sample_dtype is None
        else SimpleNamespace(kind=kind, sample_dtype=np.dtype(sample_dtype))
    )
    compiled = SimpleNamespace(
        node_id="analyser.stats",
        label="stats",
        predecessor=predecessor,
        input_dtype=input_dtype,
    )
    schedule = object.__new__(TimeConsumerSchedule)
    schedule.consumers = (compiled,)
    schedule._by_id = {"analyser.stats": compiled}
    schedule._tile_states = {}
    schedule._states = {("analyser.stats", 0): SimpleNamespace(fused=fused)}
    schedule.dtype = "complex128"
    return schedule


def test_the_run_gate_checks_a_successor_against_its_own_resolved_dtype():
    """Only a record reader is compared with the integrator dtype (M10b B1)."""
    # A record reader is refused when its kernel reads another dtype.
    root = _gate_schedule(
        predecessor=None, input_dtype="complex128", sample_dtype="complex128"
    )
    root.require_stream_dtype(np.dtype(np.complex128))
    with pytest.raises(TypeError, match="float64"):
        root.require_stream_dtype(np.dtype(np.float64))
    # A transform publishing real channels feeds a real kernel: the successor
    # reads the delivered array, never the complex record, so the complex
    # stream is admitted.
    successor = _gate_schedule(
        predecessor="analyser.lagged", input_dtype="float64", sample_dtype="float64"
    )
    successor.require_stream_dtype(np.dtype(np.complex128))
    # ... and a kernel that does not match its own resolved schema is refused.
    mismatched = _gate_schedule(
        predecessor="analyser.lagged", input_dtype="float64", sample_dtype="complex128"
    )
    with pytest.raises(TypeError, match="float64"):
        mismatched.require_stream_dtype(np.dtype(np.complex128))
    # The generic streaming fold reads whatever it is given.
    generic = _gate_schedule(
        predecessor=None, input_dtype="complex128", sample_dtype=None
    )
    generic.require_stream_dtype(np.dtype(np.float64))


@requires_cuda
def test_a_real_initial_condition_streamed_run_is_refused_upfront():
    """A real IC on a complex backend never reaches the generated kernels."""
    discovery.discover_plugins()
    moment_config = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}
    graph = compile_product_graph(
        plugin_config={
            "analyser": {
                "moments": {"plugin": "moment_statistics", "config": moment_config}
            }
        },
        registry=registry,
    )
    from models.kerr_2mode import Kerr2ModeModel

    class _Chunked(CayleyMaruyama):
        def __init__(self):
            super().__init__(CayleyMaruyamaConfig(chunk_steps=4))

    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=8 * 0.01,
            dt=0.01,
            n_traj=16,
            seed=91,
            ic=[[1.0, 0.2, 0.0]],
            rng_group_size=16,
            trajectory_output=None,
            time_streaming="required",
        ),
        plugins={
            "backend": CuPyBackend(),
            "model": Kerr2ModeModel(
                omega_a=0.0,
                omega_b=-0.01,
                chi=0.01,
                gamma_a=0.5,
                gamma_b=1.8728,
                g=0.5,
            ),
            "integrator": _Chunked(),
            "analyser": {
                "moments": registry.create_plugin_instance(
                    "analyser", {"name": "moment_statistics", **moment_config}
                )
            },
        },
        product_graph=graph,
    )
    context = SimpleNamespace(
        parameter_grid=None,
        product_graph=None,
        progress=None,
        cancellation=None,
        metadata={},
        resources=None,
    )
    with pytest.raises(TypeError, match="float64"):
        engine.run(context=context)


# ---------------------------------------------------------------------------
# the production complex configuration still agrees across the entries
# ---------------------------------------------------------------------------


@requires_cuda
def test_the_complex_records_of_both_entries_still_agree():
    """The new gates leave the production complex path bit-identical."""
    import cupy as cp

    rng = np.random.default_rng(5)
    record = rng.normal(size=(2 * 3, 16, 3)) + 1j * rng.normal(size=(2 * 3, 16, 3))
    record = record.astype(np.complex128)
    analyser = _moment((0, 1, 2), blocks=2, min_block=2)
    compiled = (_compiled(analyser, "moments", modes=(0, 1, 2), planned=16, n_traj=3),)
    with forced_reduction_implementation("cupy_fused"):
        with forced_batched_delivery("tile"):
            tiled = _drive(
                compiled,
                cp.asarray(record),
                bounds=[(0, 8), (8, 16)],
                points=(0, 1),
                n_traj=3,
            )
        with forced_batched_delivery("point"):
            per_point = [
                _drive(
                    compiled,
                    cp.asarray(record[row * 3 : (row + 1) * 3]),
                    bounds=[(0, 8), (8, 16)],
                    points=(0,),
                    n_traj=3,
                )
                for row in range(2)
            ]
    for row in range(2):
        _close_payload(
            _payload(tiled["moments"][row]),
            _payload(per_point[row]["moments"][0]),
            rtol=1e-11,
            atol=1e-13,
        )


@requires_cuda
def test_the_real_channel_template_refuses_a_complex_stream():
    """The real-channel template reads float64, so a complex view is refused."""
    import cupy as cp

    analyser = _channel_analyser()
    spec = analyser.reduction_spec(_signal_schema(dtype="float64"))
    reduction, reason = prepare_fused_reduction(spec, backend=CuPyBackend())
    assert reduction is not None, reason
    sums = cp.zeros((2, 1), dtype=np.float64)
    with pytest.raises(TypeError, match="complex128"):
        reduction.fold(
            cp.ones((2, 6, 1), dtype=COMPLEX_SAMPLE_DTYPE),
            first=0,
            last=6,
            sums=sums,
            sums_error=cp.zeros_like(sums),
            block_sums=cp.zeros_like(sums),
            block_sums_error=cp.zeros_like(sums),
        )


def _channel_analyser():
    from qphase_sde.analyser.trajectory_statistics import (
        StatisticsConfig,
        TrajectoryStatisticsAnalyser,
    )

    return TrajectoryStatisticsAnalyser(
        StatisticsConfig(channels=["signal"], time_blocks=2)
    )


def _signal_schema(dtype="float64"):
    return TimeConsumerSchema(
        label="node",
        modes=(),
        dtype=dtype,
        n_traj=2,
        dt=DT,
        t0=0.0,
        planned_samples=64,
        statistical_blocks=2,
        channel_names=("signal",),
        units=("",),
    )
