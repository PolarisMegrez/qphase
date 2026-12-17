"""T13 (§15.2): allocation interception on the planning path.

The planner may never construct an object whose length equals the whole time
axis — not a CPU times vector, not a single-channel temporary. The guard below
patches the NumPy array constructors (and the CuPy ones when the package is
installed, which is what the backend entry points reach) and refuses any
allocation above a small element limit.

A large plan runs under the guard clean, a deliberately injected violation is
caught, and a small real execution runs clean, so the guard itself is shown to
be neither blind nor trigger-happy.
"""

from __future__ import annotations

import functools
import operator
import traceback
from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.registry import discovery, registry
from qphase.data import (
    DataKind,
    ExternalInputBinding,
    GraphEdge,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
)
from qphase_sde.contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    TimeStreamingDeclaration,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.planning import build_plan_report

from ..conftest import StubTimeConsumer

MIB = 1024**2
GIB = 1024**3
SMOKE_STEPS = 50_000_000


class AllocationViolationError(AssertionError):
    """An array the size of the whole time axis was constructed."""


def _shape_elements(shape):
    if isinstance(shape, (int, np.integer)):
        return int(shape)
    if shape is None:
        return 1
    return int(functools.reduce(operator.mul, (int(size) for size in shape), 1))


def _arange_elements(*args, **kwargs):
    step = kwargs.get("step")
    if step is None and len(args) > 2:
        step = args[2]
    step = 1 if step is None else step
    if len(args) == 1:
        start, stop = 0, args[0]
    elif len(args) >= 2:
        start, stop = args[0], args[1]
    else:
        start, stop = kwargs.get("start"), kwargs.get("stop")
    if stop is None:
        return 0
    if step == 0:
        return 0
    return max(0, int(np.ceil((float(stop) - float(start)) / float(step))))


class _AllocationGuard:
    """Refuse any array construction above ``max_elements``."""

    def __init__(self, *, max_elements: int) -> None:
        self.max_elements = int(max_elements)
        self.violations: list[str] = []
        self.max_seen = 0
        self.calls = 0
        self._restores: list[tuple[object, str, object]] = []

    def _check(self, name: str, elements: int) -> None:
        self.calls += 1
        self.max_seen = max(self.max_seen, elements)
        if elements <= self.max_elements:
            return
        frames = [
            frame
            for frame in traceback.extract_stack()[:-2]
            if "site-packages" not in frame.filename
        ]
        where = " <- ".join(
            f"{frame.name} ({frame.filename}:{frame.lineno})"
            for frame in frames[-3:][::-1]
        )
        message = (
            f"{name} constructed {elements} elements (limit {self.max_elements}); "
            f"call chain: {where}"
        )
        self.violations.append(message)
        raise AllocationViolationError(message)

    def _patch(self, owner: object, name: str, elements_of) -> None:
        original = getattr(owner, name)

        @functools.wraps(original)
        def guarded(*args, **kwargs):
            self._check(name, elements_of(*args, **kwargs))
            return original(*args, **kwargs)

        self._restores.append((owner, name, original))
        setattr(owner, name, guarded)

    def __enter__(self) -> _AllocationGuard:
        def shape_of(*args, **kwargs):
            return _shape_elements(args[0] if args else kwargs.get("shape"))

        for module in (np, _cupy()):
            if module is None:
                continue
            for name in ("zeros", "empty", "ones", "full"):
                if hasattr(module, name):
                    self._patch(module, name, shape_of)
            if hasattr(module, "arange"):
                self._patch(module, "arange", _arange_elements)
            if hasattr(module, "linspace"):
                self._patch(
                    module,
                    "linspace",
                    lambda *args, **kwargs: int(
                        kwargs.get("num", args[2] if len(args) > 2 else 50)
                    ),
                )
            for name in ("zeros_like", "empty_like", "ones_like"):
                if hasattr(module, name):
                    self._patch(
                        module,
                        name,
                        lambda *args, **kwargs: _shape_elements(
                            getattr(args[0] if args else kwargs.get("a"), "shape", ())
                        ),
                    )
            if hasattr(module, "repeat"):
                self._patch(
                    module,
                    "repeat",
                    lambda *args, **kwargs: _shape_elements(
                        getattr(args[0], "shape", ())
                    )
                    * int(_repeat_count(args, kwargs)),
                )
        return self

    def __exit__(self, *exc_info) -> None:
        for owner, name, original in reversed(self._restores):
            setattr(owner, name, original)
        self._restores.clear()


def _repeat_count(args, kwargs):
    count = kwargs.get("repeats")
    if count is None:
        for value in args[1:]:
            if isinstance(value, (int, np.integer)):
                count = value
                break
            if hasattr(value, "size"):
                count = int(value.max())
                break
    return 1 if count is None else count


def _cupy():
    try:
        import cupy
    except Exception:  # noqa: BLE001 - the CPU lane has no CuPy
        return None
    return cupy


# ---------------------------------------------------------------------------
# the doubles of the large plan
# ---------------------------------------------------------------------------


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "cupy"


class _Model:
    name = "guard_model"
    n_modes = 3
    noise_dim = 6
    noise_basis = "real"
    params: dict = {}

    def drift(self, y, t, params):
        del t, params
        return np.zeros_like(y)

    def diffusion(self, y, t, params):
        del t, params
        return np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim))


class _TimeAnalyser:
    def __init__(self, *, reducer=False):
        self.reducer_enabled = reducer

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=TimeStreamingDeclaration(real_channels=12),
        )

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

    def time_consumer(self):
        declaration = TimeStreamingDeclaration(real_channels=12)
        return StubTimeConsumer(declaration)

    def reducer(self):
        return object() if self.reducer_enabled else None


def _chain_graph():
    transform = ProductNode(
        node_id="analyser.transform",
        producer="analyser:transform",
        requirements=[
            ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
        ],
        outputs=[
            ProductDeclaration(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                fields=["value", "valid_length"],
            )
        ],
    )
    statistics = ProductNode(
        node_id="analyser.statistics",
        producer="analyser:statistics",
        requirements=[
            ProductRequirement(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                value_domain="real",
                required_fields=["value", "valid_length"],
            )
        ],
        outputs=[ProductDeclaration(name="statistics", kind=DataKind.STATISTICS)],
    )
    return ProductGraph(
        nodes=[transform, statistics],
        edges=[
            GraphEdge(
                producer="analyser.transform",
                product="signal",
                consumer="analyser.statistics",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.transform",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _smoke_config():
    return EngineConfig(
        t0=0.0,
        t1=SMOKE_STEPS * 0.01,
        dt=0.01,
        n_traj=128,
        seed=127,
        rng_group_size=128,
        analysis_stride=1,
        time_streaming="required",
        trajectory_batching="off",
        trajectory_output=None,
    )


# ---------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------


def test_fifty_million_step_plan_builds_no_time_axis_sized_array():
    with _AllocationGuard(max_elements=1_000_000) as guard:
        report = build_plan_report(
            config=_smoke_config(),
            grid=None,
            model=_Model(),
            backend=_Backend(),
            integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=2048)),
            analysers={
                "transform": _TimeAnalyser(),
                "statistics": _TimeAnalyser(reducer=True),
            },
            resources=SimpleNamespace(gpu_memory_fraction=0.75, memory_limit_mib=16384),
            device_memory=(80 * GIB, 80 * GIB),
            product_graph=_chain_graph(),
            job="guard-50m",
        )

    assert guard.violations == []
    samples = report["dimensions"]["time"]["analysis_samples"]
    assert samples == 50_000_001
    # Not even a small fraction of the axis: the planner allocates nothing that
    # scales with the number of samples.
    assert guard.max_seen < 4096
    assert guard.max_seen < samples // 10_000
    assert report["plan"]["budget"]["bounded_working_bytes"] < 1024 * MIB


def test_guard_catches_the_backend_array_entry_point():
    backend = NumpyBackend()
    with _AllocationGuard(max_elements=4096) as guard:
        with pytest.raises(AllocationViolationError, match="zeros"):
            backend.zeros((SMOKE_STEPS + 1,), dtype=np.float64)
        with pytest.raises(AllocationViolationError, match="empty"):
            backend.empty((128, SMOKE_STEPS + 1), dtype=np.complex128)
    assert len(guard.violations) == 2


def test_guard_catches_an_injected_planner_allocation(monkeypatch):
    from qphase_sde.planning import streaming

    original = streaming._chunk_profile

    def leaky_chunk_profile(schedule, total_steps, chunk_steps):
        np.zeros(total_steps + 1)
        return original(schedule, total_steps, chunk_steps)

    monkeypatch.setattr(streaming, "_chunk_profile", leaky_chunk_profile)

    config = EngineConfig(
        t0=0.0,
        t1=100.0,
        dt=0.01,
        n_traj=4,
        seed=1,
        rng_group_size=4,
        time_streaming="required",
        trajectory_batching="off",
        trajectory_output=None,
    )
    with _AllocationGuard(max_elements=4096) as guard:
        with pytest.raises(AllocationViolationError) as excinfo:
            build_plan_report(
                config=config,
                grid=None,
                model=_Model(),
                backend=_Backend(),
                integrator=SimpleNamespace(config=SimpleNamespace(chunk_steps=2048)),
                analysers={
                    "transform": _TimeAnalyser(),
                    "statistics": _TimeAnalyser(reducer=True),
                },
                resources=SimpleNamespace(
                    gpu_memory_fraction=0.75, memory_limit_mib=16384
                ),
                device_memory=(80 * GIB, 80 * GIB),
                product_graph=_chain_graph(),
                job="leak",
            )
    message = str(excinfo.value)
    assert "leaky_chunk_profile" in message
    assert "10001 elements" in message
    assert guard.violations and guard.max_seen == 10_001


def test_a_small_real_execution_runs_clean_under_the_guard():
    discovery.discover_plugins()
    section = {
        "moments": {"plugin": "moment_statistics", "config": {"modes": [0, 1, 2]}}
    }
    analyser = registry.create_plugin_instance(
        "analyser", {"name": "moment_statistics", "modes": [0, 1, 2]}
    )
    from qphase_sde.graph import compile_product_graph

    graph = compile_product_graph(
        plugin_config={"analyser": section}, registry=registry
    )
    config = EngineConfig(
        t0=0.0,
        t1=0.05,
        dt=0.01,
        n_traj=4,
        seed=13,
        ic=[["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]],
        rng_group_size=4,
        time_streaming="auto",
        trajectory_output=None,
    )
    engine = Engine(
        config=config,
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": _Model(),
            "analyser": {"moments": analyser},
        },
        product_graph=graph,
    )
    with _AllocationGuard(max_elements=65_536) as guard:
        result = engine.run()
    assert guard.violations == []
    assert "moments" in result.products
    # A short run legitimately allocates batch-sized arrays, and the guard saw
    # them: it is measuring, not skipping.
    assert 0 < guard.max_seen <= 65_536
