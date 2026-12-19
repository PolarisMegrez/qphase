"""M4a: the real multitime transform and early-stopped anchor propagation.

The retained M3 remark: a transform that drops trailing anchors reports its own
stream length, but a downstream node that received *nothing* inherited the
upstream record length instead of zero. These tests drive the scheduler with
the real ``multitime_observable`` transform (lag 1, so ``S`` samples give
``S - 1`` anchors) and one anchor consumer:

* an early stop after 10 samples hands the consumer exactly 9 anchors;
* an early stop before the first anchor completes hands it an empty stream
  (length 0, never the 10 upstream samples);
* a reduction that segments by the final record length refuses the early stop
  explicitly, and the planner blocks it before a single step.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.registry import discovery
from qphase.data import (
    DataKind,
    ExternalInputBinding,
    GraphEdge,
    ProductDeclaration,
    ProductGraph,
    ProductNode,
    ProductRequirement,
)
from qphase_sde.analyser.multitime_observable import MultitimeObservableAnalyser
from qphase_sde.analyser.trajectory_statistics import TrajectoryStatisticsAnalyser
from qphase_sde.contracts.analyser import TimeStreamingDeclaration
from qphase_sde.contracts.streaming import (
    TimeChunk,
    TimeChunkEnd,
    TimeConsumerCapabilities,
)
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama
from qphase_sde.planning import SDEMemoryPlanningError, StreamedPlanUnavailableError
from qphase_sde.runtime.streaming import (
    TimeConsumerSchedule,
    compile_time_consumers,
)

LAG_OBSERVABLES = {"lag": [{"factors": [{"mode": 0, "lag": 1}]}]}


class _AnchorProbe:
    """A time consumer that only records what the scheduler handed it.

    It declares ``supports_early_termination=True`` (a length-independent
    reduction), so it is the consumer that may legally accept a stopped stream;
    the statistics reduction below may not.
    """

    def __init__(self) -> None:
        self.declaration = TimeStreamingDeclaration(
            real_channels=1,
            supports_early_termination=True,
            requires_known_length=False,
            channel_names=("lag",),
            units=("1",),
        )

    def execution_capabilities(self):
        from qphase_sde.contracts.analyser import AnalyserExecutionCapabilities

        return AnalyserExecutionCapabilities(
            supports_time_streaming=True, time_streaming=self.declaration
        )

    def time_consumer(self):
        return self

    def capabilities(self) -> TimeConsumerCapabilities:
        return TimeConsumerCapabilities(
            kind="time_reduction",
            bounded_state=True,
            supports_early_termination=True,
            real_channels=1,
        )

    def prepare(self, schema, plan, backend):
        del plan, backend
        return SimpleNamespace(
            ranges=[],
            values=[],
            end=None,
            names=tuple(schema.channel_names),
            units=tuple(schema.units),
        )

    def consume(self, chunk, state, context):
        del context
        state.ranges.append((int(chunk.sample_start), int(chunk.sample_stop)))
        state.values.append(np.asarray(chunk.samples))

    def finalize(self, state, end):
        concatenated = (
            np.concatenate(state.values, axis=1)
            if state.values
            else np.zeros((2, 0, 1))
        )
        return {
            "anchors": tuple(state.ranges),
            "stream_length": int(end.valid_samples),
            "stopped_early": bool(end.stopped_early),
            "values": concatenated,
        }

    def checkpoint(self, state):  # pragma: no cover - not exercised here
        return {}

    def restore(self, snapshot, plan, backend):  # pragma: no cover
        return None


def _anchor_graph(downstream="anchors", *, analyser=None):
    """``trajectories -> multitime (lag 1) -> one anchor consumer``."""
    consumer_analyser = analyser or _AnchorProbe()
    requirements = (
        consumer_analyser.input_requirements()
        if hasattr(consumer_analyser, "input_requirements")
        else [
            ProductRequirement(
                name="signal",
                kind=DataKind.TIME_SERIES,
                quantity="sampled_observable",
                value_domain="real",
                required_fields=["value", "valid_length"],
            )
        ]
    )
    outputs = (
        list(consumer_analyser.output_specs(label=downstream))
        if hasattr(consumer_analyser, "output_specs")
        else [ProductDeclaration(name=downstream, kind=DataKind.STATISTICS)]
    )
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id="analyser.multitime",
                producer="analyser:multitime_observable",
                requirements=[
                    ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
                ],
                outputs=[
                    ProductDeclaration(
                        name="multitime",
                        kind=DataKind.TIME_SERIES,
                        quantity="sampled_observable",
                        fields=["value", "valid_length"],
                    )
                ],
            ),
            ProductNode(
                node_id=f"analyser.{downstream}",
                producer="analyser:probe",
                requirements=requirements,
                outputs=outputs,
            ),
        ],
        edges=[
            GraphEdge(
                producer="analyser.multitime",
                product="multitime",
                consumer=f"analyser.{downstream}",
                requirement=requirements[0].name,
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.multitime",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


def _schedule(*, analyser=None, planned_samples=41, n_traj=2):
    transform = MultitimeObservableAnalyser(observables=LAG_OBSERVABLES, units="1")
    consumer = analyser or _AnchorProbe()
    analysers = {"multitime": transform, "anchors": consumer}
    graph = _anchor_graph(analyser=analyser)
    compiled = compile_time_consumers(
        graph,
        analysers,
        record_modes=(0,),
        record_dtype="complex128",
        n_traj=n_traj,
        sample_t0=0.0,
        planned_samples=planned_samples,
        sample_dt=0.02,
    )
    schedule = TimeConsumerSchedule(
        compiled,
        plan=None,
        backend=NumpyBackend(),
        point_indices=(0,),
        n_traj_per_point=n_traj,
        dt=0.02,
        t0=0.0,
        planned_samples=planned_samples,
        dtype="complex128",
    )
    return schedule, transform, consumer


def _record_chunk(start: int, stop: int, *, n_traj=2, dt=0.02):
    """Build a chunk whose sample ``j`` carries ``(j + 1) + 1j * (j + 2)``."""
    index = np.arange(start, stop, dtype=np.float64)
    samples = np.zeros((n_traj, stop - start, 1), dtype=complex)
    samples[:, :, 0] = (index + 1.0) + 1j * (index + 2.0)
    return TimeChunk(
        samples=samples,
        modes=(0,),
        sample_start=int(start),
        sample_stop=int(stop),
        t0=start * dt,
        dt=dt,
        valid_length=int(stop) - int(start),
        end=TimeChunkEnd(
            final=False,
            steps_completed=int(stop),
            total_steps=40,
            valid_samples=int(stop),
        ),
        sequence=0,
        point_index=0,
        trajectory_start=0,
        step_range=(int(start), int(stop)),
    )


def _end(valid_samples: int, *, stopped_early: bool):
    return TimeChunkEnd(
        final=True,
        stopped_early=stopped_early,
        stop_reason="observer:probe" if stopped_early else None,
        steps_completed=int(valid_samples),
        total_steps=40,
        valid_samples=int(valid_samples),
    )


def test_an_early_stop_hands_the_consumer_the_real_anchor_count():
    """M4a: 10 delivered samples with lag 1 give the consumer exactly 9 anchors."""
    schedule, _, probe = _schedule()
    schedule.consume(_record_chunk(0, 10))
    products = schedule.finalize(_end(10, stopped_early=True))
    delivered = products["anchors"][0]
    assert delivered["stream_length"] == 9
    assert delivered["stopped_early"] is True
    assert delivered["anchors"] == ((0, 9),)
    # The real part of the lag-1 sample: anchors 0..8 carry 2 .. 10.
    np.testing.assert_allclose(
        delivered["values"][:, :, 0],
        np.tile(np.arange(2.0, 11.0), (2, 1)),
    )
    schedule.release()


def test_an_early_stop_before_the_first_anchor_gives_an_empty_stream():
    """M4a: no anchor was completed, so the consumer's stream length is zero."""
    schedule, _, _ = _schedule()
    schedule.consume(_record_chunk(0, 1))
    products = schedule.finalize(_end(1, stopped_early=True))
    delivered = products["anchors"][0]
    assert delivered["anchors"] == ()
    assert delivered["stream_length"] == 0, (
        "a downstream node that received no anchor must not inherit the "
        "upstream record length"
    )
    schedule.release()


def test_a_stopped_stream_still_delivers_every_completed_anchor():
    """The anchors completed before the stop are all there, none twice."""
    schedule, _, _ = _schedule()
    schedule.consume(_record_chunk(0, 4))
    schedule.consume(_record_chunk(4, 10))
    products = schedule.finalize(_end(10, stopped_early=True))
    delivered = products["anchors"][0]
    assert delivered["anchors"] == ((0, 3), (3, 9))
    assert delivered["stream_length"] == 9
    np.testing.assert_allclose(
        delivered["values"][:, :, 0], np.tile(np.arange(2.0, 11.0), (2, 1))
    )
    schedule.release()


def test_a_length_dependent_reduction_refuses_an_early_stop():
    """M4a: the statistics reduction cannot segment an unknown final length."""
    statistics = TrajectoryStatisticsAnalyser(
        channels=["lag"], time_blocks=2, units="1"
    )
    schedule, _, _ = _schedule(analyser=statistics)
    schedule.consume(_record_chunk(0, 10))
    with pytest.raises(StreamedPlanUnavailableError, match="cannot segment"):
        schedule.finalize(_end(10, stopped_early=True))
    schedule.release()


class _Decay:
    """A one-mode deterministic decay: the record is a fixed sequence."""

    name = "early_stop_decay"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params: dict[str, object] = {}

    def drift(self, y, t, params):
        del t, params
        return -y

    def diffusion(self, y, t, params):
        del t, params
        return np.zeros(y.shape + (1,))


def test_the_planner_blocks_a_length_dependent_reduction_with_a_stopping_observer():
    """M4a: a possible early stop is a planning blocker for a segmented reduction."""
    discovery.discover_plugins()
    from qphase_sde.observer import FirstPassageObserver

    statistics = TrajectoryStatisticsAnalyser(channels=["lag"], time_blocks=2)
    graph = _anchor_graph(analyser=statistics)
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.4,
            dt=0.01,
            n_traj=2,
            seed=5,
            ic=[["1.0+0.0j"]],
            rng_group_size=2,
            trajectory_output=None,
            time_streaming="required",
        ),
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": _Decay(),
            "analyser": {
                "multitime": MultitimeObservableAnalyser(observables=LAG_OBSERVABLES),
                "anchors": statistics,
            },
            "observer": {
                "first_passage": FirstPassageObserver(
                    rule="state_norm",
                    threshold=0.5,
                    direction="above",
                    check_interval_steps=5,
                    action="stop_batch",
                )
            },
        },
        product_graph=graph,
    )
    with pytest.raises(SDEMemoryPlanningError, match="final record length"):
        engine.run(
            context=SimpleNamespace(
                parameter_grid=None,
                product_graph=graph,
                progress=None,
                cancellation=None,
                metadata={},
            )
        )
