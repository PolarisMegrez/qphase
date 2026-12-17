"""The time-consumer contract: chunks, ownership, capabilities and both halves.

A declared time-streaming capability without an implementation is not a
capability, and neither is an implementation without its declaration: the
planner checks the two halves against each other (§6.2). These tests pin that
down together with the ownership rules of one chunk (§5.2, §8.2.1).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qphase.data import (
    DataKind,
    ExternalInputBinding,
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
from qphase_sde.contracts.streaming import (
    ObserverStreamingDeclaration,
    TimeChunk,
    TimeChunkEnd,
    TimeConsumer,
    TimeConsumerCapabilities,
    TimeConsumerContext,
    TimeConsumerContractError,
    TimeConsumerSchema,
    TimeStreamingInputSchema,
    observer_streaming_declarations,
    owned_copy,
    time_consumer_support,
)
from qphase_sde.planning import (
    SDEMemoryPlanningError,
    build_execution_plan,
    typed_time_scope,
)


class _Backend:
    config = SimpleNamespace(float_dtype="float64")

    def backend_name(self):
        return "numpy"


class _Model:
    name = "contract_model"
    n_modes = 2
    noise_dim = 4
    params: dict = {}


class _Integrator:
    config = SimpleNamespace(chunk_steps=4)


def _graph():
    return ProductGraph(
        nodes=[
            ProductNode(
                node_id="analyser.moments",
                producer="analyser:moment_statistics",
                requirements=[
                    ProductRequirement(name="trajectories", kind=DataKind.TIME_SERIES)
                ],
                outputs=[ProductDeclaration(name="moments", kind=DataKind.STATISTICS)],
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.moments",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )


class _Consumer:
    """Minimal consumer double with switchable contract defects."""

    def __init__(self, **overrides):
        self.overrides = dict(overrides)
        self.consumed: list[tuple[int, int]] = []
        self.finalized = 0

    def capabilities(self):
        options = {
            "kind": "time_reduction",
            "bounded_state": True,
            "max_lookahead_samples": 0,
            "supports_early_termination": False,
            "state_bytes_per_trajectory": 0,
            "state_bytes_per_point": 0,
        }
        options.update(self.overrides)
        return TimeConsumerCapabilities(**options)

    def prepare(self, schema, plan, backend):
        return {"point": schema.point_index, "n_traj": schema.n_traj, "chunks": 0}

    def consume(self, chunk, state, context):
        del context
        state["chunks"] += 1
        self.consumed.append((chunk.sample_start, chunk.sample_stop))
        return None

    def finalize(self, state, end):
        del state, end
        self.finalized += 1
        return {"moments": "product"}

    def checkpoint(self, state):
        return {"chunks": state["chunks"]}

    def restore(self, snapshot, plan, backend):
        del plan, backend
        return {"point": 0, "n_traj": 0, "chunks": int(snapshot["chunks"])}


class _Analyser:
    def __init__(self, *, declaration=None, consumer="default", config=None):
        self.declaration = declaration
        self.consumer = consumer
        self.config = config

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=self.declaration is not None,
            time_streaming=self.declaration,
        )

    def time_consumer(self):
        if self.consumer == "default":
            return _Consumer()
        if self.consumer == "missing":
            return None
        return self.consumer

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

    def reducer(self):
        return object()


def _declaration(**overrides):
    options = {
        "max_lookahead_samples": 0,
        "real_channels": 2,
        "statistical_blocks": 3,
        "state_bytes_per_trajectory": 0,
        "state_bytes_per_point": 0,
    }
    options.update(overrides)
    return TimeStreamingDeclaration(**options)


# ---------------------------------------------------------------------------
# both halves of the contract
# ---------------------------------------------------------------------------


def test_declaration_without_implementation_is_not_a_capability():
    class _NoFactory(_Analyser):
        time_consumer = None

    with pytest.raises(TimeConsumerContractError, match="implements no TimeConsumer"):
        time_consumer_support(_NoFactory(declaration=_declaration()), label="moments")

    analyser = _Analyser(declaration=_declaration(), consumer=None)
    with pytest.raises(TimeConsumerContractError, match="returned None"):
        time_consumer_support(analyser, label="moments")


def test_implementation_without_declaration_is_not_a_time_consumer():
    analyser = _Analyser(declaration=None)
    assert time_consumer_support(analyser, label="moments") is None


def test_incomplete_consumer_object_is_refused():
    class _Incomplete(_Consumer):
        def checkpoint(self, state):  # pragma: no cover - never reached
            raise AssertionError

    incomplete = _Incomplete()
    incomplete.checkpoint = None
    analyser = _Analyser(declaration=_declaration(), consumer=incomplete)
    with pytest.raises(TimeConsumerContractError, match="does not implement"):
        time_consumer_support(analyser, label="moments")


@pytest.mark.parametrize(
    ("declaration", "implementation", "message"),
    [
        (_declaration(), {"max_lookahead_samples": 2}, "max_lookahead_samples"),
        (
            _declaration(requires_known_length=True),
            {"supports_early_termination": True},
            "requires_known_length",
        ),
        (_declaration(), {"bounded_state": False}, "unbounded"),
        (
            _declaration(statistical_blocks=3),
            {"state_bytes_per_trajectory": 64},
            "state sizes",
        ),
    ],
)
def test_declaration_and_implementation_must_agree(
    declaration, implementation, message
):
    consumer = _Consumer(**implementation)
    analyser = _Analyser(declaration=declaration, consumer=consumer)
    with pytest.raises(TimeConsumerContractError, match=message):
        time_consumer_support(analyser, label="moments")


def test_planner_reports_a_contract_mismatch_as_a_located_blocker():
    analyser = _Analyser(
        declaration=_declaration(), consumer=_Consumer(max_lookahead_samples=2)
    )
    scope = typed_time_scope(
        _graph(), {"moments": analyser}, analysis_stride=1, job="job"
    )
    blocker = next(
        item
        for item in scope.blockers
        if item.code == "time_consumer_contract_mismatch"
    )
    assert blocker.label == "moments"
    assert blocker.missing_capability == "time_consumer_implementation"
    assert "max_lookahead_samples" in blocker.available
    with pytest.raises(SDEMemoryPlanningError, match="max_lookahead_samples"):
        build_execution_plan(
            config=SimpleNamespace(
                t0=0.0,
                t1=0.4,
                dt=0.1,
                n_traj=2,
                seed=1,
                rng_group_size=2,
                analysis_stride=1,
                time_streaming="required",
                trajectory_output=None,
                adaptive=False,
                record_modes=None,
            ),
            grid=None,
            model=_Model(),
            backend=_Backend(),
            integrator=_Integrator(),
            analysers={"moments": analyser},
            resources=None,
            device_memory=None,
            product_graph=_graph(),
            job="job",
        )


def test_matching_halves_yield_a_support_record():
    analyser = _Analyser(declaration=_declaration(statistical_blocks=3))
    support = time_consumer_support(analyser, label="moments")
    assert support is not None
    assert support.declaration.statistical_blocks == 3
    assert support.capabilities.kind == "time_reduction"
    assert isinstance(support.consumer, TimeConsumer)


# ---------------------------------------------------------------------------
# chunk ownership
# ---------------------------------------------------------------------------


def _chunk(**overrides):
    options = {
        "modes": (0,),
        "sample_start": 4,
        "sample_stop": 7,
        "t0": 0.4,
        "dt": 0.1,
        "end": TimeChunkEnd(final=False),
    }
    options.update(overrides)
    count = int(options["sample_stop"]) - int(options["sample_start"])
    options.setdefault("valid_length", count)
    count = int(options["sample_stop"]) - int(options["sample_start"])
    options.setdefault("samples", np.full((2, count, len(options["modes"])), 1.0 + 0j))
    return TimeChunk(**options)


def test_chunk_is_a_borrowed_view_and_owned_copy_detaches_it():
    data = np.ones((2, 3, 1), dtype=complex)
    chunk = _chunk(samples=data)
    assert chunk.n_new == 3
    assert chunk.samples is data
    assert np.shares_memory(chunk.samples, data)
    kept = owned_copy(chunk.samples, None)
    data[:] = 5.0
    # The borrowed view sees the reuse of the integrator buffer; the copy does not.
    np.testing.assert_array_equal(chunk.samples, 5.0)
    np.testing.assert_array_equal(kept, 1.0)
    assert not np.shares_memory(kept, data)


def test_chunk_rejects_contradictory_geometry():
    with pytest.raises(ValueError, match="range"):
        _chunk(sample_start=4, sample_stop=7, samples=np.zeros((2, 2, 1), complex))
    with pytest.raises(ValueError, match="modes"):
        _chunk(modes=(0, 1), samples=np.zeros((2, 3, 1), complex))
    with pytest.raises(ValueError, match="valid_length"):
        _chunk(valid_length=4)
    with pytest.raises(ValueError, match="view"):
        _chunk(samples=np.zeros((2, 3), dtype=complex), valid_length=3)


def test_half_open_ranges_are_passed_through_unchanged():
    consumer = _Consumer()
    analyser = _Analyser(declaration=_declaration(), consumer=consumer)
    support = time_consumer_support(analyser, label="moments")
    assert support is not None
    schema = TimeConsumerSchema(
        label="moments",
        modes=(0,),
        dtype="complex128",
        n_traj=2,
        dt=0.1,
        t0=0.0,
        planned_samples=9,
        point_index=0,
    )
    state = support.consumer.prepare(schema, None, None)
    for start, stop in ((0, 3), (3, 5), (5, 9)):
        support.consumer.consume(
            _chunk(sample_start=start, sample_stop=stop), state, None
        )
    # Every sample is delivered exactly once; no history is repeated.
    assert support.consumer.consumed == [(0, 3), (3, 5), (5, 9)]
    assert sum(stop - start for start, stop in support.consumer.consumed) == 9


def test_observer_declarations_default_to_unbounded():
    class _PlainObserver:
        pass

    class _Declared:
        def streaming_declaration(self):
            return ObserverStreamingDeclaration(bounded_state=True)

    declarations = dict(
        observer_streaming_declarations(
            {"plain": _PlainObserver(), "declared": _Declared()}
        )
    )
    assert declarations["plain"].streaming_capable is False
    assert declarations["declared"].streaming_capable is True
    assert declarations["declared"].can_end_batch_early is False


def test_context_forwards_cancellation_and_progress():
    calls: list[tuple] = []

    class _Cancellation:
        def __init__(self):
            self.cancelled = False

        def raise_if_cancelled(self):
            if self.cancelled:
                raise RuntimeError("cancelled")

    class _Reporter:
        def update(self, **kwargs):
            calls.append(tuple(sorted(kwargs.items())))

    cancellation = _Cancellation()
    context = TimeConsumerContext(
        backend=None,
        label="moments",
        reporter=_Reporter(),
        cancellation=cancellation,
    )
    context.raise_if_cancelled()
    context.report(completed=3.0, unit="sample")
    assert calls and calls[0][0] == ("completed", 3.0)
    cancellation.cancelled = True
    with pytest.raises(RuntimeError, match="cancelled"):
        context.raise_if_cancelled()


def test_a_schema_resolved_declaration_is_checked_again_on_the_final_layer():
    """B5: the hook resolves the declaration and the final layer is verified."""
    from dataclasses import replace

    schema = TimeStreamingInputSchema(
        label="moments",
        modes=(0, 1, 2),
        channels=3,
        dtype="complex128",
        planned_samples=41,
    )

    class _ResolvingAnalyser(_Analyser):
        def resolve_time_streaming(self, resolved_schema):
            return replace(
                self.declaration,
                real_channels=len(resolved_schema.modes),
                state_bytes_per_trajectory=64 * len(resolved_schema.modes),
            )

        def time_consumer(self):
            analyser = self

            class _ResolvingConsumer(_Consumer):
                def capabilities(self):
                    # The configuration layer cannot state the channel count.
                    return TimeConsumerCapabilities(
                        kind="time_reduction",
                        bounded_state=True,
                        channels_resolved_at_runtime=True,
                    )

                def resolve_capabilities(self, resolved_schema):
                    return TimeConsumerCapabilities(
                        kind="time_reduction",
                        bounded_state=True,
                        state_bytes_per_trajectory=64 * len(resolved_schema.modes),
                        real_channels=len(resolved_schema.modes),
                    )

            return _ResolvingConsumer()

    analyser = _ResolvingAnalyser(declaration=_declaration(real_channels=0))
    support = time_consumer_support(analyser, label="moments", schema=schema)
    assert support is not None
    assert support.declaration.real_channels == 3
    assert support.declaration.state_bytes_per_trajectory == 192
    assert support.capabilities.real_channels == 3

    class _DisagreeingAnalyser(_ResolvingAnalyser):
        def time_consumer(self):
            class _DisagreeingConsumer(_Consumer):
                def capabilities(self):
                    return TimeConsumerCapabilities(
                        kind="time_reduction",
                        bounded_state=True,
                        channels_resolved_at_runtime=True,
                    )

                def resolve_capabilities(self, resolved_schema):
                    del resolved_schema
                    return TimeConsumerCapabilities(
                        kind="time_reduction",
                        bounded_state=True,
                        state_bytes_per_trajectory=64 * 3,
                        real_channels=2,
                    )

            return _DisagreeingConsumer()

    with pytest.raises(TimeConsumerContractError, match="real_channels"):
        time_consumer_support(
            _DisagreeingAnalyser(declaration=_declaration(real_channels=0)),
            label="moments",
            schema=schema,
        )
