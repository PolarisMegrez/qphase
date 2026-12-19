"""M9: the optional reduction description of a time reduction (§4.1).

These cases are planning-only: they never allocate a trajectory array, draw a
random number or compile a kernel. They check the *description* — which
implementation the structure selects, why a fallback applies, which channels
are grouped, which state layout and protocol version are declared — and that
the planner resolves exactly that from declarations and the resolved input
schema alone.
"""

from __future__ import annotations

import json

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
from qphase_sde.analyser.moment_statistics import (
    MomentStatisticsAnalyser,
    MomentStatisticsConfig,
)
from qphase_sde.analyser.trajectory_statistics import (
    StatisticsConfig,
    TrajectoryStatisticsAnalyser,
)
from qphase_sde.contracts.analyser import (
    AnalyserExecutionCapabilities,
    AnalyserWorkspaceEstimate,
    TimeStreamingDeclaration,
)
from qphase_sde.contracts.reduction import (
    GENERIC_IMPLEMENTATION,
    REDUCTION_SPEC_SCHEMA,
    ReductionSpec,
    reduction_support,
)
from qphase_sde.contracts.streaming import TimeConsumerSchema, TimeStreamingInputSchema
from qphase_sde.numerics.reduction_cuda import (
    FUSED_IMPLEMENTATION,
    MOMENT_MODE_LIMIT,
    PROTOCOL_VERSION,
    TEMPLATE_VERSION,
    reduction_kernel_cache_info,
    reduction_launch_counts,
)
from qphase_sde.planning.streaming import typed_time_scope

from ..conftest import StubTimeConsumer


def _moment(modes=None, **kwargs):
    config = MomentStatisticsConfig(modes=modes, **kwargs)
    return MomentStatisticsAnalyser(config)


def _channels(j: int, n_modes: int = 3, parts=("real", "imag"), lag: int = 1):
    """Build a readout shaped like a paper one but written here, not imported."""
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


def _statistics(**kwargs):
    return TrajectoryStatisticsAnalyser(StatisticsConfig(**kwargs))


def _plan_schema(modes=(0, 1, 2), dtype="complex128", samples=257, channels=()):
    return TimeStreamingInputSchema(
        label="node",
        modes=tuple(modes),
        channels=len(modes),
        dtype=dtype,
        n_traj=8,
        dt=0.001,
        planned_samples=samples,
        channel_names=tuple(channels),
    )


def _consumer_schema(modes=(0, 1, 2), dtype="complex128", samples=257, names=()):
    return TimeConsumerSchema(
        label="node",
        modes=tuple(modes),
        dtype=dtype,
        n_traj=8,
        dt=0.001,
        t0=0.0,
        planned_samples=samples,
        statistical_blocks=4,
        channel_names=tuple(names),
    )


# ---------------------------------------------------------------------------
# the description of both production plugins
# ---------------------------------------------------------------------------


def test_moment_description_of_a_production_configuration():
    analyser = _moment([0, 1, 2], time_blocks=4, time_chunk_samples=8192)
    spec = analyser.reduction_spec(_plan_schema(samples=8193))
    assert isinstance(spec, ReductionSpec)
    assert spec.schema == REDUCTION_SPEC_SCHEMA
    assert spec.fused
    assert spec.execution.implementation == FUSED_IMPLEMENTATION
    assert spec.execution.fallback_reason == ""
    assert spec.execution.template_version == TEMPLATE_VERSION
    assert spec.execution.protocol_version == PROTOCOL_VERSION
    # the resolved node input, not a nominal config value
    assert spec.input.source == "trajectories"
    assert spec.input.modes == (0, 1, 2)
    assert spec.input.columns == (0, 1, 2)
    assert spec.input.dtype == "complex128"
    assert spec.input.valid_length == 8193
    assert spec.input.sample_dt == pytest.approx(0.001)
    assert spec.input.channel_names == ("0", "1", "2")
    # occupation moments, symmetric pairs, float64 compensated accumulation
    assert spec.observable.kind == "occupation"
    assert spec.observable.occupation is True
    assert spec.observable.symmetric_pairs is True
    assert spec.observable.channels == 3
    assert spec.accumulation.correlation_pairs is True
    assert spec.accumulation.segments == 4
    assert spec.accumulation.accumulation_dtype == "float64"
    assert spec.accumulation.compensation == "neumaier"
    assert spec.accumulation.companion_terms is True
    assert spec.accumulation.needs_covariance is False
    # the same anchor rule, segment rule and state layout the consumer owns
    assert spec.scope.anchor_rule == "identity"
    assert spec.scope.anchor_lag == 0
    assert spec.scope.segments == 4
    assert "block_products" in spec.execution.state_layout
    assert "counts" in spec.execution.state_layout
    assert spec.execution.channel_groups == ((0, 1, 2),)
    assert spec.execution.workspace_bytes == 0
    assert spec.facts["template"] == "moment"
    # the description is JSON-serializable plan metadata (the compiled
    # expression is never part of it)
    payload = json.dumps(spec.to_dict(), sort_keys=True)
    assert "compiled" not in payload


def test_moment_description_resolves_modes_none_and_subsets():
    everything = _moment(None).reduction_spec(_plan_schema(modes=(0, 1, 2, 3)))
    assert everything.input.modes == (0, 1, 2, 3)
    assert everything.observable.channels == 4
    subset = _moment([3]).reduction_spec(_plan_schema(modes=(0, 1, 2, 3)))
    assert subset.input.modes == (3,)
    assert subset.input.columns == (3,)
    assert subset.observable.channels == 1
    assert subset.fused
    # a configured mode the stream does not carry is a declared fallback
    missing = _moment([0, 7]).reduction_spec(_plan_schema(modes=(0, 1, 2)))
    assert missing.execution.implementation == GENERIC_IMPLEMENTATION
    assert "configured_modes_not_in_input" in missing.execution.fallback_reason
    assert missing.observable.channels == 1


def test_moment_description_falls_back_above_the_register_budget():
    modes = list(range(MOMENT_MODE_LIMIT + 1))
    spec = _moment(modes).reduction_spec(_plan_schema(modes=tuple(modes)))
    assert spec.execution.implementation == GENERIC_IMPLEMENTATION
    assert "mode_count_above_register_budget" in spec.execution.fallback_reason
    assert spec.execution.code_key == ()
    assert spec.execution.workspace_bytes > 0
    at_limit = _moment(list(range(MOMENT_MODE_LIMIT))).reduction_spec(
        _plan_schema(modes=tuple(range(MOMENT_MODE_LIMIT)))
    )
    assert at_limit.fused


def test_moment_description_falls_back_for_a_float32_record():
    spec = _moment([0, 1, 2]).reduction_spec(_plan_schema(dtype="complex64"))
    assert spec.execution.implementation == GENERIC_IMPLEMENTATION
    assert spec.execution.fallback_reason == "sample_dtype_not_complex128:complex64"


def test_trajectory_description_of_the_paper_readout():
    observables = _channels(2, 3)
    analyser = _statistics(
        observables=observables, time_blocks=4, time_chunk_samples=4096
    )
    spec = analyser.reduction_spec(_plan_schema(samples=8193))
    assert spec.fused
    assert spec.execution.implementation == FUSED_IMPLEMENTATION
    assert spec.input.source == "trajectories"
    assert spec.input.channel_names == tuple(observables)
    assert spec.input.lookahead_samples == 1
    assert spec.observable.kind == "delayed_products"
    assert spec.observable.channels == 12
    assert spec.observable.max_lag == 1
    assert spec.observable.parts == ("imag", "real")
    # every distinct ordered factor sequence, once
    assert len(spec.observable.product_factors) == 6
    # the anchor grid, the trailing sample and the trailing segment
    assert spec.scope.anchor_rule == "sample_minus_lag"
    assert spec.scope.anchor_lag == 1
    assert spec.scope.trailing_samples == 1
    assert spec.accumulation.needs_covariance is False
    assert spec.accumulation.covariance_merge == "none"
    assert spec.execution.channel_groups == (tuple(range(12)),)
    assert spec.execution.workspace_bytes == 0


def test_trajectory_description_groups_channels_by_the_register_budget():
    observables = _channels(0, 12)  # 48 channels over twelve modes
    analyser = _statistics(observables=observables, time_blocks=1)
    spec = analyser.reduction_spec(
        _plan_schema(modes=tuple(range(12)), samples=65)
    )
    assert spec.fused
    groups = spec.execution.channel_groups
    assert groups == (tuple(range(16)), tuple(range(16, 32)), tuple(range(32, 48)))
    assert spec.execution.channel_group_limit == 16
    # the code key covers the grouping, so a regrouped set is a new kernel
    assert len(spec.execution.code_key) == 2
    assert len(spec.execution.code_key[1]) == 3


@pytest.mark.parametrize("part", ("abs", "angle"))
def test_trajectory_description_declares_the_unsupported_projection(part):
    analyser = _statistics(observables=_channels(2, 2, parts=(part,)), time_blocks=1)
    spec = analyser.reduction_spec(_plan_schema(samples=65))
    assert spec.execution.implementation == GENERIC_IMPLEMENTATION
    assert spec.execution.fallback_reason == f"projection_not_generated:{part}"
    assert spec.execution.code_key == ()
    assert spec.observable.parts == (part,)


def test_trajectory_description_declares_the_covariance_fallback():
    analyser = _statistics(
        observables=_channels(2, 3), time_blocks=2, covariance=True
    )
    spec = analyser.reduction_spec(_plan_schema(samples=65))
    assert spec.execution.implementation == GENERIC_IMPLEMENTATION
    assert spec.execution.fallback_reason == "covariance_pairwise_merge_not_generated"
    assert spec.accumulation.needs_covariance is True
    assert spec.accumulation.covariance_merge == "pairwise_mean_scatter"
    assert "cov_scatter" in spec.execution.state_layout
    assert spec.execution.channel_groups == (tuple(range(12)),)


def test_trajectory_channels_path_description():
    analyser = _statistics(channels=["a", "c"], time_blocks=2)
    schema = _plan_schema(
        modes=(4, 5, 6), dtype="float64", samples=65, channels=("a", "b", "c")
    )
    spec = analyser.reduction_spec(schema)
    assert spec.fused
    assert spec.observable.kind == "none"
    assert spec.input.source == "signal"
    assert spec.input.columns == (0, 2)
    assert spec.observable.channels == 2
    assert spec.scope.anchor_lag == 0
    # a channel the incoming stream does not carry cannot be reduced at all
    missing = _statistics(channels=["a", "zz"], time_blocks=1).reduction_spec(schema)
    assert missing.execution.implementation == GENERIC_IMPLEMENTATION
    assert "channel_names_not_in_input" in missing.execution.fallback_reason


def test_trajectory_channels_description_falls_back_for_an_unresolvable_selection():
    analyser = _statistics(channels=["x", "y"], time_blocks=1)
    spec = analyser.reduction_spec(
        _plan_schema(modes=(0, 1, 2), dtype="float64", samples=33)
    )
    assert spec.execution.implementation == GENERIC_IMPLEMENTATION
    assert spec.execution.fallback_reason.startswith("channel_names_unresolved")


# ---------------------------------------------------------------------------
# code keys: what changes the generated code and what does not
# ---------------------------------------------------------------------------


def test_code_keys_are_stable_identical_and_structure_sensitive():
    schema = _plan_schema(samples=257)
    first = _moment([0, 1, 2]).reduction_spec(schema).execution.code_key
    again = _moment([0, 1, 2]).reduction_spec(schema).execution.code_key
    assert first == again
    # a different segment count, chunk size or length changes nothing
    other = _moment([0, 1, 2], time_blocks=8, time_chunk_samples=64).reduction_spec(
        _plan_schema(samples=1024)
    )
    assert other.execution.code_key == first
    # a different mode count does
    bigger = _moment([0, 1, 2, 3]).reduction_spec(_plan_schema(modes=(0, 1, 2, 3)))
    assert bigger.execution.code_key != first
    # a different coefficient, term order, lag or projection does
    base = _statistics(observables=_channels(2, 3), time_blocks=1)
    key = base.reduction_spec(schema).execution.code_key
    scaled = dict(_channels(2, 3))
    scaled["left_0_real"] = [
        dict(
            factors=[dict(mode=2, conjugate=True), dict(mode=0)],
            scale=2.0,
            part="real",
        )
    ]
    assert (
        _statistics(observables=scaled, time_blocks=1)
        .reduction_spec(schema)
        .execution.code_key
        != key
    )
    longer = _statistics(observables=_channels(2, 3, lag=3), time_blocks=1)
    assert longer.reduction_spec(schema).execution.code_key != key
    reordered = dict(_channels(2, 3))
    reordered["delta_0_real"] = list(reversed(reordered["delta_0_real"]))
    assert (
        _statistics(observables=reordered, time_blocks=1)
        .reduction_spec(schema)
        .execution.code_key
        != key
    )


def test_resolving_descriptions_compiles_nothing_and_draws_no_random_numbers():
    before_cache = reduction_kernel_cache_info()
    before_launches = reduction_launch_counts()
    numpy_state = np.random.get_state()[1].copy()
    _moment([0, 1, 2]).reduction_spec(_plan_schema())
    _statistics(observables=_channels(2, 3), time_blocks=1).reduction_spec(
        _plan_schema()
    )
    _statistics(channels=["a"], time_blocks=1).reduction_spec(
        _plan_schema(dtype="float64", channels=("a",))
    )
    assert reduction_kernel_cache_info() == before_cache
    assert reduction_launch_counts() == before_launches
    assert np.array_equal(numpy_state, np.random.get_state()[1])


# ---------------------------------------------------------------------------
# the planner resolves the same description, and a plugin without one is fine
# ---------------------------------------------------------------------------


def _node(node_id: str, requirement: str, **kwargs) -> ProductNode:
    return ProductNode(
        node_id=f"analyser.{node_id}",
        producer="analyser:statistics",
        requirements=[ProductRequirement(name=requirement, kind=DataKind.TIME_SERIES)],
        outputs=[ProductDeclaration(name="statistics", kind=DataKind.STATISTICS)],
        **kwargs,
    )


def _binding(node_id: str) -> ExternalInputBinding:
    return ExternalInputBinding(
        consumer=f"analyser.{node_id}",
        requirement="trajectories",
        source="input",
        product="trajectories",
    )


def _scope(analysers: dict, *, record_modes=(0, 1, 2), samples=257):
    graph = ProductGraph(
        nodes=[_node(label, "trajectories") for label in analysers],
        external_inputs=[_binding(label) for label in analysers],
    )
    return typed_time_scope(
        graph,
        analysers,
        analysis_stride=1,
        sample_dt=0.001,
        record_modes=record_modes,
        record_dtype="complex128",
        n_traj=8,
        planned_samples=samples,
    )


def test_planner_records_the_description_of_every_time_node():
    analysers = {
        "moments": _moment([0, 1, 2], time_blocks=4),
        "statistics": _statistics(observables=_channels(2, 3), time_blocks=4),
    }
    scope = _scope(analysers)
    phases = {node.label: node for node in scope.phases}
    moment = phases["moments"].reduction
    statistics = phases["statistics"].reduction
    assert moment is not None and statistics is not None
    assert moment["execution"]["implementation"] == FUSED_IMPLEMENTATION
    assert moment["observable"]["channels"] == 3
    assert moment["input"]["modes"] == [0, 1, 2]
    assert moment["scope"]["segments"] == 4
    assert statistics["execution"]["implementation"] == FUSED_IMPLEMENTATION
    assert statistics["observable"]["channels"] == 12
    assert statistics["input"]["lookahead_samples"] == 1
    # the phase metadata the plan publishes carries the same block
    reported = {node["analyser"]: node for node in scope.to_dict()["nodes"]}
    assert reported["statistics"]["reduction"]["execution"]["template_version"] == (
        TEMPLATE_VERSION
    )
    assert reported["moments"]["reduction"]["execution"]["protocol_version"] == (
        PROTOCOL_VERSION
    )


def test_planner_resolves_no_kernel_and_no_random_number():
    before_cache = reduction_kernel_cache_info()
    before_launches = reduction_launch_counts()
    scope = _scope(
        {
            "moments": _moment([0, 1, 2], time_blocks=4),
            "statistics": _statistics(observables=_channels(2, 3), time_blocks=4),
        }
    )
    assert all(node.reduction is not None for node in scope.phases)
    assert reduction_kernel_cache_info() == before_cache
    assert reduction_launch_counts() == before_launches


class _PlainAnalyser:
    """A third-party analyser with the time-consumer contract only.

    It implements ``execution_capabilities`` and ``time_consumer`` and no
    ``reduction_spec`` at all: the plain consumer contract must keep working
    and the planner must keep the generic implementation for it.
    """

    name = "third_party"
    config = None

    def __init__(self) -> None:
        self.declaration = TimeStreamingDeclaration(
            max_lookahead_samples=0,
            real_channels=2,
            statistical_blocks=1,
            retains_covariance=False,
            state_bytes_per_trajectory=64,
            state_bytes_per_point=0,
            host_state_bytes_per_trajectory=8,
            host_state_bytes_per_point=8,
            sampling_stride=None,
            supports_early_termination=False,
            requires_known_length=True,
        )

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            supports_trajectory_batching=True,
            supports_scan_tiling=True,
            supports_time_streaming=True,
            time_streaming=self.declaration,
        )

    def workspace(self, request):
        del request
        return AnalyserWorkspaceEstimate()

    def time_consumer(self):
        return StubTimeConsumer(self.declaration)


def test_a_plugin_without_a_description_keeps_the_generic_path():
    analyser = _PlainAnalyser()
    assert reduction_support(analyser, _plan_schema(modes=(0, 1))) is None
    scope = _scope({"third_party": analyser}, record_modes=(0, 1))
    node = next(item for item in scope.phases if item.label == "third_party")
    assert node.reduction is not None
    # The fallback carries the same nested shape as a resolved description, so
    # a reader of ``execution.implementation`` can never read a missing field as
    # a selected fast path.
    assert node.reduction["execution"]["implementation"] == GENERIC_IMPLEMENTATION
    assert node.reduction["execution"]["fallback_reason"] == (
        "no_reduction_description"
    )
    assert node.reduction["facts"] == {}


def test_a_description_that_cannot_be_resolved_never_fails_the_plan():
    class _Broken:
        name = "broken"
        config = None

        def execution_capabilities(self):
            return _PlainAnalyser().execution_capabilities()

        def workspace(self, request):
            del request
            return AnalyserWorkspaceEstimate()

        def time_consumer(self):
            return StubTimeConsumer(_PlainAnalyser().declaration)

        def reduction_spec(self, schema):
            del schema
            raise ValueError("this plugin cannot describe its reduction")

    scope = _scope({"broken": _Broken()}, record_modes=(0, 1))
    node = next(item for item in scope.phases if item.label == "broken")
    assert node.reduction["execution"]["implementation"] == GENERIC_IMPLEMENTATION
    assert node.reduction["execution"]["fallback_reason"].startswith(
        "description_unavailable"
    )


def test_a_description_of_the_wrong_type_is_refused():
    class _Wrong:
        name = "wrong"

        def reduction_spec(self, schema):
            del schema
            return {"implementation": "cupy_fused_reduction"}

    with pytest.raises(TypeError, match="expected ReductionSpec"):
        reduction_support(_Wrong(), _plan_schema())


def test_consumer_schema_and_plan_schema_describe_the_same_node_input():
    analyser = _moment([0, 1, 2], time_blocks=4)
    planned = analyser.reduction_spec(_plan_schema(samples=8193)).to_dict()
    runtime = analyser.reduction_spec(
        _consumer_schema(samples=8193)
    ).to_dict()
    assert planned == runtime
