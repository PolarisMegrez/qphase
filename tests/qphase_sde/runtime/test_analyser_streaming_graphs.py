"""T06: the M4b analysers in real streamed graphs.

Every case here runs the engine end to end with ``time_streaming: required``
(unless the case is about the fallback matrix) and states the strategy it
expects, so a silent fallback fails instead of passing quietly. The record is a
complex rotating field with noise, so every analyser sees a non-zero imaginary
part and a real transient.

Covered: single point single batch, parallel branches of one plugin under
different labels, parallel branches of all seven time-streaming analysers in one
graph, a transform feeding a reduction, a published transform output (``auto``
fallback and ``required`` refusal), and a full-record PSD beside streamed
analysers (``required`` blocked, ``auto`` falls back for the whole graph).
"""

from __future__ import annotations

import numpy as np
import pytest
from qphase.core.registry import discovery, registry
from qphase_sde.graph import compile_product_graph
from qphase_sde.planning import SDEMemoryPlanningError

from .test_time_streaming import _CountingEuler, _run

DT = 0.01
STEPS = 40

MOMENT = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}
COHERENCE = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}
QUADRATIC = {
    "modes": [0, 1],
    "time_blocks": 2,
    "min_block_samples": 2,
    "max_order": 3,
    "observables": {
        "energy": {"matrix": [[1.0, 0.0], [0.0, 1.0]]},
        "phase_pair": {"matrix": [[0.0, 0.5j], [-0.5j, 0.0]], "center": 0.25},
    },
}
CARRIER = {
    "modes": [0, 1],
    "include_trace": True,
    "polynomial_order": 1,
    "minimum_lag_points": 2,
    "maximum_lag_points": 4,
}
OBSERVABLES = {
    "left": [
        {
            "factors": [{"mode": 0, "conjugate": True}, {"mode": 1, "lag": 0}],
            "part": "real",
        }
    ],
    "delta": [
        {
            "factors": [{"mode": 0, "conjugate": True}, {"mode": 1, "lag": 1}],
            "part": "real",
        },
        {
            "factors": [{"mode": 0, "conjugate": True}, {"mode": 1, "lag": 0}],
            "part": "real",
            "scale": -1.0,
        },
    ],
}
QUADRATIC_OBSERVABLES = {
    "energy": {"matrix": [[1.0, 0.0], [0.0, 1.0]]},
    "cross": {"matrix": [[0.0, 0.5j], [-0.5j, 0.0]], "center": 0.1},
}


def _instantiate(name, config):
    discovery.discover_plugins()
    return registry.create_plugin_instance("analyser", {"name": name, **config})


def _graph(section, bindings=None):
    discovery.discover_plugins()
    return compile_product_graph(
        plugin_config={"analyser": section},
        registry=registry,
        input_bindings=bindings,
    )


def _single_graph(label, plugin, config, *, publish=False):
    section = {label: {"plugin": plugin, "config": config}}
    discovery.discover_plugins()
    return compile_product_graph(
        plugin_config={"analyser": section},
        registry=registry,
        publish_outputs={label: [label]} if publish else None,
    )


def _assert_streamed(bundle, analysers_count=None):
    plan = bundle.metadata["execution_plan"]
    assert plan["time_streaming_requested"] in {"required", "auto"}
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["time_plan"]["strategy"] == "time_streamed"
    if analysers_count is not None:
        assert plan["time_plan"]["time_chunk_steps"] == analysers_count
    return plan


# ---------------------------------------------------------------------------
# single point, single batch, one analyser per job
# ---------------------------------------------------------------------------

_SINGLE = {
    "moment_statistics": MOMENT,
    "coherence_matrix": COHERENCE,
    "quadratic_moments": QUADRATIC,
    "coherence_carrier": CARRIER,
}


@pytest.mark.parametrize("plugin", sorted(_SINGLE))
def test_a_single_point_single_batch_streams_and_matches_the_reference(plugin):
    config = _SINGLE[plugin]
    graph = _graph({"analysis": {"plugin": plugin, "config": config}})
    integrator = _CountingEuler(chunk_steps=8)
    streamed = _run(
        streaming="required",
        analysers={"analysis": _instantiate(plugin, config)},
        graph=graph,
        integrator=integrator,
        n_traj=4,
    )
    _assert_streamed(streamed)
    # One integration pass: 40 steps in chunks of 8, and no record product.
    assert integrator.steps == STEPS
    assert "trajectories" not in streamed.products
    assert set(streamed.products) == {"analysis"}

    materialized = _run(
        streaming="off",
        analysers={"analysis": _instantiate(plugin, config)},
        graph=graph,
        n_traj=4,
    )
    assert (
        materialized.metadata["execution_plan"]["time_streaming_resolved"]
        == "materialized"
    )

    def value(bundle, name):
        return np.asarray(bundle.products["analysis"].handle(name).materialize())

    for name in _COMPARED[plugin]:
        np.testing.assert_allclose(
            value(streamed, name),
            value(materialized, name),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"{plugin}:{name}",
        )


_COMPARED = {
    "moment_statistics": (
        "occupation",
        "occupation_product",
        "g2",
        "g2_sem",
        "per_trajectory_occupation",
    ),
    "coherence_matrix": (
        "matrix",
        "matrix_sem",
        "mean_amplitude",
        "connected_matrix",
        "first_order_coherence",
        "purity",
        "purity_sem",
        "per_trajectory_matrix",
    ),
    "quadratic_moments": (
        "raw_moments",
        "raw_moment_sem",
        "central_moments",
        "cumulants",
        "cumulant_sem",
        "per_trajectory_raw_moments",
        "centers",
    ),
    "coherence_carrier": (
        "per_trajectory_correlation",
        "correlation",
        "correlation_sem_real",
        "frequency",
        "frequency_sem",
        "first_lag_phase",
        "selected_lag_points",
    ),
}


# ---------------------------------------------------------------------------
# parallel branches, instance isolation, the seven analysers in one graph
# ---------------------------------------------------------------------------


def test_parallel_branches_of_one_plugin_keep_their_own_state():
    """Two ``coherence_matrix`` labels with different blocks, one record."""
    section = {
        "coarse": {
            "plugin": "coherence_matrix",
            "config": {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2},
        },
        "mode_one": {
            "plugin": "coherence_matrix",
            "config": {"modes": [1], "time_blocks": 4, "min_block_samples": 2},
        },
    }
    graph = _graph(section)
    analysers = {
        "coarse": _instantiate("coherence_matrix", section["coarse"]["config"]),
        "mode_one": _instantiate("coherence_matrix", section["mode_one"]["config"]),
    }
    integrator = _CountingEuler(chunk_steps=8)
    streamed = _run(
        streaming="required", analysers=analysers, graph=graph, integrator=integrator
    )
    _assert_streamed(streamed)
    assert integrator.steps == STEPS
    assert set(streamed.products) == {"coarse", "mode_one"}
    coarse = streamed.products["coarse"]
    single = streamed.products["mode_one"]
    # The two labels reduced different mode selections with different segments.
    assert np.asarray(coarse.handle("matrix").materialize()).shape == (2, 2)
    assert np.asarray(single.handle("matrix").materialize()).shape == (1, 1)
    assert int(coarse.handle("time_blocks.count").materialize()) == 2
    assert int(single.handle("time_blocks.count").materialize()) == 4

    # Each branch agrees with running the very same instance alone.
    for label, config, names in (
        (
            "coarse",
            section["coarse"]["config"],
            ("matrix", "mean_amplitude", "purity", "purity_sem"),
        ),
        (
            "mode_one",
            section["mode_one"]["config"],
            ("matrix", "mean_amplitude", "purity", "purity_sem"),
        ),
    ):
        alone = _run(
            streaming="required",
            analysers={"analysis": _instantiate("coherence_matrix", config)},
            graph=_graph(
                {"analysis": {"plugin": "coherence_matrix", "config": config}}
            ),
        )
        for name in names:
            np.testing.assert_allclose(
                np.asarray(streamed.products[label].handle(name).materialize()),
                np.asarray(alone.products["analysis"].handle(name).materialize()),
                rtol=1e-12,
                atol=1e-14,
                equal_nan=True,
            )


def _seven_analyser_section():
    return {
        "moments": {"plugin": "moment_statistics", "config": MOMENT},
        "coherence": {"plugin": "coherence_matrix", "config": COHERENCE},
        "quadratic": {"plugin": "quadratic_moments", "config": QUADRATIC},
        "carrier": {"plugin": "coherence_carrier", "config": CARRIER},
        "lagged": {
            "plugin": "multitime_observable",
            "config": {"units": "1", "observables": OBSERVABLES},
        },
        "stats_channels": {
            "plugin": "trajectory_statistics",
            "config": {"channels": list(OBSERVABLES), "units": "1", "time_blocks": 2},
        },
        "stats_observables": {
            "plugin": "trajectory_statistics",
            "config": {"observables": OBSERVABLES, "units": "1", "time_blocks": 2},
        },
        "transform": {
            "plugin": "observable_transform",
            "config": {
                "units": "1",
                "modes": [0, 1],
                "observables": QUADRATIC_OBSERVABLES,
            },
        },
        "stats_from_transform": {
            "plugin": "trajectory_statistics",
            "config": {
                "channels": list(QUADRATIC_OBSERVABLES),
                "units": "1",
                "time_blocks": 2,
            },
        },
    }


_SEVEN_BINDINGS = {
    "transform": {"signal": "input.trajectories"},
    "stats_channels": {"signal": "lagged.lagged"},
    "stats_from_transform": {"signal": "transform.transform"},
}


def test_all_seven_time_streaming_analysers_reduce_one_record_in_parallel():
    section = _seven_analyser_section()
    graph = _graph(section, bindings=_SEVEN_BINDINGS)
    analysers = {
        label: _instantiate(spec["plugin"], spec["config"])
        for label, spec in section.items()
    }
    integrator = _CountingEuler(chunk_steps=8)
    bundle = _run(
        streaming="required",
        analysers=analysers,
        graph=graph,
        integrator=integrator,
        n_traj=4,
    )
    plan = _assert_streamed(bundle)
    # One integration pass served nine nodes (two transforms, seven reductions).
    assert integrator.steps == STEPS
    time_plan = plan["time_plan"]
    assert time_plan["chunk_nodes"] == ["analyser.lagged", "analyser.transform"]
    assert time_plan["time_reduction_nodes"] == [
        "analyser.carrier",
        "analyser.coherence",
        "analyser.moments",
        "analyser.quadratic",
        "analyser.stats_channels",
        "analyser.stats_from_transform",
        "analyser.stats_observables",
    ]
    assert time_plan["scan_finalize_nodes"] == []
    assert time_plan["blockers"] == []
    # Only the intermediate transforms are ephemeral: every reduction publishes.
    assert set(bundle.products) == {
        "moments",
        "coherence",
        "quadratic",
        "carrier",
        "stats_channels",
        "stats_observables",
        "stats_from_transform",
    }
    assert "trajectories" not in bundle.products
    for label in ("moments", "coherence", "quadratic", "carrier"):
        assert (
            int(bundle.products[label].handle("n_samples").materialize())
            == STEPS + 1
        )
    assert int(
        bundle.products["stats_channels"].handle("n_samples").materialize()
    ) == STEPS
    assert int(
        bundle.products["stats_observables"].handle("n_samples").materialize()
    ) == STEPS
    assert int(
        bundle.products["stats_from_transform"].handle("n_samples").materialize()
    ) == STEPS + 1


class _ThreeModeOscillator:
    """Three complex modes, so a readout matrix can span the recorded subspace."""

    name = "stream_osc_three"
    n_modes = 3
    noise_dim = 6
    noise_basis = "real"
    params: dict[str, object] = {"omega": [1.0, -0.4, 0.7]}

    def drift(self, y, t, params):
        del t
        omega = np.asarray(params["omega"], dtype=float).reshape(1, -1)
        return 1j * omega * y

    def diffusion(self, y, t, params):
        del t, params
        noise = np.zeros(y.shape[:-1] + (self.n_modes, self.noise_dim), dtype=y.dtype)
        for index in range(self.n_modes):
            noise[..., index, index] = 0.3
        return noise


def test_a_carrier_reads_every_recorded_channel_whatever_readouts_it_measures():
    """``modes`` names the bare-mode readouts, not a column selection.

    The readout matrices contract the recorded mode vector, so a carrier that
    measures only ``mode_1`` still needs all three recorded channels. The
    planner asks the analyser for its stream selection
    (``time_streaming_modes()``), which is the whole incoming channel set.
    """
    config = {
        "modes": [1],
        "channels": {"bright": [0.0, 0.7071067811865476, 0.7071067811865476]},
        "include_trace": True,
        "polynomial_order": 1,
        "minimum_lag_points": 2,
        "maximum_lag_points": 4,
    }
    graph = _graph({"carrier": {"plugin": "coherence_carrier", "config": config}})
    discovery.discover_plugins()
    analyser = registry.create_plugin_instance(
        "analyser", {"name": "coherence_carrier", **config}
    )
    bundle = _run(
        streaming="required",
        analysers={"carrier": analyser},
        graph=graph,
        model=_ThreeModeOscillator(),
        n_traj=4,
        record_modes=[0, 1, 2],
        ic=[
            [0.8 + 0.0j, 0.5 + 0.0j, 0.3 + 0.0j],
            [0.7 + 0.1j, 0.4 - 0.2j, 0.2 + 0.3j],
            [0.6 - 0.1j, 0.55 + 0.05j, 0.25 - 0.1j],
            [0.9 + 0.2j, 0.35 + 0.15j, 0.31 + 0.02j],
        ],
    )
    plan = _assert_streamed(bundle)
    node = next(
        entry for entry in plan["node_plans"] if entry["analyser"] == "carrier"
    )
    # Three recorded channels are read even though one bare mode is measured.
    assert node["input_channels"] == 3
    assert node["real_channels"] == 3
    assert plan["time_plan"]["max_lag_samples"] >= 4
    product = bundle.products["carrier"]
    names = product.attributes["payload_meta"]["measurement_names"]
    assert list(names) == ["mode_1", "trace", "bright"]
    matrices = product.handle("measurement_matrices").materialize()
    assert matrices.shape == (3, 3, 3)
    frequency = product.handle("frequency").materialize()
    assert frequency.shape == (3,)


def test_a_transform_feeds_a_reduction_with_the_same_numbers_as_the_reference():
    section = {
        "transform": {
            "plugin": "observable_transform",
            "config": {
                "units": "1",
                "modes": [0, 1],
                "observables": QUADRATIC_OBSERVABLES,
            },
        },
        "stats": {
            "plugin": "trajectory_statistics",
            "config": {
                "channels": list(QUADRATIC_OBSERVABLES),
                "units": "1",
                "time_blocks": 2,
            },
        },
    }
    bindings = {
        "transform": {"signal": "input.trajectories"},
        "stats": {"signal": "transform.transform"},
    }
    graph = _graph(section, bindings=bindings)
    analysers = {
        label: _instantiate(spec["plugin"], spec["config"])
        for label, spec in section.items()
    }
    streamed = _run(streaming="required", analysers=analysers, graph=graph)
    plan = _assert_streamed(streamed)
    assert plan["time_plan"]["chunk_nodes"] == ["analyser.transform"]
    assert plan["time_plan"]["time_reduction_nodes"] == ["analyser.stats"]
    assert set(streamed.products) == {"stats"}

    materialized = _run(
        streaming="off",
        analysers={
            label: _instantiate(spec["plugin"], spec["config"])
            for label, spec in section.items()
        },
        graph=graph,
    )
    for name in (
        "per_trajectory_sum",
        "per_trajectory_mean",
        "per_trajectory_integral",
        "block_mean",
        "block_count",
        "ensemble_mean",
        "ensemble_sem",
    ):
        np.testing.assert_allclose(
            np.asarray(streamed.products["stats"].handle(name).materialize()),
            np.asarray(materialized.products["stats"].handle(name).materialize()),
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
            err_msg=name,
        )


# ---------------------------------------------------------------------------
# publication and the fallback matrix
# ---------------------------------------------------------------------------


def test_publishing_the_transform_output_is_refused_by_required_and_falls_back():
    """No incremental writer exists, so a published chunk product cannot stream."""
    section = {
        "transform": {
            "plugin": "observable_transform",
            "config": {
                "units": "1",
                "modes": [0, 1],
                "observables": QUADRATIC_OBSERVABLES,
            },
        },
        "moments": {"plugin": "moment_statistics", "config": MOMENT},
    }
    bindings = {"transform": {"signal": "input.trajectories"}}
    discovery.discover_plugins()
    graph = compile_product_graph(
        plugin_config={"analyser": section},
        registry=registry,
        input_bindings=bindings,
        publish_outputs={"transform": ["transform"]},
    )

    def analysers():
        return {
            label: _instantiate(spec["plugin"], spec["config"])
            for label, spec in section.items()
        }

    with pytest.raises(SDEMemoryPlanningError, match="incremental writer"):
        _run(streaming="required", analysers=analysers(), graph=graph)

    fallback = _run(streaming="auto", analysers=analysers(), graph=graph)
    plan = fallback.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "materialized"
    blockers = plan["streaming_blockers"]
    assert any("incremental writer" in text for text in blockers)
    # The fallback keeps both products: the published series and the moments.
    assert set(fallback.products) == {"transform", "moments"}
    assert fallback.products["transform"].handle("value").materialize().shape[-1] == 2
    assert (
        int(fallback.products["moments"].handle("n_samples").materialize())
        == STEPS + 1
    )


def test_a_full_record_psd_blocks_required_and_auto_falls_back_for_the_whole_graph():
    """A non-streaming analyser in the graph blocks ``required``; ``auto`` runs all."""
    section = {
        "coherence": {"plugin": "coherence_matrix", "config": COHERENCE},
        "spectrum": {
            "plugin": "psd",
            "config": {
                "measurement": {
                    "complex_field": {"channels": [0], "representation": "complex"}
                },
                "convention": "symmetric",
            },
        },
    }
    graph = _graph(section, bindings={"spectrum": {"signal": "input.trajectories"}})

    def analysers():
        return {
            label: _instantiate(spec["plugin"], spec["config"])
            for label, spec in section.items()
        }

    with pytest.raises(SDEMemoryPlanningError, match="time-chunk"):
        _run(streaming="required", analysers=analysers(), graph=graph)

    fallback = _run(streaming="auto", analysers=analysers(), graph=graph)
    plan = fallback.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "materialized"
    blockers = plan["streaming_blockers"]
    assert any("spectrum" in text or "psd" in text.lower() for text in blockers)
    # The whole graph falls back together: no partial streaming, no lost output.
    assert set(fallback.products) == {"coherence", "spectrum"}
    assert int(fallback.products["coherence"].handle("n_samples").materialize()) == (
        STEPS + 1
    )


def test_a_terminal_transform_output_counts_as_published_and_is_refused():
    """A chunk-local output nothing reads is a published product without writer."""
    section = {
        "transform": {
            "plugin": "observable_transform",
            "config": {
                "units": "1",
                "modes": [0, 1],
                "observables": QUADRATIC_OBSERVABLES,
            },
        },
        "moments": {"plugin": "moment_statistics", "config": MOMENT},
    }
    graph = _graph(section, bindings={"transform": {"signal": "input.trajectories"}})
    analysers = {
        label: _instantiate(spec["plugin"], spec["config"])
        for label, spec in section.items()
    }
    with pytest.raises(SDEMemoryPlanningError, match="incremental writer"):
        _run(streaming="required", analysers=analysers, graph=graph)
