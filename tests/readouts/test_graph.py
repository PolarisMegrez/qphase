"""Exercise the actual QPhase batch boundary with a transient graph node."""

from types import SimpleNamespace

import numpy as np
from qphase.backend.numpy_backend import NumpyBackend
from qphase.data import ExternalInputBinding, GraphEdge, ProductGraph, ProductNode
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.integrator.euler_maruyama import EulerMaruyama

from readouts.multitime import MultitimeObservable
from readouts.statistics import TrajectoryStatistics


class Decay:
    name = "test_decay"
    n_modes = 1
    noise_basis = "real"
    noise_dim = 1
    params = {"rate": 1.0}

    def drift(self, y, t, params):
        return -params["rate"] * y

    def diffusion(self, y, t, params):
        return np.zeros(y.shape + (1,))


def test_batches_and_graph():
    transform = MultitimeObservable(
        observables={"lag": [{"factors": [{"mode": 0, "lag": 1}]}]}
    )
    stats = TrajectoryStatistics(channels=["lag"])
    plugins = {"lagged": transform, "summary": stats}
    graph = ProductGraph(
        nodes=[
            ProductNode(
                node_id=f"analyser.{label}",
                producer=f"analyser:{plugin.name}",
                requirements=plugin.input_requirements(),
                outputs=list(plugin.output_specs(label=label)),
            )
            for label, plugin in plugins.items()
        ],
        edges=[
            GraphEdge(
                producer="analyser.lagged",
                product="lagged",
                consumer="analyser.summary",
                requirement="signal",
            )
        ],
        external_inputs=[
            ExternalInputBinding(
                consumer="analyser.lagged",
                requirement="trajectories",
                source="input",
                product="trajectories",
            )
        ],
    )
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=0.2,
            dt=0.01,
            n_traj=8,
            trajectory_batching="required",
            trajectory_batch_size=4,
            rng_group_size=4,
            seed=17,
            ic=[["1.0+0.0j"]],
            trajectory_output=None,
        ),
        plugins={
            "backend": NumpyBackend(),
            "integrator": EulerMaruyama(),
            "model": Decay(),
            "analyser": plugins,
        },
        product_graph=graph,
    )
    result = engine.run(
        context=SimpleNamespace(
            parameter_grid=None,
            product_graph=graph,
            progress=None,
            cancellation=None,
            metadata={},
        )
    )
    assert set(result.products) == {"summary"}
    means = result.products["summary"].handle("per_trajectory_mean").materialize()
    assert means.shape == (8, 1)
    np.testing.assert_allclose(means, (0.99 ** np.arange(1, 21)).mean())
