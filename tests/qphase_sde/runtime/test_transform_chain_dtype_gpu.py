"""M10b B1: a transform chain is admitted, and only the record reader is gated.

The M10a run gate compared the integrator's state dtype with **every** prepared
fused reduction. A successor never reads that state: ``multitime_observable``
consumes the complex record and publishes real channels, and the
``trajectory_statistics(channels)`` node downstream consumes ``float64``, which
is the declared contract of that chain. The gate refused the legal plan before
the first sample, and no per-analyzer case noticed because the complex root and
the real channel kernel had only ever been exercised separately.

These cases run the real engine on a CUDA device through the whole chain:

* the chain is admitted, the generated real-channel kernel really executes on
  the ``float64`` array the transform produced, and the streamed product agrees
  with the NumPy reference of the same graph;
* a mixed graph (``moment_statistics`` root on the fast path beside the same
  chain) publishes both products, the batched root entry still carries the
  moment node, and each branch agrees with running it alone;
* the root gate itself is unchanged: a real initial condition is still refused
  before the first sample, with the fast-path root named.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qphase.backend.cupy_backend import CuPyBackend
from qphase.core.registry import discovery, registry
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama, CayleyMaruyamaConfig
from qphase_sde.numerics.reduction_cuda import ChannelReduction
from qphase_sde.runtime.streaming import (
    batched_dispatch_counts,
    reset_batched_dispatch_counts,
)

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

_OBSERVABLES = {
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
    "phase": [
        {
            "factors": [{"mode": 0, "conjugate": True}, {"mode": 1, "lag": 0}],
            "part": "imag",
        }
    ],
}
_MOMENT = {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2}
_CHAIN = {"stats": {"signal": "lagged.lagged"}}
_COMPLEX_IC = [[1.0 + 0.0j, 0.2 + 0.1j]]
_REAL_IC = [[1.0, 0.2]]


class _Chunked(CayleyMaruyama):
    """Four-step chunks, so the chain crosses several deliveries."""

    def __init__(self) -> None:
        super().__init__(CayleyMaruyamaConfig(chunk_steps=4))


def _chain_section(*, moment: bool) -> dict[str, Any]:
    section: dict[str, Any] = {
        "lagged": {
            "plugin": "multitime_observable",
            "config": {"units": "1", "observables": _OBSERVABLES},
        },
        "stats": {
            "plugin": "trajectory_statistics",
            "config": {
                "channels": list(_OBSERVABLES),
                "units": "1",
                "time_blocks": 2,
            },
        },
    }
    if moment:
        section["moments"] = {"plugin": "moment_statistics", "config": _MOMENT}
    return section


def _run(
    section: dict[str, Any],
    bindings: dict[str, dict[str, str]],
    *,
    ic: list[list[complex]],
    streaming: str = "required",
) -> Any:
    """Run one job of a graph on the real engine."""
    discovery.discover_plugins()
    from models.kerr_2mode import Kerr2ModeModel

    graph = compile_product_graph(
        plugin_config={"analyser": section},
        registry=registry,
        input_bindings=bindings or None,
    )
    analysers = {
        label: registry.create_plugin_instance(
            "analyser", {"name": spec["plugin"], **spec["config"]}
        )
        for label, spec in section.items()
    }
    engine = Engine(
        config=EngineConfig(
            t0=0.0,
            t1=8 * 0.01,
            dt=0.01,
            n_traj=8,
            seed=91,
            ic=ic,
            rng_group_size=8,
            trajectory_output=None,
            time_streaming=streaming,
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
            "analyser": analysers,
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
    return engine.run(context=context)


def _leaves(bundle: Any, label: str) -> dict[str, np.ndarray]:
    return {
        variable.name: np.asarray(
            bundle.products[label].handle(variable.name).materialize()
        )
        for variable in bundle.products[label].variables
    }


@requires_cuda
def test_a_transform_chain_feeds_real_channels_to_the_generated_kernel(monkeypatch):
    """The chain is admitted and its real-channel kernel really runs."""
    section = _chain_section(moment=False)
    folds = {"n": 0}
    real_fold = ChannelReduction.fold

    def counting_fold(self: Any, *args: Any, **kwargs: Any) -> Any:
        folds["n"] += 1
        return real_fold(self, *args, **kwargs)

    monkeypatch.setattr(ChannelReduction, "fold", counting_fold)
    reset_batched_dispatch_counts()
    bundle = _run(section, _CHAIN, ic=_COMPLEX_IC)
    plan = bundle.metadata["execution_plan"]
    assert plan["time_streaming_resolved"] == "time_streamed"
    assert plan["time_plan"]["chunk_nodes"] == ["analyser.lagged"]
    assert plan["time_plan"]["time_reduction_nodes"] == ["analyser.stats"]
    # The record is complex, the transform publishes float64 channels and the
    # generated real-channel kernel consumed them: it was launched, not
    # bypassed by the generic fold.
    assert folds["n"] > 0
    assert sorted(bundle.products) == ["stats"]

    reference = _run(section, _CHAIN, ic=_COMPLEX_IC, streaming="off")
    assert (
        reference.metadata["execution_plan"]["time_streaming_resolved"]
        == "materialized"
    )
    streamed = _leaves(bundle, "stats")
    expected = _leaves(reference, "stats")
    assert sorted(streamed) == sorted(expected)
    for name, values in streamed.items():
        np.testing.assert_allclose(
            values,
            expected[name],
            rtol=1e-12,
            atol=1e-13,
            err_msg=f"streamed chain leaf {name!r}",
        )


@requires_cuda
def test_a_mixed_graph_keeps_the_fast_root_and_the_transform_chain():
    """A fast-path root and a transform chain coexist in one streamed pass."""
    section = _chain_section(moment=True)
    reset_batched_dispatch_counts()
    bundle = _run(section, _CHAIN, ic=_COMPLEX_IC)
    counts = batched_dispatch_counts()
    assert counts.get("moments", 0) > 0, counts
    assert sorted(bundle.products) == ["moments", "stats"]

    moment_alone = _run(
        {"moments": {"plugin": "moment_statistics", "config": _MOMENT}},
        {},
        ic=_COMPLEX_IC,
    )
    chain_alone = _run(_chain_section(moment=False), _CHAIN, ic=_COMPLEX_IC)

    for name, values in _leaves(bundle, "moments").items():
        np.testing.assert_array_equal(
            values,
            _leaves(moment_alone, "moments")[name],
            err_msg=f"moment leaf {name!r} beside the chain",
        )
    for name, values in _leaves(bundle, "stats").items():
        np.testing.assert_array_equal(
            values,
            _leaves(chain_alone, "stats")[name],
            err_msg=f"chain leaf {name!r} beside the moment root",
        )


@requires_cuda
def test_the_root_gate_still_refuses_a_real_initial_condition():
    """The fast-path root keeps the M10a refusal for a float64 record."""
    with pytest.raises(TypeError, match="float64"):
        _run(_chain_section(moment=True), _CHAIN, ic=_REAL_IC)
