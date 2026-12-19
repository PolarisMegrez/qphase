"""M12 §7.1: the engine and the planner need no CuPy on a CPU-only host.

The subprocess this module spawns blocks every CuPy module at the import hook
and then imports the engine, the planner, both production analysers, the
generated-kernel module and both fused model integrators before it runs one
small streamed job on the NumPy backend.  Nothing in the process may import
CuPy, the fused kernel module must report no launch and no compilation, and the
published products must still be there.

The run is the whole point: importing a module successfully says nothing about
whether the first *call* reaches for a device, and a host without a GPU must
be able to plan and to run the generic path unchanged.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.unit]

_SCRIPT = r'''
import importlib.abc
import sys


class _NoCuPy(importlib.abc.MetaPathFinder):
    """Refuse every CuPy module, as a host without the stack would."""

    ROOTS = ("cupy", "cupyx", "cupy_backends", "cuda")

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in self.ROOTS:
            raise ImportError(f"module {fullname!r} is unavailable on this host")
        return None


sys.meta_path.insert(0, _NoCuPy())

import numpy as np
from types import SimpleNamespace

import qphase_sde.analyser.moment_statistics
import qphase_sde.analyser.trajectory_statistics
import qphase_sde.engine
import qphase_sde.integrator.cayley_maruyama
import qphase_sde.numerics.multitime
import qphase_sde.numerics.reduction_cuda as reduction_cuda
import qphase_sde.planning
import qphase_sde.runtime.resume
import qphase_sde.runtime.streaming
from qphase.backend.numpy_backend import NumpyBackend
from qphase.core.registry import discovery, registry
from qphase_sde.engine import Engine, EngineConfig
from qphase_sde.graph import compile_product_graph
from qphase_sde.integrator.euler_maruyama import EulerMaruyama

discovery.discover_plugins()
discovery.discover_local_plugins()
model = registry.create_plugin_instance(
    "model",
    {
        "name": "vdp_2mode",
        "omega_a": 0.05,
        "omega_b": 0.0,
        "gamma_a": 2.0,
        "gamma_b": 1.0,
        "Gamma": 0.00001,
        "g": 0.5,
    },
)
section = {
    "moments": {
        "plugin": "moment_statistics",
        "config": {"modes": [0, 1], "time_blocks": 2, "min_block_samples": 2},
    },
    "stats": {
        "plugin": "trajectory_statistics",
        "config": {
            "time_blocks": 2,
            "observables": {
                "left_0_real": [
                    {
                        "factors": [
                            {"mode": 0, "conjugate": True},
                            {"mode": 1, "lag": 1},
                        ],
                        "scale": 1.0,
                        "part": "real",
                    }
                ]
            },
        },
    },
}
graph = compile_product_graph(plugin_config={"analyser": section}, registry=registry)
analysers = {
    "moments": registry.create_plugin_instance(
        "analyser",
        {
            "name": "moment_statistics",
            "modes": [0, 1],
            "time_blocks": 2,
            "min_block_samples": 2,
        },
    ),
    "stats": registry.create_plugin_instance(
        "analyser",
        {
            "name": "trajectory_statistics",
            "time_blocks": 2,
            "observables": section["stats"]["config"]["observables"],
        },
    ),
}
engine = Engine(
    config=EngineConfig(
        t0=0.0,
        t1=0.4,
        dt=0.01,
        n_traj=4,
        seed=17,
        ic=[["1.0+0.0j", "0.0+0.0j"]],
        rng_group_size=4,
        trajectory_output=None,
        time_streaming="required",
        trajectory_batching="auto",
    ),
    plugins={
        "backend": NumpyBackend(),
        "integrator": EulerMaruyama(),
        "model": model,
        "analyser": analysers,
    },
    product_graph=graph,
)
bundle = engine.run(
    context=SimpleNamespace(
        parameter_grid=None,
        progress=None,
        cancellation=None,
        metadata={},
    )
)
occupation = np.asarray(bundle.products["moments"].handle("occupation").materialize())
sums = np.asarray(bundle.products["stats"].handle("per_trajectory_sum").materialize())
assert occupation.shape == (2,), occupation.shape
assert sums.shape == (4, 1), sums.shape
assert np.isfinite(occupation).all() and np.isfinite(sums).all()
plan = bundle.metadata["execution_plan"]
resolved = plan["time_streaming_resolved"]
assert resolved == "time_streamed", resolved
assert reduction_cuda.reduction_launch_counts() == {}
assert reduction_cuda.reduction_kernel_cache_info()["entries"] == 0
leaked = sorted(name for name in sys.modules if name.split(".", 1)[0] in _NoCuPy.ROOTS)
assert not leaked, leaked
print("M12_CPU_ONLY_OK")
'''


def test_the_engine_plans_and_runs_a_streamed_job_without_cupy():
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "M12_CPU_ONLY_OK" in result.stdout
