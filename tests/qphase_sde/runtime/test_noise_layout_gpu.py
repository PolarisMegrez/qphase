"""M11 §6.1: the new noise layout on a real CUDA device, value for value.

Two layers are checked:

* the fused chunk kernel itself - with the historical ``(C, B, Z)`` block, with
  one contiguous block per logical RNG group, and with the ``sqrt(dt)`` scale
  applied by the entry instead of the caller - produces bit-identical final and
  saved states on a tile with a real short tail group,
* a whole streamed job of **both** production models (Kerr full three-mode and
  the collective-loss Kerr trimer, Cayley-Maruyama chunk, two statistics
  plugins, several scan points, two physical batches, twelve chunks) publishes
  bit-identical leaves in all three modes, and the layout that was declared is
  the one that actually ran.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qphase.core.project import ProjectContext
from qphase.core.registry import discovery
from qphase.core.scheduler import Scheduler
from qphase.core.system_config import SystemConfig
from qphase.core.workflow import load_workflow
from qphase.data import load_products
from qphase_sde.numerics.noise_layout import FusedNoiseLayout
from qphase_sde.runtime import rng as rng_module
from qphase_sde.runtime.rng import (
    _GroupedRNG,
    chunk_noise_layout,
    fill_logical_group_blocks,
    group_block_fill_count,
    reset_noise_layout_counts,
    strided_fallback_count,
)

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.e2e]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

_PARAMS = {
    "omega_a": 0.0,
    "omega_b": 0.5,
    "omega_c": -0.5,
    "chi": 0.001,
    "gamma_a": 3.0,
    "gamma_b": 0.7993197086840077,
    "gamma_c": 0.9572027428720037,
    "g_ab": 4.0,
    "g_ac": 0.1,
    "g_bc": 2.0,
}

_KERR_WORKFLOW = """
schema: qphase.workflow/2
id: m11_noise_layout
title: M11 noise layout
jobs:
- name: m11_noise_layout
  save: true
  scan:
    axes:
      omega_a:
        target: model.kerr_full_3mode.omega_a
        values: [0.0, 0.05, 0.1]
  engine:
    sde:
      t0: 0.4
      t1: 2.0
      dt: 0.02
      n_traj: 10
      seed: 26121901
      ic: [["1.0+0.0j", "0.5+0.0j", "0.2+0.0j"]]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      trajectory_batch_size: 8
      rng_group_size: 4
      checkpoint:
        level: batch
  backend:
    cupy:
      float_dtype: float64
  integrator:
    cayley_maruyama:
      fused: required
      chunk_steps: 8
      max_modes: 16
  model:
    kerr_full_3mode:
      omega_a: 0.0
      omega_b: 0.5
      omega_c: -0.5
      chi: 0.001
      gamma_a: 3.0
      gamma_b: 0.7993197086840077
      gamma_c: 0.9572027428720037
      g_ab: 4.0
      g_ac: 0.1
      g_bc: 2.0
  analyser:
    moment_statistics:
      modes: [0, 1, 2]
      time_blocks: 2
      min_block_samples: 2
    trajectory_statistics:
      time_blocks: 2
      observables:
        left_0_real:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 0
            lag: 1
          scale: 1.0
          part: real
        delta_0_imag:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 1
          scale: 1.0
          part: imag
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 0
          scale: -1.0
          part: imag
"""


def _bitwise_equal(left: Any, right: Any) -> bool:
    """Compare two arrays by their raw bytes after fixing dtype and layout."""
    first = np.ascontiguousarray(np.asarray(left))
    second = np.ascontiguousarray(np.asarray(right))
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    return bool(first.tobytes() == second.tobytes())


@requires_cuda
@pytest.mark.parametrize(
    ("model_name", "module_name", "noise_dim", "state_modes"),
    [
        ("kerr_3mode", "kerr_3mode", 6, 3),
        ("kerr_2mode", "kerr_2mode", 4, 2),
    ],
)
def test_the_fused_chunk_kernel_reads_both_layouts_bit_for_bit(
    model_name, module_name, noise_dim, state_modes
):
    """Legacy block, group block and in-kernel scaling agree exactly."""
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend

    module = __import__(
        f"models.kernels.cayley_maruyama.{module_name}", fromlist=["fused_step_chunk"]
    )
    backend = CuPyBackend()
    n_steps, dt = 9, 0.02
    pattern, points = (4, 4, 2), 3
    n_rows = sum(pattern) * points
    offsets, modes = (3, 7, 9), tuple(range(state_modes))
    generator = np.random.default_rng(11)
    real = generator.standard_normal((n_rows, state_modes))
    imaginary = generator.standard_normal((n_rows, state_modes))
    state = real + 1j * imaginary
    params = dict(_PARAMS) if state_modes == 3 else {
        "omega_a": 0.0,
        "omega_b": -0.01,
        "chi": 0.01,
        "gamma_a": 0.5,
        "gamma_b": 1.8728,
        "g": 0.5,
    }

    def run(mode: str) -> tuple[np.ndarray, np.ndarray]:
        n_groups = len(pattern) * points
        handles = tuple(backend.rng(500 + 31 * index) for index in range(n_groups))
        grouped = _GroupedRNG(handles, max(pattern), pattern * points, points=points)
        y = backend.asarray(state.copy())
        if mode == "step_major":
            noise = backend.empty((n_steps, n_rows, noise_dim), np.float64)
            rng_module.draw_standard_normal_into(backend, grouped, noise)
            noise *= backend.asarray(dt**0.5, dtype=np.float64)
            final, saved = module.fused_step_chunk(
                y, dt, params, noise, backend, n_steps=n_steps,
                save_offsets=offsets, record_modes=modes,
            )
        else:
            layout = chunk_noise_layout(
                grouped,
                n_steps=n_steps,
                n_rows=n_rows,
                noise_dim=noise_dim,
                points=points,
            )
            assert isinstance(layout, FusedNoiseLayout)
            flat = backend.empty((layout.n_elements,), np.float64)
            fill_logical_group_blocks(backend, grouped, flat, layout)
            if mode == "block_prescaled":
                flat *= backend.asarray(dt**0.5, dtype=np.float64)
            else:
                layout = FusedNoiseLayout(
                    name=layout.name,
                    n_steps=layout.n_steps,
                    n_rows=layout.n_rows,
                    noise_dim=layout.noise_dim,
                    rows_per_point=layout.rows_per_point,
                    group_size=layout.group_size,
                    groups_per_point=layout.groups_per_point,
                    tail_group_rows=layout.tail_group_rows,
                    scale=float(dt**0.5),
                )
            final, saved = module.fused_step_chunk(
                y, dt, params, flat, backend, n_steps=n_steps,
                save_offsets=offsets, record_modes=modes, noise_layout=layout,
            )
        return cp.asnumpy(final), cp.asnumpy(saved)

    reference = run("step_major")
    for mode in ("block_prescaled", "block_scaled"):
        final, saved = run(mode)
        assert _bitwise_equal(final, reference[0]), f"{mode} final state differs"
        assert _bitwise_equal(saved, reference[1]), f"{mode} saved states differ"


@requires_cuda
def test_a_provider_cannot_be_handed_a_layout_it_did_not_declare():
    """A mislabelled buffer is refused instead of silently misread."""
    from qphase.backend.cupy_backend import CuPyBackend

    module = __import__(
        "models.kernels.cayley_maruyama.kerr_3mode", fromlist=["fused_step_chunk"]
    )
    backend = CuPyBackend()
    y = backend.empty((4, 3), np.complex128)
    flat = backend.empty((6 * 4 * 6,), np.float64)
    layout = FusedNoiseLayout(
        name="logical_group_block",
        n_steps=6,
        n_rows=4,
        noise_dim=6,
        rows_per_point=4,
        group_size=4,
        groups_per_point=1,
        tail_group_rows=4,
    )
    with pytest.raises(ValueError, match="declares"):
        module.fused_step_chunk(
            y, 0.01, _PARAMS, flat, backend, n_steps=5,
            save_offsets=(1,), record_modes=(0,), noise_layout=layout,
        )
    with pytest.raises(ValueError, match="cannot read noise layout"):
        module.fused_step_chunk(
            y, 0.01, _PARAMS, flat, backend, n_steps=6,
            save_offsets=(1,), record_modes=(0,),
            noise_layout=SimpleNamespace(name="step_trajectory"),
        )


_CLK3_WORKFLOW = """
schema: qphase.workflow/2
id: m11_noise_layout_clk3
title: M11 noise layout CLK3
jobs:
- name: m11_noise_layout_clk3
  save: true
  scan:
    axes:
      omega_c:
        target: model.collective_loss_kerr_3mode.omega_c
        values: [1.0967468284070492, 1.0972468284070491, 1.0977468284070492]
  engine:
    sde:
      t0: 0.8
      t1: 4.0
      dt: 0.04
      n_traj: 10
      seed: 26121902
      ic: [["32.5964406+0.0j", "7.82417847-3.70743770j", "-14.27722901-2.01412483j"]]
      adaptive: false
      analysis_stride: 1
      trajectory_output: null
      time_streaming: required
      trajectory_batching: required
      trajectory_batch_size: 8
      rng_group_size: 4
      checkpoint:
        level: batch
  backend:
    cupy:
      float_dtype: float64
  integrator:
    cayley_maruyama:
      fused: required
      chunk_steps: 8
      max_modes: 16
  model:
    collective_loss_kerr_3mode:
      omega_a: 0.0
      omega_b: -0.01808028668165207
      omega_c: 1.0967468284070492
      chi: 3.548688561976006e-05
      g_ab: 0.006479437632129051
      g_ac: 0.6035382548114513
      g_bc: 0.0021544100365580555
      pump_a: 0.07598771590146015
      kappa_bright: 1.0
      kappa_dark: 0.1775148709287836
  analyser:
    moment_statistics:
      modes: [0, 1, 2]
      time_blocks: 2
      min_block_samples: 2
    trajectory_statistics:
      time_blocks: 2
      observables:
        left_0_real:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 0
            lag: 1
          scale: 1.0
          part: real
        delta_1_imag:
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 1
          scale: 1.0
          part: imag
        - factors:
          - mode: 2
            conjugate: true
          - mode: 1
            lag: 0
          scale: -1.0
          part: imag
"""


def _leaves(directory: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            variable.name: np.asarray(product.handle(variable.name).materialize())
            for variable in product.variables
        }
        for name, product in load_products(directory).items()
    }


def _run(project: ProjectContext, workflow: Any, job_id: str) -> Path:
    system = SystemConfig()
    system.scan_runtime.checkpoint.enabled = True
    scheduler = Scheduler(system_config=system, project=project)
    results = scheduler.run(workflow)
    assert results and results[0].success, results
    session_dir = scheduler.session_dir
    assert session_dir is not None
    return session_dir / job_id


def _project(root: Path, text: str, job_id: str) -> tuple[ProjectContext, Any]:
    discovery.discover_plugins()
    discovery.discover_local_plugins()
    project = ProjectContext.create(root / "project", name="M11 noise layout")
    path = project.workflow_root / f"{job_id}.yaml"
    path.write_text(text, encoding="utf-8")
    return project, load_workflow(path)


@requires_cuda
@pytest.mark.parametrize(
    ("job_id", "text"),
    [
        ("m11_noise_layout", _KERR_WORKFLOW),
        ("m11_noise_layout_clk3", _CLK3_WORKFLOW),
    ],
)
def test_a_streamed_job_publishes_the_same_leaves_in_every_noise_layout(
    tmp_path, job_id, text
):
    """The whole graph, twice: historical layout vs group blocks vs fused scale."""
    arms = {
        "step_major": lambda: rng_module.forced_step_major_noise(),
        "group_block": lambda: rng_module.forced_step_major_noise(False),
        "group_block_engine_scale": lambda: (
            rng_module.forced_step_major_noise(False),
            rng_module.forced_engine_noise_scale(),
        ),
    }
    collected: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    fills: dict[str, int] = {}
    for name, arm in arms.items():
        project, workflow = _project(tmp_path / name, text, job_id)
        reset_noise_layout_counts()
        context = arm()
        if isinstance(context, tuple):
            for manager in context:
                manager.__enter__()
            try:
                reference = _run(project, workflow, job_id)
            finally:
                for manager in reversed(context):
                    manager.__exit__(None, None, None)
        else:
            with context:
                reference = _run(project, workflow, job_id)
        fills[name] = group_block_fill_count()
        assert strided_fallback_count() == 0, name
        collected[name] = _leaves(reference)

    assert fills["step_major"] == 0
    # 3 points x 2 batches x 13 chunks: the group block fill really carried the
    # two new arms.
    assert fills["group_block"] > 0 and fills["group_block_engine_scale"] > 0

    reference_leaves = collected["step_major"]
    assert sorted(reference_leaves) == ["moment_statistics", "trajectory_statistics"]
    compared = 0
    for product, variables in reference_leaves.items():
        for variable, values in variables.items():
            for name in ("group_block", "group_block_engine_scale"):
                other = collected[name][product][variable]
                np.testing.assert_array_equal(
                    values,
                    other,
                    err_msg=f"{name}: published leaf {product!r}.{variable!r}",
                )
                assert _bitwise_equal(values, other)
                compared += 1
    assert compared >= 40
