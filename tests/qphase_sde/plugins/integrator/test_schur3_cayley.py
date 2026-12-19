"""V1.2 Schur-complement Cayley path: contract, guards and isolation.

These are the source-level contracts of the private reduction in
``models/kernels/cayley_maruyama/_schur3.py`` and of the two providers that
use it.  Nothing here needs a CUDA device; the numeric side lives in
``tests/qphase_sde/e2e/test_schur_cayley_gpu.py`` and the recovery side in
``tests/qphase_sde/runtime/test_schur_resume_gpu.py``.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from models.kernels.cayley_maruyama._schur3 import (
    GUARD_LIMIT_RATIO,
    SCHUR3_DEVICE_SOURCE,
    SchurHook,
)
from tests.conftest import cuda_available

pytestmark = pytest.mark.unit

KERR = dict(
    omega_a=0.5, omega_b=0.3, omega_c=0.2, chi=0.01, gamma_a=1.0,
    gamma_b=0.5, gamma_c=1.0, g_ab=0.1, g_ac=0.05, g_bc=0.2,
)
CLK3 = dict(
    omega_a=0.5, omega_b=0.3, omega_c=0.2, chi=0.012, g_ab=0.11, g_ac=0.05,
    g_bc=0.2, pump_a=0.7, kappa_bright=0.9, kappa_dark=0.35,
)


def _model(name: str) -> Any:
    if name == "kerr_full_3mode":
        from models.kerr_full_3mode import KerrFull3ModeModel

        return KerrFull3ModeModel(**KERR)
    if name == "collective_loss_kerr_3mode":
        from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel

        return CollectiveLossKerr3ModeModel(**CLK3)
    raise AssertionError(name)


def _cayley_provider(model: Any) -> Any:
    for provider in model.kernel_plugins():
        if provider.scheme == "cayley_maruyama":
            return provider
    raise AssertionError("no Cayley provider")


@pytest.mark.parametrize("name", ["kerr_full_3mode", "collective_loss_kerr_3mode"])
def test_the_models_declare_their_numerical_implementation_version(name):
    model = _model(name)
    assert model.numerical_implementation_version == "cayley-schur3-v2"


@pytest.mark.parametrize("name", ["kerr_full_3mode", "collective_loss_kerr_3mode"])
def test_the_version_is_inside_the_fingerprinted_model_module(name):
    """The resume identity digests the model file; the version lives in it."""
    from qphase_sde.runtime.resume import source_fingerprint

    model = _model(name)
    module = __import__(type(model).__module__, fromlist=["_"])
    digest = hashlib.sha256(open(module.__file__, "rb").read()).hexdigest()
    assert source_fingerprint(model) == digest
    assert "numerical_implementation_version" in open(
        module.__file__, encoding="utf-8"
    ).read()


def test_guard_ratios_are_the_fourth_root_of_epsilon():
    assert GUARD_LIMIT_RATIO["float64"] == pytest.approx(
        np.finfo(np.float64).eps ** 0.25, rel=0.0, abs=0.0
    )
    assert GUARD_LIMIT_RATIO["float32"] == pytest.approx(
        np.finfo(np.float32).eps ** 0.25, rel=0.0, abs=0.0
    )
    assert GUARD_LIMIT_RATIO["float64"] == 2.0**-13


def test_the_device_source_uses_both_limits_and_never_clips_a_denominator():
    source = SCHUR3_DEVICE_SOURCE
    assert "1.220703125e-04" in source
    assert "0.018581361171917516" in source
    # the reduction, the pivoted fallback and the guard switch are present
    assert "s3_prepare_" in source and "s3_pivoted_" in source
    assert "s3_abssq_" in source and "limit * limit" in source
    # no clamping, no re-draw: the only divisions are the complex ones
    assert "fmax" not in source and "max(den" not in source


@pytest.mark.parametrize("name", ["kerr_full_3mode", "collective_loss_kerr_3mode"])
def test_both_providers_compile_the_schur_helper(name):
    model = _model(name)
    provider = _cayley_provider(model)
    if name == "collective_loss_kerr_3mode":
        step, chunk, _ = provider._generated
    else:
        from models.kernels.cayley_maruyama import kerr_full_3mode as full

        step = full._STEP_SOURCE
        chunk = full._CHUNK_SOURCE
    for source in (step, chunk):
        assert "s3_solve_" in source
        assert "s3_prepare_" in source


def test_the_collective_loss_source_keeps_its_physics_and_noise_convention():
    """The generated physics, the fingerprint and the 1/sqrt(2) stay."""
    from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel

    model = _model("collective_loss_kerr_3mode")
    provider = _cayley_provider(model)
    step, chunk, parameter_names = provider._generated
    fingerprint = (
        CollectiveLossKerr3ModeModel.cam_qpsgen_dynamics()
        .to_model_spec(name=model.name)
        .fingerprint
    )
    assert parameter_names == (
        "omega_a", "omega_b", "omega_c", "chi", "g_ab", "g_ac", "g_bc",
        "pump_a", "kappa_bright", "kappa_dark",
    )
    for source in (step, chunk):
        marker = f"// Model equations generated from qpsgen fingerprint: {fingerprint}"
        assert marker in source
        # the brightness/darkness channels and the pump survive in the blocks
        assert "kappa_bright" not in source  # they are the parameters p7..p9
        assert "(1.0/4.0)*half_dt*(p8 + p9) + 1" in source
        assert "(1.0/4.0)*half_dt*(p8 - p9)" in source
        assert "s3_make_$S$(-1.0/2.0*half_dt*p7 + 1, half_dt*p0)" in source
        # the frequency shift rides with |a|^2 - 1, not with the constant
        assert "s3_make_$S$(0, 2*half_dt*p3)" in source
        # one sqrt(2) convention, applied to the deviates, as before
        assert "noise[0] * inv_sqrt_two" in source
        assert "diffusion_factor[0]" in source
        # the original elimination is gone from this model's sources
        assert "Fixed-size complex Gaussian elimination" not in source


def test_the_schur_hook_is_only_declared_by_the_collective_loss_provider():
    from models.collective_kerr_2mode import CollectiveKerr2ModeModel
    from models.reservoir_kerr_3mode import ReservoirKerr3ModeModel

    hook = _cayley_provider(_model("collective_loss_kerr_3mode"))._schur_hook()
    assert isinstance(hook, SchurHook)
    for model in (
        CollectiveKerr2ModeModel(
            omega_0=0.5, delta=0.3, chi=0.01, g=0.2,
            kappa_bright=0.6, pump_bright=0.4, kappa_dark=0.15,
        ),
        ReservoirKerr3ModeModel(
            omega_r=0.4, omega_0=0.5, delta=0.3, chi=0.01, g=0.2, g_r=0.15,
            kappa_r=0.2, pump_r=0.4, kappa_local=0.6,
        ),
    ):
        assert _cayley_provider(model)._schur_hook() is None


def test_the_other_qpsgen_models_keep_the_generated_elimination():
    from models.collective_kerr_2mode import CollectiveKerr2ModeModel
    from models.reservoir_kerr_3mode import ReservoirKerr3ModeModel

    for model in (
        CollectiveKerr2ModeModel(
            omega_0=0.5, delta=0.3, chi=0.01, g=0.2,
            kappa_bright=0.6, pump_bright=0.4, kappa_dark=0.15,
        ),
        ReservoirKerr3ModeModel(
            omega_r=0.4, omega_0=0.5, delta=0.3, chi=0.01, g=0.2, g_r=0.15,
            kappa_r=0.2, pump_r=0.4, kappa_local=0.6,
        ),
    ):
        step, chunk, _ = _cayley_provider(model)._generated
        for source in (step, chunk):
            assert "s3_" not in source
            assert "Fixed-size complex Gaussian elimination" in source
            assert "fg_div_$S$" in source


def test_plain_three_mode_kerr_and_euler_are_not_switched():
    from qphase.backend.cupy_backend import CuPyBackend

    from models.kernels.cayley_maruyama import kerr_3mode
    from models.kernels.cayley_maruyama.kerr_full_3mode import (
        KerrFull3ModeCayleyCuPyKernel,
    )
    from models.kernels.euler_maruyama.kerr_3mode import Kerr3ModeEulerCuPyKernel
    from models.kernels.euler_maruyama.kerr_full_3mode import (
        KerrFull3ModeEulerCuPyKernel,
    )
    from models.kerr_3mode import Kerr3ModeModel

    plain = Kerr3ModeModel(
        omega_a=0.5, omega_b=0.3, omega_c=0.2, chi=0.01, gamma_a=1.0,
        gamma_b=0.5, gamma_c=1.0, g_ab=0.1, g_ac=0.05,
    )
    backend = CuPyBackend()
    assert type(
        plain._kernel_registry.resolve("cayley_maruyama", backend, "step").__self__
    ) is kerr_3mode.Kerr3ModeCayleyCuPyKernel
    assert "s3_" not in kerr_3mode._DEVICE_SOURCE
    assert "cofactor00" in kerr_3mode._DEVICE_SOURCE
    assert KerrFull3ModeCayleyCuPyKernel.__mro__[1].__name__ == "ModelKernelPlugin"
    assert KerrFull3ModeEulerCuPyKernel.__mro__[1] is Kerr3ModeEulerCuPyKernel


@pytest.mark.skipif(not cuda_available(), reason="CUDA device not available")
def test_the_kernel_cache_key_separates_implementation_precision_and_operation():
    """Same name, different source or dtype, never share a compiled kernel."""
    from models.kernels.cupy_utils import compile_cached_kernel

    source = 'extern "C" __global__ void __k_probe_func__(double* x) { x[0] = 1.0; }'
    other = 'extern "C" __global__ void __k_probe_func__(double* x) { x[0] = 2.0; }'
    first = compile_cached_kernel("k_probe", "complex<double>", source)
    second = compile_cached_kernel("k_probe", "complex<double>", other)
    third = compile_cached_kernel("k_probe", "complex<float>", source)
    again = compile_cached_kernel("k_probe", "complex<double>", source)
    assert first is again
    assert first is not second
    assert first is not third


class _FakeDrift:
    """A qpsgen-spelled 3x3 matrix with the c/p code symbols."""

    def __init__(self, matrix: Any) -> None:
        self.matrix = matrix


def _code_symbols() -> tuple[Any, Any]:
    import sympy as sp

    coordinates = tuple(sp.Symbol(f"c{index}", real=True) for index in range(9))
    parameters = tuple(sp.Symbol(f"p{index}", real=True) for index in range(10))
    return coordinates, parameters


def _valid_matrix() -> Any:
    import sympy as sp

    _, p = _code_symbols()
    matrix = sp.zeros(3, 3)
    matrix[0, 0] = p[7] / 2 - sp.I * (p[0] - 2 * p[3]) - 2 * sp.I * p[3] * sp.Symbol(
        "c0", real=True
    )
    matrix[0, 1] = matrix[1, 0] = -sp.I * p[4]
    matrix[0, 2] = matrix[2, 0] = -sp.I * p[5]
    matrix[1, 1] = -sp.I * p[1] - p[8] / 4
    matrix[1, 2] = matrix[2, 1] = -sp.I * p[6] - p[8] / 4
    matrix[2, 2] = -sp.I * p[2] - p[8] / 4
    return matrix


def test_the_constant_block_split_accepts_the_model_shape():
    from models.kernels.cayley_maruyama.collective_loss_kerr_3mode import (
        _constant_blocks,
    )

    coordinates, _ = _code_symbols()
    base, slope, constant = _constant_blocks(_valid_matrix(), coordinates)
    assert not (base.free_symbols & set(coordinates))
    assert slope == -2 * __import__("sympy").I * __import__("sympy").Symbol(
        "p3", real=True
    )
    # M[0,0](|a|^2 = 1) is the constant part: the Kerr shift cancels here
    assert base.subs({s: 0 for s in coordinates}) == base
    assert sorted(constant) == [
        (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2),
    ]


def test_the_constant_block_split_refuses_a_moving_constant_entry():
    from models.kernels.cayley_maruyama.collective_loss_kerr_3mode import (
        _constant_blocks,
    )

    coordinates, p = _code_symbols()
    matrix = _valid_matrix()
    matrix[1, 1] = matrix[1, 1] + p[3] * coordinates[0]
    with pytest.raises(ValueError, match="constant block entry"):
        _constant_blocks(matrix, coordinates)


def test_the_constant_block_split_refuses_a_nonlinear_moving_entry():
    from models.kernels.cayley_maruyama.collective_loss_kerr_3mode import (
        _constant_blocks,
    )

    coordinates, p = _code_symbols()
    matrix = _valid_matrix()
    matrix[0, 0] = matrix[0, 0] + p[3] * coordinates[0] ** 2
    with pytest.raises(ValueError, match="affine"):
        _constant_blocks(matrix, coordinates)


def test_the_constant_block_split_refuses_a_second_moving_direction():
    from models.kernels.cayley_maruyama.collective_loss_kerr_3mode import (
        _constant_blocks,
    )

    coordinates, p = _code_symbols()
    matrix = _valid_matrix()
    matrix[0, 0] = matrix[0, 0] + p[3] * coordinates[1]
    with pytest.raises(ValueError, match="affine"):
        _constant_blocks(matrix, coordinates)


def test_the_noise_scale_is_applied_once_by_whichever_layer_owns_it():
    """Both providers declare the layout and the in-entry scale, as before."""
    for name in ("kerr_full_3mode", "collective_loss_kerr_3mode"):
        provider = _cayley_provider(_model(name))
        assert provider.chunk_noise_capability() == ("logical_group_block", True)


def _snapshot_meta() -> dict[str, Any]:
    """Build one stored snapshot meta with the model fingerprint of a run."""
    from qphase_sde.runtime.resume import (
        SDE_RESUME_ALGORITHM,
        SDE_SNAPSHOT_PROTOCOL,
        plugin_fingerprints,
        source_fingerprint,
    )

    model = _model("collective_loss_kerr_3mode")
    return {
        "protocol": SDE_SNAPSHOT_PROTOCOL,
        "algorithm": SDE_RESUME_ALGORITHM,
        "scientific": {"dt": 0.02, "steps": 8},
        "layout": {"tile_count": 1},
        "fingerprints": plugin_fingerprints(
            model=model,
            integrator=object(),
            analysers={},
            observers={},
            graph_digest="g",
        ),
        "backend": {"name": "cupy", "float_dtype": "float64"},
        "dtype": "complex128",
        "grid": {},
        "rng": {"strategy": "per_logical_group"},
        "backend_limits": {},
        "_model_source": source_fingerprint(model),
    }


def test_a_changed_model_implementation_version_is_refused():
    """The version lives in the digest, so a new implementation invalidates."""
    from qphase_sde.runtime.resume import (
        SdeCheckpointIncompatibleError,
        verify_snapshot_meta,
    )

    stored = _snapshot_meta()
    verify_snapshot_meta(stored, dict(stored))
    current = _snapshot_meta()
    current["fingerprints"]["model"] = {
        **current["fingerprints"]["model"],
        "source_sha256": "0" * 64,
    }
    with pytest.raises(SdeCheckpointIncompatibleError, match="fingerprints"):
        verify_snapshot_meta(stored, current)


def test_a_changed_plugin_distribution_version_is_refused():
    from qphase_sde.runtime.resume import (
        SdeCheckpointIncompatibleError,
        verify_snapshot_meta,
    )

    stored = _snapshot_meta()
    current = _snapshot_meta()
    identity = current["fingerprints"]["model"]["identity"]
    current["fingerprints"]["model"] = {
        **current["fingerprints"]["model"],
        "identity": {**identity, "distribution_version": "9.9.9"},
    }
    with pytest.raises(SdeCheckpointIncompatibleError, match="fingerprints"):
        verify_snapshot_meta(stored, current)


def test_the_same_version_with_another_scientific_config_is_refused():
    from qphase_sde.runtime.resume import (
        SdeCheckpointIncompatibleError,
        verify_snapshot_meta,
    )

    stored = _snapshot_meta()
    current = _snapshot_meta()
    current["scientific"] = {"dt": 0.01, "steps": 8}
    with pytest.raises(SdeCheckpointIncompatibleError, match="scientific"):
        verify_snapshot_meta(stored, current)
