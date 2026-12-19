"""V1.2 P0-1: the two Schur providers refuse a state they cannot read.

The audit showed that neither fused entry checked the array it handed to the
raw kernel: a real initial value reached the launch as a ``(n, 3)`` float64
buffer while the compiled source read ``complex<double>`` (48 B where the
kernel needs 96 B), and a strided state view produced wrong results without a
word.  Every production role starts from a complex value, so no measurement
was affected — the entries themselves were wrong.

These cases call both entries of both providers directly, with a recording stub
in front of the compiler, and require:

* a **real** state is refused with a message that says how to provide the
  complex form, and **no kernel is submitted**;
* a **strided** state view is refused, and **no kernel is submitted**;
* a normal C-contiguous complex state is accepted at both precisions and
  submits exactly one launch;
* a non-contiguous **noise** view is normalized to the contiguous buffer the
  kernel reads, so its result equals the contiguous-noise result bit for bit
  (this is the layout that used to differ by 0.059 on Kerr);
* a parameter vector of the wrong length and a diffusion factor of another
  precision are refused before any launch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.conftest import cuda_available

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

requires_cuda = pytest.mark.skipif(
    not cuda_available(), reason="CUDA device not available"
)

KERR = dict(
    omega_a=0.5, omega_b=0.3, omega_c=0.2, chi=0.01, gamma_a=1.0,
    gamma_b=0.5, gamma_c=1.0, g_ab=0.1, g_ac=0.05, g_bc=0.2,
)
CLK3 = dict(
    omega_a=0.5, omega_b=0.3, omega_c=0.2, chi=0.012, g_ab=0.11, g_ac=0.05,
    g_bc=0.2, pump_a=0.7, kappa_bright=0.9, kappa_dark=0.35,
)
BASE = {"kerr_full_3mode": KERR, "collective_loss_kerr_3mode": CLK3}
MODULES = {
    "kerr_full_3mode": "models.kernels.cayley_maruyama.kerr_full_3mode",
    "collective_loss_kerr_3mode": "models.kernels.cayley_maruyama.qpsgen",
}


def _model(name: str) -> Any:
    if name == "kerr_full_3mode":
        from models.kerr_full_3mode import KerrFull3ModeModel

        model = KerrFull3ModeModel(**BASE[name])
    else:
        from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel

        model = CollectiveLossKerr3ModeModel(**BASE[name])
    import cupy as cp

    model.params.update(
        {key: cp.asarray(value) for key, value in model.params.items()}
    )
    return model


def _provider(model: Any) -> Any:
    for provider in model.kernel_plugins():
        if provider.scheme == "cayley_maruyama":
            return provider
    raise AssertionError("no Cayley provider")


class _Recorder:
    """Count the kernels a provider compiles and the launches it submits."""

    def __init__(self) -> None:
        self.compiled: list[str] = []
        self.launches: int = 0

    def install(self, monkeypatch: pytest.MonkeyPatch, module_name: str) -> None:
        module = __import__(module_name, fromlist=["compile_cached_kernel"])
        real = module.compile_cached_kernel
        recorder = self

        def compile_cached_kernel(name: str, dtype: str, code: str, **options):
            recorder.compiled.append(dtype)
            kernel = real(name, dtype, code, **options)

            def launch(grid, block, args, *rest, **kwargs):
                recorder.launches += 1
                return kernel(grid, block, args, *rest, **kwargs)

            return launch

        monkeypatch.setattr(module, "compile_cached_kernel", compile_cached_kernel)


def _state(n: int, dtype: Any) -> Any:
    import cupy as cp

    rng = np.random.default_rng(20261219)
    values = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))
    return cp.asarray(values.astype(dtype))


def _noise(n: int, dtype: Any, dt: float = 0.02) -> Any:
    import cupy as cp

    rng = np.random.default_rng(7)
    return cp.asarray((rng.standard_normal((n, 6)) * np.sqrt(dt)).astype(dtype))


def _call(
    provider: Any,
    entry: str,
    y: Any,
    noise: Any,
    params: dict[str, Any],
    *,
    n_steps: int = 4,
) -> Any:
    from qphase.backend.cupy_backend import CuPyBackend

    if entry == "step":
        return provider.step(y, 0.0, 0.02, params, noise, CuPyBackend())
    return provider.step_chunk(
        y,
        0.0,
        0.02,
        params,
        noise,
        CuPyBackend(),
        n_steps=n_steps,
        save_offsets=(n_steps,),
        record_modes=(0, 1, 2),
    )


def _params(model: Any, n: int) -> dict[str, Any]:
    del n
    return dict(model.params)


@requires_cuda
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_a_real_initial_state_is_refused_before_any_launch(
    monkeypatch, model_name, entry, dtype
):
    import cupy as cp

    model = _model(model_name)
    provider = _provider(model)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES[model_name])
    n = 4
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    y = cp.asarray(np.ones((n, 3), dtype=real_dtype))
    noise = _noise(n, real_dtype) if entry == "step" else _chunk_noise(n, 4, real_dtype)
    with pytest.raises(ValueError, match="complex state"):
        _call(provider, entry, y, noise, _params(model, n))
    assert recorder.compiled == []
    assert recorder.launches == 0
    # the message says how to provide the complex form
    assert "1.0+0.0j" in _refusal(
        lambda: _call(provider, entry, y, noise, _params(model, n))
    )


def _refusal(call: Any) -> str:
    try:
        call()
    except ValueError as error:
        return str(error)
    return ""


def _chunk_noise(n: int, n_steps: int, real_dtype: Any, dt: float = 0.02) -> Any:
    import cupy as cp

    rng = np.random.default_rng(11)
    values = rng.standard_normal((n_steps, n, 6)) * np.sqrt(dt)
    return cp.asarray(values.astype(real_dtype))


@requires_cuda
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_a_strided_state_view_is_refused_before_any_launch(
    monkeypatch, model_name, entry, dtype
):
    import cupy as cp

    model = _model(model_name)
    provider = _provider(model)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES[model_name])
    n = 4
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    board = cp.zeros((n, 6), dtype=dtype)
    board[:, ::2] = _state(n, dtype)
    view = board[:, ::2]
    assert not view.flags.c_contiguous
    noise = (
        _noise(n, real_dtype)
        if entry == "step"
        else _chunk_noise(n, 4, real_dtype)
    )
    with pytest.raises(ValueError, match="C-contiguous"):
        _call(provider, entry, view, noise, _params(model, n))
    assert recorder.compiled == []
    assert recorder.launches == 0


@requires_cuda
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_a_contiguous_state_submits_one_kernel(
    monkeypatch, model_name, entry, dtype
):
    import cupy as cp

    model = _model(model_name)
    provider = _provider(model)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES[model_name])
    n = 4
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    y = _state(n, dtype)
    noise = (
        _noise(n, real_dtype)
        if entry == "step"
        else _chunk_noise(n, 4, real_dtype)
    )
    result = _call(provider, entry, y, noise, _params(model, n))
    assert recorder.launches == 1
    produced = result[0] if entry == "step_chunk" else result
    assert produced.dtype == y.dtype
    assert tuple(produced.shape) == (n, 3)
    assert bool(cp.isfinite(produced).all())


@requires_cuda
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_a_strided_noise_view_gives_the_contiguous_result(
    monkeypatch, model_name, entry, dtype
):
    """The deviates are normalized, never read with the wrong stride."""
    import cupy as cp

    model = _model(model_name)
    provider = _provider(model)
    n = 4
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    y = _state(n, dtype)
    if entry == "step":
        board = cp.zeros((n, 12), dtype=real_dtype)
        rng = np.random.default_rng(7)
        values = rng.standard_normal((n, 6)) * np.sqrt(0.02)
        board[:, ::2] = cp.asarray(values.astype(real_dtype))
        viewed, contiguous = board[:, ::2], cp.ascontiguousarray(board[:, ::2])
    else:
        board = cp.zeros((4, n, 12), dtype=real_dtype)
        rng = np.random.default_rng(11)
        values = rng.standard_normal((4, n, 6)) * np.sqrt(0.02)
        board[:, :, ::2] = cp.asarray(values.astype(real_dtype))
        viewed = board[:, :, ::2]
        contiguous = cp.ascontiguousarray(viewed)
    assert not viewed.flags.c_contiguous
    params = _params(model, n)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES[model_name])
    first = _call(provider, entry, y, viewed, params)
    second = _call(provider, entry, y, contiguous, params)
    if entry == "step":
        assert cp.array_equal(first, second)
    else:
        assert cp.array_equal(first[0], second[0])
        assert cp.array_equal(first[1], second[1])


@requires_cuda
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_a_parameter_vector_of_another_length_is_refused(
    monkeypatch, model_name, entry
):
    import cupy as cp

    model = _model(model_name)
    provider = _provider(model)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES[model_name])
    n = 4
    y = _state(n, np.complex128)
    noise = (
        _noise(n, np.float64)
        if entry == "step"
        else _chunk_noise(n, 4, np.float64)
    )
    params = _params(model, n)
    params["omega_a"] = cp.asarray(np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="parameter"):
        _call(provider, entry, y, noise, params)
    assert recorder.compiled == []
    assert recorder.launches == 0


@requires_cuda
@pytest.mark.parametrize("entry", ["step", "step_chunk"])
def test_a_diffusion_factor_of_another_precision_is_refused(monkeypatch, entry):
    """A complex128 factor read as complex64 would be misinterpretation."""
    import cupy as cp

    model = _model("collective_loss_kerr_3mode")
    provider = _provider(model)
    recorder = _Recorder()
    recorder.install(monkeypatch, MODULES["collective_loss_kerr_3mode"])
    n = 4
    y = _state(n, np.complex64)
    noise = (
        _noise(n, np.float32)
        if entry == "step"
        else _chunk_noise(n, 4, np.float32)
    )
    real_diffusion = model.diffusion

    def wide_diffusion(state: Any, t: float, params: dict[str, Any]) -> Any:
        return real_diffusion(state, t, params).astype(cp.complex128)

    monkeypatch.setattr(model, "diffusion", wide_diffusion)
    with pytest.raises(ValueError, match="diffusion factor"):
        _call(provider, entry, y, noise, _params(model, n))
    assert recorder.compiled == []
    assert recorder.launches == 0
