"""V1.2: the Schur-complement Cayley path against an independent reference.

The reference here is the *full* three-mode system of ``models/kerr_full_3mode``
and ``models/collective_loss_kerr_3mode``: ``drift_matrix`` and ``diffusion`` of
the model, the original right-hand side ``(I + h M/2) y + eta`` and
``numpy.linalg.solve``.  It never calls the Schur helper and never uses the
reduced right-hand side ``2y + eta``.

Predetermined tolerances (stated in ``plans/v1.2/verify_schur.py`` and used
here unchanged): the forward gap against the reference is at most
``1e-12 * (1 + |y_ref|)`` for complex128 and ``5e-6 * (1 + |y_ref|)`` for
complex64; the normalized backward error is at most ``64 * eps`` of the real
dtype.  The two guard cases are deliberately ill-conditioned and allow
``max(1e-8, 64 * cond * eps)`` instead.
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
FORWARD = {"complex128": 1e-12, "complex64": 5e-6}
BACKWARD_FACTOR = 64.0


def _model(name: str, overrides: dict | None = None):
    params = dict(BASE[name])
    if overrides:
        params.update(overrides)
    if name == "kerr_full_3mode":
        from models.kerr_full_3mode import KerrFull3ModeModel

        return KerrFull3ModeModel(**params)
    from models.collective_loss_kerr_3mode import CollectiveLossKerr3ModeModel

    return CollectiveLossKerr3ModeModel(**params)


def _gpu_model(name: str, overrides: dict | None = None):
    import cupy as cp

    model = _model(name, overrides)
    model.params.update({key: cp.asarray(value) for key, value in model.params.items()})
    return model


def _matrix(model, y):
    return np.asarray(model.drift_matrix(y, 0.0, model.params))


def _noise_term(model, y, noise):
    """Assemble eta exactly as the complex-basis integrator does."""
    d_w = np.asarray(noise)
    complex_noise = (d_w[:, :3] + 1j * d_w[:, 3:]) / np.sqrt(2.0)
    factor = np.asarray(model.diffusion(y, 0.0, model.params))
    return np.einsum("...jm,...m->...j", factor, complex_noise)


def _reference(model, y, dt, noise):
    matrix = _matrix(model, y)
    eta = _noise_term(model, y, noise)
    identity = np.eye(3, dtype=matrix.dtype)
    lhs = identity - 0.5 * dt * matrix
    rhs = np.einsum("...ij,...j->...i", identity + 0.5 * dt * matrix, y) + eta
    next_state = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return lhs, rhs, next_state


def _backward(model, y_next, y, dt, noise):
    lhs, rhs, _ = _reference(model, y, dt, noise)
    residual = np.einsum("...ij,...j->...i", lhs, y_next) - rhs
    numerator = np.linalg.norm(residual, ord=2, axis=-1)
    denominator = (
        np.linalg.norm(lhs, ord="fro", axis=(-2, -1))
        * np.linalg.norm(y_next, ord=2, axis=-1)
        + np.linalg.norm(rhs, ord=2, axis=-1)
    )
    return float(np.max(numerator / np.where(denominator == 0.0, 1.0, denominator)))


def _fused_step(model_name, y, dt, noise, overrides=None):
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend
    from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama

    model = _gpu_model(model_name, overrides)
    dy = CayleyMaruyama(fused="required").step(
        cp.asarray(y), 0.0, dt, model, cp.asarray(noise), CuPyBackend()
    )
    return cp.asnumpy(dy)


def _cases() -> list[tuple[str, float, str, dict | None]]:
    """``(label, dt, noise, overrides)`` of one model."""
    return [
        ("zero_noise", 0.02, "zero", None),
        ("basis0", 0.02, "basis0", None),
        ("basis3", 0.02, "basis3", None),
        ("random", 0.02, "random", None),
        ("tiny_step", 1e-8, "random", None),
        ("large_step", 0.5, "random", None),
        ("strong_coupling", 0.02, "random", dict(g_ab=1.5, g_ac=1.2, g_bc=1.7)),
        (
            "unequal_loss",
            0.02,
            "random",
            dict(gamma_a=2.0, gamma_b=0.1, gamma_c=3.0),
        ),
    ]


@requires_cuda
@pytest.mark.parametrize("model_name", sorted(BASE))
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_the_fused_step_matches_the_full_system_reference(model_name, dtype):
    rng = np.random.default_rng(20261219)
    real = np.empty(0, dtype=dtype).real.dtype
    for label, dt, noise_kind, overrides in _cases():
        n = 8
        y = (rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))).astype(
            dtype
        )
        if noise_kind == "zero":
            noise = np.zeros((n, 6), dtype=real)
        elif noise_kind.startswith("basis"):
            noise = np.zeros((n, 6), dtype=real)
            noise[:, int(noise_kind[5:])] = 1.0
        else:
            noise = (rng.standard_normal((n, 6)) * np.sqrt(dt)).astype(real)
        if overrides is not None and model_name == "collective_loss_kerr_3mode":
            if set(overrides) == {"gamma_a", "gamma_b", "gamma_c"}:
                overrides = dict(kappa_bright=2.5, kappa_dark=0.05)
        model = _model(model_name, overrides)
        _, _, expected = _reference(model, y.astype(np.complex128), dt, noise)
        dy = _fused_step(model_name, y, dt, noise, overrides)
        y_next = y.astype(np.complex128) + dy.astype(np.complex128)
        magnitude = float(np.max(np.abs(expected)))
        gap = float(np.max(np.abs(y_next - expected)))
        relative = FORWARD[np.dtype(dtype).name]
        assert gap <= relative * (1.0 + magnitude), (
            f"{model_name}/{label}/{np.dtype(dtype).name}: gap {gap:.3e} over "
            f"{relative * (1.0 + magnitude):.3e}"
        )
        bound = BACKWARD_FACTOR * float(np.finfo(real).eps)
        backward = _backward(
            model, y_next, y.astype(np.complex128), dt, noise
        )
        assert backward <= bound, f"{model_name}/{label}: backward {backward:.3e}"


@requires_cuda
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_scan_points_in_one_batch_keep_their_own_constants(model_name):
    """Each row carries its own scan point, so its own constants."""
    rng = np.random.default_rng(7)
    n = 6
    overrides = {key: np.linspace(0.2, 0.9, n) for key in BASE[model_name]}
    y = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))
    dt = 0.02
    noise = rng.standard_normal((n, 6)) * np.sqrt(dt)
    model = _model(model_name, overrides)
    _, _, expected = _reference(model, y, dt, noise)
    dy = _fused_step(model_name, y, dt, noise, overrides)
    magnitude = float(np.max(np.abs(expected)))
    assert float(np.max(np.abs(y + dy - expected))) <= 1e-12 * (1.0 + magnitude)


def _guard_cases() -> list[tuple[str, str, float, dict[str, Any], Any]]:
    """Return both guard cases of ``_schur3``, just past their threshold."""
    cases: list[tuple[str, str, float, dict[str, Any], Any]] = []
    h, k, g_ab, g_ac = 0.5, 0.4, 0.1, 0.05
    gain = (4.0 / h) * float(np.sqrt(1.0 + (h * k / 2.0) ** 2))
    cases.append(
        (
            "kerr_full_3mode",
            "det_block",
            h,
            dict(
                omega_a=0.3, omega_b=0.0, omega_c=0.0, chi=0.01, gamma_a=1.0,
                gamma_b=gain, gamma_c=gain, g_ab=g_ab, g_ac=g_ac, g_bc=k,
            ),
            None,
        )
    )
    cases.append(
        (
            "collective_loss_kerr_3mode",
            "det_block",
            0.5,
            dict(
                omega_a=0.3, omega_b=-0.4, omega_c=-0.4, kappa_bright=-8.0,
                kappa_dark=-8.0, g_bc=0.4,
            ),
            None,
        )
    )
    state = np.zeros((1, 3), dtype=np.complex128)
    state[0, 0] = 1.0
    for name, h, extra in (
        (
            "kerr_full_3mode",
            2.0,
            dict(gamma_b=0.0, gamma_c=4.0, g_ab=1.0, g_ac=0.2, g_bc=1.1),
        ),
        ("collective_loss_kerr_3mode", 0.5, dict(g_ab=4.0, g_ac=4.0)),
    ):
        base = dict(BASE[name])
        base["omega_a"] = 0.0
        base.update(extra)
        model = _model(name, base)
        lhs = np.eye(3, dtype=np.complex128) - 0.5 * h * _matrix(model, state)
        block = lhs[0]
        rho = complex(
            block[0, 1:3] @ np.linalg.solve(block[1:3, 1:3], block[1:3, 0])
        )
        target = rho * (1.0 + 1e-4)
        omega_a = 2.0 * target.imag / h
        if name == "kerr_full_3mode":
            overrides = dict(
                base, omega_a=omega_a, gamma_a=4.0 * (target.real - 1.0) / h
            )
        else:
            overrides = dict(
                base, omega_a=omega_a, pump_a=4.0 * (1.0 - target.real) / h
            )
        cases.append((name, "schur_cancellation", h, overrides, state))
    return cases


@requires_cuda
@pytest.mark.parametrize(
    ("model_name", "label", "dt", "overrides", "state"),
    _guard_cases(),
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_a_guarded_block_is_solved_by_the_pivoted_fallback(
    model_name, label, dt, overrides, state
):
    """Ill-conditioned blocks still solve the same equation to its own accuracy."""
    rng = np.random.default_rng(20261219)
    real = np.float64
    eps = float(np.finfo(real).eps)
    y = (
        np.asarray(state, dtype=np.complex128)
        if state is not None
        else (rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))).astype(
            np.complex128
        )
    )
    noise = rng.standard_normal((y.shape[0], 6)) * np.sqrt(dt)
    model = _model(model_name, overrides)
    lhs, _, expected = _reference(model, y, dt, noise)
    dy = _fused_step(model_name, y, dt, noise, overrides)
    y_next = y + dy
    conditioning = float(np.max(np.linalg.cond(lhs)))
    magnitude = float(np.max(np.abs(expected)))
    allowed = max(1e-8, 64.0 * conditioning * eps) * (1.0 + magnitude)
    gap = float(np.max(np.abs(y_next - expected)))
    assert gap <= allowed, (
        f"{model_name}/{label}: gap {gap:.3e} over {allowed:.3e} "
        f"(conditioning {conditioning:.3e})"
    )
    assert _backward(model, y_next, y, dt, noise) <= 64.0 * eps


@requires_cuda
@pytest.mark.parametrize("model_name", sorted(BASE))
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_large_chi_does_not_cancel_a_small_frequency(model_name, dtype):
    """The constant block keeps the centred form ``omega_a + 2 chi (|a|^2 - 1)``.

    With ``|a|^2 = 1`` the Kerr shift vanishes exactly, so a small ``omega_a``
    must survive a huge ``chi``: the old constant block formed
    ``omega_a - 2 chi`` first and lost every bit of it (audit P1-2).  The three
    amplitudes cover ``|a|^2 = 1`` and its neighbours, where the shift is real
    and large instead of vanishing.
    """
    real = np.empty(0, dtype=dtype).real.dtype
    eps = float(np.finfo(real).eps)
    dt = 0.02
    chi = 1e13 if dtype == np.complex128 else 1e5
    relative = FORWARD[np.dtype(dtype).name]
    for amplitude in (1.0, 1.0 - 5e-4, 1.0 + 5e-4):
        state = np.array([[amplitude + 0.0j, 0.3 + 0.0j, 0.4 - 0.1j]], dtype=dtype)
        noise = np.zeros((1, 6), dtype=real)
        model = _model(model_name, {"chi": chi, "omega_a": 0.323})
        lhs, _, expected = _reference(model, state.astype(np.complex128), dt, noise)
        dy = _fused_step(
            model_name, state, dt, noise, {"chi": chi, "omega_a": 0.323}
        )
        y_next = state.astype(np.complex128) + dy.astype(np.complex128)
        conditioning = float(np.max(np.linalg.cond(lhs)))
        magnitude = float(np.max(np.abs(expected)))
        allowed = max(relative, 64.0 * conditioning * eps) * (1.0 + magnitude)
        gap = float(np.max(np.abs(y_next - expected)))
        assert gap <= allowed, (
            f"{model_name}/chi={chi:g}/|a|={amplitude}: gap {gap:.3e} over "
            f"{allowed:.3e} (conditioning {conditioning:.3e})"
        )


@requires_cuda
@pytest.mark.parametrize("model_name", sorted(BASE))
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_the_chunk_reads_both_layouts_and_honours_saves_and_mode_subsets(
    model_name, dtype
):
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend
    from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama
    from qphase_sde.numerics.noise_layout import FusedNoiseLayout

    backend = CuPyBackend()
    rng = np.random.default_rng(2026)
    real = np.empty(0, dtype=dtype).real.dtype
    real_type = type(real.type(0))
    points, pattern = 3, (4, 4, 2)
    rows_per_point = sum(pattern)
    n_rows = rows_per_point * points
    n_steps, dt = 9, 0.02
    real_state = rng.standard_normal((n_rows, 3)) + 1j * rng.standard_normal(
        (n_rows, 3)
    )
    y = real_state.astype(dtype)
    per_row = rng.standard_normal((points, rows_per_point, n_steps, 6)).astype(real)
    scaled = per_row * real_type(np.sqrt(dt))
    block = np.empty((n_steps, n_rows, 6), dtype=real)
    flat = np.empty((n_steps * n_rows * 6,), dtype=real)
    base_row = 0
    for point in range(points):
        for local in range(rows_per_point):
            block[:, point * rows_per_point + local, :] = scaled[point, local]
        for group, size in enumerate(pattern):
            start = sum(pattern[:group])
            for step in range(n_steps):
                for inside in range(size):
                    dest = (base_row + step * size + inside) * 6
                    flat[dest : dest + 6] = per_row[point, start + inside, step]
            base_row += size * n_steps
    layout = FusedNoiseLayout(
        name="logical_group_block",
        n_steps=n_steps,
        n_rows=n_rows,
        noise_dim=6,
        rows_per_point=rows_per_point,
        group_size=4,
        groups_per_point=len(pattern),
        tail_group_rows=pattern[-1],
        scale=float(np.sqrt(dt)),
    )
    model = _gpu_model(model_name)
    state = cp.asarray(y)
    offsets, modes = (1, 5, n_steps), (2, 1, 0)
    reference = {}
    for tag, noise in (("step_trajectory", block), ("logical_group_block", flat)):
        chunk = CayleyMaruyama(fused="required", chunk_steps=n_steps).step_chunk(
            state,
            0.0,
            dt,
            model,
            cp.asarray(noise),
            backend,
            n_steps=n_steps,
            save_offsets=offsets,
            record_modes=modes,
            **({"noise_layout": layout} if tag != "step_trajectory" else {}),
        )
        reference[tag] = (cp.asnumpy(chunk.final_state), cp.asnumpy(chunk.saved_states))
    first, second = reference["step_trajectory"], reference["logical_group_block"]
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    # the same states one fused step at a time, with the same deviates
    integrator = CayleyMaruyama(fused="required", chunk_steps=n_steps)
    current = state.copy()
    saved = []
    for step in range(n_steps):
        current = current + integrator.step(
            current, step * dt, dt, model, cp.asarray(block[step]), backend
        )
        if step + 1 in offsets:
            saved.append(cp.asnumpy(current)[:, list(modes)])
    magnitude = float(np.max(np.abs(cp.asnumpy(current))))
    limit = FORWARD[np.dtype(dtype).name] * (1.0 + magnitude)
    assert float(np.max(np.abs(first[0] - cp.asnumpy(current)))) <= limit
    assert float(np.max(np.abs(first[1] - np.stack(saved, axis=1)))) <= limit
    # a short tail chunk and a permuted / subset mode selection
    for offsets2, modes2 in (((1, 5), (1, 0, 2)), ((1, 4, 5), (2,))):
        chunk = CayleyMaruyama(fused="required", chunk_steps=5).step_chunk(
            state,
            0.0,
            dt,
            model,
            cp.asarray(block[:5]),
            backend,
            n_steps=5,
            save_offsets=offsets2,
            record_modes=modes2,
        )
        current = state.copy()
        saved = []
        for step in range(5):
            current = current + integrator.step(
                current, step * dt, dt, model, cp.asarray(block[step]), backend
            )
            if step + 1 in offsets2:
                saved.append(cp.asnumpy(current)[:, list(modes2)])
        limit = FORWARD[np.dtype(dtype).name] * (1.0 + magnitude)
        final_gap = float(
            np.max(np.abs(cp.asnumpy(chunk.final_state) - cp.asnumpy(current)))
        )
        assert final_gap <= limit
        assert cp.asnumpy(chunk.saved_states).shape == (
            n_rows,
            len(offsets2),
            len(modes2),
        )
        saved_gap = float(
            np.max(np.abs(cp.asnumpy(chunk.saved_states) - np.stack(saved, axis=1)))
        )
        assert saved_gap <= limit


@requires_cuda
@pytest.mark.parametrize("model_name", sorted(BASE))
def test_the_provider_releases_its_buffers_at_a_batch_boundary(model_name):
    """The per-shape buffers live on the provider and are dropped by its hook."""
    import cupy as cp
    from qphase.backend.cupy_backend import CuPyBackend
    from qphase_sde.integrator.cayley_maruyama import CayleyMaruyama

    backend = CuPyBackend()
    model = _gpu_model(model_name)
    provider = model._kernel_registry.resolve(
        "cayley_maruyama", backend, "step_chunk"
    ).__self__
    rng = np.random.default_rng(11)
    y = cp.asarray(rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3)))
    noise = cp.asarray(rng.standard_normal((4, 6)) * np.sqrt(0.02))
    integrator = CayleyMaruyama(fused="required", chunk_steps=4)
    integrator.step(y, 0.0, 0.02, model, noise, backend)
    integrator.step_chunk(
        y,
        0.0,
        0.02,
        model,
        cp.asarray(rng.standard_normal((4, 4, 6)) * np.sqrt(0.02)),
        backend,
        n_steps=4,
        save_offsets=(4,),
        record_modes=(0, 1, 2),
    )
    assert provider._step_buffers and provider._chunk_buffers
    provider.release_device_buffers()
    assert not provider._step_buffers
    assert not provider._chunk_buffers
    assert not provider._chunk_buffer_keys
