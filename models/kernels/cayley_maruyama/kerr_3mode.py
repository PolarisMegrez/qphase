"""CuPy Cayley-Maruyama kernels for the three-mode Kerr model."""

from __future__ import annotations

from typing import Any

import numpy as np
from qphase.backend.base import BackendBase

from models.kernels.base import ModelKernelPlugin
from models.kernels.cupy_utils import (
    broadcast_param,
    compile_cached_kernel,
    get_lru_buffer,
)
from models.kernels.cupy_utils import (
    synchronize_current_stream as _synchronize_current_stream,
)

_DEVICE_SOURCE = r"""
static __device__ __forceinline__ $CT$ c3_make_$S$($T$ x, $T$ y) {
    $CT$ z; z.x = x; z.y = y; return z;
}

static __device__ __forceinline__ $CT$ c3_add_$S$($CT$ a, $CT$ b) {
    return c3_make_$S$(a.x + b.x, a.y + b.y);
}

static __device__ __forceinline__ $CT$ c3_sub_$S$($CT$ a, $CT$ b) {
    return c3_make_$S$(a.x - b.x, a.y - b.y);
}

static __device__ __forceinline__ $CT$ c3_mul_$S$($CT$ a, $CT$ b) {
    return c3_make_$S$(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static __device__ __forceinline__ $CT$ c3_div_$S$($CT$ a, $CT$ b) {
    $T$ den = b.x * b.x + b.y * b.y;
    return c3_make_$S$(
        (a.x * b.x + a.y * b.y) / den,
        (a.y * b.x - a.x * b.y) / den
    );
}

static __device__ __forceinline__ void advance_kerr_3mode_$S$(
    $CT$* alpha,
    $CT$* beta,
    $CT$* gamma,
    const $T$* noise,
    $T$ omega_a,
    $T$ omega_b,
    $T$ omega_c,
    $T$ chi,
    $T$ gamma_a,
    $T$ gamma_b,
    $T$ gamma_c,
    $T$ coupling_ab,
    $T$ coupling_ac,
    $T$ coupling_bc,
    $T$ dt
) {
    $CT$ a = *alpha;
    $CT$ b = *beta;
    $CT$ c = *gamma;
    $T$ half_dt = ($T$)0.5 * dt;
    $T$ frequency_a = omega_a + ($T$)2.0 * chi * (
        a.x * a.x + a.y * a.y - ($T$)1.0
    );

    $CT$ drift_a = c3_make_$S$(
        -($T$)0.5 * gamma_a * a.x + frequency_a * a.y
            + coupling_ab * b.y + coupling_ac * c.y,
        -($T$)0.5 * gamma_a * a.y - frequency_a * a.x
            - coupling_ab * b.x - coupling_ac * c.x
    );
    $CT$ drift_b = c3_make_$S$(
        -($T$)0.5 * gamma_b * b.x + omega_b * b.y + coupling_ab * a.y
            + coupling_bc * c.y,
        -($T$)0.5 * gamma_b * b.y - omega_b * b.x - coupling_ab * a.x
            - coupling_bc * c.x
    );
    $CT$ drift_c = c3_make_$S$(
        ($T$)0.5 * gamma_c * c.x + omega_c * c.y + coupling_ac * a.y
            + coupling_bc * b.y,
        ($T$)0.5 * gamma_c * c.y - omega_c * c.x - coupling_ac * a.x
            - coupling_bc * b.x
    );

    $T$ sigma_a = sqrt(gamma_a / ($T$)4.0);
    $T$ sigma_b = sqrt(gamma_b / ($T$)4.0);
    $T$ sigma_c = sqrt(gamma_c / ($T$)4.0);
    $CT$ eta_a = c3_make_$S$(sigma_a * noise[0], sigma_a * noise[3]);
    $CT$ eta_b = c3_make_$S$(sigma_b * noise[1], sigma_b * noise[4]);
    $CT$ eta_c = c3_make_$S$(sigma_c * noise[2], sigma_c * noise[5]);
    $CT$ rhs_a = c3_add_$S$(
        c3_add_$S$(a, c3_make_$S$(half_dt * drift_a.x, half_dt * drift_a.y)), eta_a
    );
    $CT$ rhs_b = c3_add_$S$(
        c3_add_$S$(b, c3_make_$S$(half_dt * drift_b.x, half_dt * drift_b.y)), eta_b
    );
    $CT$ rhs_c = c3_add_$S$(
        c3_add_$S$(c, c3_make_$S$(half_dt * drift_c.x, half_dt * drift_c.y)), eta_c
    );

    $CT$ m00 = c3_make_$S$(
        ($T$)1.0 + half_dt * gamma_a / ($T$)2.0,
        half_dt * frequency_a
    );
    $CT$ m01 = c3_make_$S$(($T$)0.0, half_dt * coupling_ab);
    $CT$ m02 = c3_make_$S$(($T$)0.0, half_dt * coupling_ac);
    $CT$ m10 = m01;
    $CT$ m11 = c3_make_$S$(
        ($T$)1.0 + half_dt * gamma_b / ($T$)2.0,
        half_dt * omega_b
    );
    $CT$ m12 = c3_make_$S$(($T$)0.0, half_dt * coupling_bc);
    $CT$ m20 = m02;
    $CT$ m21 = m12;
    $CT$ m22 = c3_make_$S$(
        ($T$)1.0 - half_dt * gamma_c / ($T$)2.0,
        half_dt * omega_c
    );

    $CT$ cofactor00 = c3_sub_$S$(
        c3_mul_$S$(m11, m22), c3_mul_$S$(m12, m21)
    );
    $CT$ cofactor01 = c3_sub_$S$(
        c3_mul_$S$(m02, m21), c3_mul_$S$(m01, m22)
    );
    $CT$ cofactor02 = c3_sub_$S$(
        c3_mul_$S$(m01, m12), c3_mul_$S$(m02, m11)
    );
    $CT$ cofactor11 = c3_sub_$S$(
        c3_mul_$S$(m00, m22), c3_mul_$S$(m02, m20)
    );
    $CT$ cofactor12 = c3_sub_$S$(
        c3_mul_$S$(m02, m10), c3_mul_$S$(m00, m12)
    );
    $CT$ cofactor22 = c3_sub_$S$(
        c3_mul_$S$(m00, m11), c3_mul_$S$(m01, m10)
    );
    $CT$ det = c3_add_$S$(
        c3_add_$S$(
            c3_mul_$S$(m00, cofactor00), c3_mul_$S$(m01, cofactor01)
        ),
        c3_mul_$S$(m02, cofactor02)
    );
    $CT$ numerator_a = c3_add_$S$(
        c3_add_$S$(
            c3_mul_$S$(rhs_a, cofactor00), c3_mul_$S$(rhs_b, cofactor01)
        ),
        c3_mul_$S$(rhs_c, cofactor02)
    );
    $CT$ numerator_b = c3_add_$S$(
        c3_add_$S$(
            c3_mul_$S$(rhs_a, cofactor01), c3_mul_$S$(rhs_b, cofactor11)
        ),
        c3_mul_$S$(rhs_c, cofactor12)
    );
    $CT$ numerator_c = c3_add_$S$(
        c3_add_$S$(
            c3_mul_$S$(rhs_a, cofactor02), c3_mul_$S$(rhs_b, cofactor12)
        ),
        c3_mul_$S$(rhs_c, cofactor22)
    );
    *alpha = c3_div_$S$(numerator_a, det);
    *beta = c3_div_$S$(numerator_b, det);
    *gamma = c3_div_$S$(numerator_c, det);
}
"""

_STEP_SOURCE = (
    _DEVICE_SOURCE
    + r"""
extern "C" __global__
void __kerr_3mode_cayley_step_func__(
    const $CT$* __restrict__ y,
    const $T$* __restrict__ dW,
    const $T$* __restrict__ omega_a,
    const $T$* __restrict__ omega_b,
    const $T$* __restrict__ omega_c,
    const $T$* __restrict__ chi,
    const $T$* __restrict__ gamma_a,
    const $T$* __restrict__ gamma_b,
    const $T$* __restrict__ gamma_c,
    const $T$* __restrict__ g_ab,
    const $T$* __restrict__ g_ac,
    const $T$* __restrict__ g_bc,
    $T$ dt,
    int n,
    $CT$* __restrict__ dy
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    $CT$ alpha = y[i * 3 + 0];
    $CT$ beta = y[i * 3 + 1];
    $CT$ gamma = y[i * 3 + 2];
    $CT$ old_alpha = alpha;
    $CT$ old_beta = beta;
    $CT$ old_gamma = gamma;
    advance_kerr_3mode_$S$(
        &alpha, &beta, &gamma, &dW[i * 6],
        ($T$)omega_a[i], ($T$)omega_b[i], ($T$)omega_c[i], ($T$)chi[i],
        ($T$)gamma_a[i], ($T$)gamma_b[i], ($T$)gamma_c[i],
        ($T$)g_ab[i], ($T$)g_ac[i], ($T$)g_bc[i], dt
    );
    dy[i * 3 + 0] = c3_sub_$S$(alpha, old_alpha);
    dy[i * 3 + 1] = c3_sub_$S$(beta, old_beta);
    dy[i * 3 + 2] = c3_sub_$S$(gamma, old_gamma);
}
"""
)

_CHUNK_SOURCE = (
    _DEVICE_SOURCE
    + r"""
extern "C" __global__
void __kerr_3mode_cayley_chunk_func__(
    const $CT$* __restrict__ y,
    const $T$* __restrict__ dW,
    const $T$* __restrict__ omega_a,
    const $T$* __restrict__ omega_b,
    const $T$* __restrict__ omega_c,
    const $T$* __restrict__ chi,
    const $T$* __restrict__ gamma_a,
    const $T$* __restrict__ gamma_b,
    const $T$* __restrict__ gamma_c,
    const $T$* __restrict__ g_ab,
    const $T$* __restrict__ g_ac,
    const $T$* __restrict__ g_bc,
    $T$ dt,
    int n_steps,
    int n,
    const int* __restrict__ save_offsets,
    int n_saves,
    const int* __restrict__ record_modes,
    int n_record_modes,
    $CT$* __restrict__ final_state,
    $CT$* __restrict__ saved
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    $CT$ alpha = y[i * 3 + 0];
    $CT$ beta = y[i * 3 + 1];
    $CT$ gamma = y[i * 3 + 2];
    $T$ wa = ($T$)omega_a[i];
    $T$ wb = ($T$)omega_b[i];
    $T$ wc = ($T$)omega_c[i];
    $T$ ch = ($T$)chi[i];
    $T$ ga = ($T$)gamma_a[i];
    $T$ gb = ($T$)gamma_b[i];
    $T$ gc = ($T$)gamma_c[i];
    $T$ gab = ($T$)g_ab[i];
    $T$ gac = ($T$)g_ac[i];
    $T$ gbc = ($T$)g_bc[i];
    int save_cursor = 0;

    for (int step = 0; step < n_steps; ++step) {
        int noise_base = (step * n + i) * 6;
        advance_kerr_3mode_$S$(
            &alpha, &beta, &gamma, &dW[noise_base],
            wa, wb, wc, ch, ga, gb, gc, gab, gac, gbc, dt
        );
        if (save_cursor < n_saves && step + 1 == save_offsets[save_cursor]) {
            int save_base = (i * n_saves + save_cursor) * n_record_modes;
            for (int cursor = 0; cursor < n_record_modes; ++cursor) {
                int mode = record_modes[cursor];
                saved[save_base + cursor] = (
                    mode == 0 ? alpha : (mode == 1 ? beta : gamma)
                );
            }
            ++save_cursor;
        }
    }
    final_state[i * 3 + 0] = alpha;
    final_state[i * 3 + 1] = beta;
    final_state[i * 3 + 2] = gamma;
}
"""
)

_BUFFER_CACHE: dict[tuple[int, Any], Any] = {}
_BUFFER_KEYS: list[tuple[int, Any]] = []
_MAX_BUFFERS = 2
_CHUNK_BUFFER_CACHE: dict[tuple[int, int, int, Any], tuple[Any, Any]] = {}
_CHUNK_BUFFER_KEYS: list[tuple[int, int, int, Any]] = []
_LAUNCH_REFERENCES: list[tuple[Any, ...]] = []


def _release_cached_buffers() -> None:
    """Drop every device buffer cached across chunk calls of this kernel."""
    _synchronize_current_stream()
    _BUFFER_CACHE.clear()
    _BUFFER_KEYS.clear()
    _CHUNK_BUFFER_CACHE.clear()
    _CHUNK_BUFFER_KEYS.clear()
    _LAUNCH_REFERENCES.clear()


_PARAMETER_NAMES = (
    "omega_a",
    "omega_b",
    "omega_c",
    "chi",
    "gamma_a",
    "gamma_b",
    "gamma_c",
    "g_ab",
    "g_ac",
    "g_bc",
)


def _typed_source(source: str, dtype: Any, operation: str) -> tuple[str, str]:
    if dtype == np.float32:
        typed = source.replace("$S$", f"f32_{operation}")
        typed = typed.replace("$T$", "float").replace("$CT$", "float2")
        return typed, "complex<float>"
    typed = source.replace("$S$", f"f64_{operation}")
    typed = typed.replace("$T$", "double").replace("$CT$", "double2")
    return typed, "complex<double>"


def _get_buffer(n: int, dtype: Any) -> Any:
    import cupy as cp

    key = (n, dtype)
    if key in _BUFFER_CACHE:
        _BUFFER_KEYS.remove(key)
        _BUFFER_KEYS.append(key)
        return _BUFFER_CACHE[key]
    buffer = cp.empty((n, 3), dtype=dtype)
    _BUFFER_CACHE[key] = buffer
    _BUFFER_KEYS.append(key)
    if len(_BUFFER_KEYS) > _MAX_BUFFERS:
        del _BUFFER_CACHE[_BUFFER_KEYS.pop(0)]
    return buffer


def _retain_launch(*values: Any) -> None:
    _LAUNCH_REFERENCES.append(values)
    if len(_LAUNCH_REFERENCES) > 4:
        _LAUNCH_REFERENCES.pop(0)


def fused_step(
    y: Any,
    dt: float,
    params: dict[str, Any],
    noise: Any,
    backend: BackendBase,
) -> Any:
    """Return one fused Cayley-Maruyama increment on CuPy."""
    del backend
    import cupy as cp

    n = int(y.shape[0])
    if tuple(y.shape) != (n, 3):
        raise ValueError(
            f"Kerr3 Cayley kernel expects state shape (n, 3), got {y.shape}"
        )
    if tuple(noise.shape) != (n, 6):
        raise ValueError(
            f"Kerr3 Cayley kernel expects noise shape (n, 6), got {noise.shape}"
        )
    rdtype = y.real.dtype
    source, ctype = _typed_source(_STEP_SOURCE, rdtype, "step")
    kernel = compile_cached_kernel("kerr_3mode_cayley_step", ctype, source)
    params_device = [
        broadcast_param(params.get(name, 0.0), n, rdtype) for name in _PARAMETER_NAMES
    ]
    d_w = cp.asarray(noise, dtype=rdtype)
    dy = _get_buffer(n, y.dtype)
    threads = 64
    kernel(
        ((n + threads - 1) // threads,),
        (threads,),
        (y, d_w, *params_device, rdtype.type(dt), n, dy),
    )
    _retain_launch(d_w, *params_device)
    return dy


def fused_step_chunk(
    y: Any,
    dt: float,
    params: dict[str, Any],
    noise: Any,
    backend: BackendBase,
    *,
    n_steps: int,
    save_offsets: tuple[int, ...],
    record_modes: tuple[int, ...],
) -> tuple[Any, Any]:
    """Advance a fixed three-mode Kerr chunk and return final and saved states."""
    del backend
    import cupy as cp

    n = int(y.shape[0])
    if tuple(y.shape) != (n, 3):
        raise ValueError(
            f"Kerr3 Cayley kernel expects state shape (n, 3), got {y.shape}"
        )
    if not record_modes or len(set(record_modes)) != len(record_modes):
        raise ValueError("record_modes must be non-empty and unique")
    if any(mode not in (0, 1, 2) for mode in record_modes):
        raise ValueError("Kerr3 chunk record_modes must contain only 0, 1, or 2")
    if tuple(noise.shape) != (n_steps, n, 6):
        raise ValueError(
            "Kerr3 Cayley chunk noise must have shape "
            f"({n_steps}, {n}, 6); got {noise.shape}"
        )
    if any(offset < 1 or offset > n_steps for offset in save_offsets):
        raise ValueError("save_offsets must be within the chunk")
    if tuple(sorted(set(save_offsets))) != save_offsets:
        raise ValueError("save_offsets must be sorted and unique")

    rdtype = y.real.dtype
    source, ctype = _typed_source(_CHUNK_SOURCE, rdtype, "chunk")
    kernel = compile_cached_kernel("kerr_3mode_cayley_chunk", ctype, source)
    params_device = [
        broadcast_param(params.get(name, 0.0), n, rdtype) for name in _PARAMETER_NAMES
    ]
    d_w = cp.asarray(noise, dtype=rdtype)
    offsets = cp.asarray(save_offsets or (0,), dtype=cp.int32)
    modes_device = cp.asarray(record_modes, dtype=cp.int32)
    n_saves = len(save_offsets)
    n_record_modes = len(record_modes)
    key = (n, n_saves, n_record_modes, y.dtype)
    final_state, saved_storage = get_lru_buffer(
        _CHUNK_BUFFER_CACHE,
        _CHUNK_BUFFER_KEYS,
        key,
        lambda: (
            cp.empty_like(y),
            cp.empty((n, max(1, n_saves), n_record_modes), dtype=y.dtype),
        ),
        max_entries=1,
    )
    threads = 64
    kernel(
        ((n + threads - 1) // threads,),
        (threads,),
        (
            y,
            d_w,
            *params_device,
            rdtype.type(dt),
            n_steps,
            n,
            offsets,
            n_saves,
            modes_device,
            n_record_modes,
            final_state,
            saved_storage,
        ),
    )
    _retain_launch(d_w, offsets, modes_device, *params_device)
    return final_state, saved_storage[:, :n_saves, :]


class Kerr3ModeCayleyCuPyKernel(ModelKernelPlugin):
    """CuPy fused-step provider for three-mode Kerr Cayley-Maruyama."""

    scheme = "cayley_maruyama"
    backend_name = "cupy"
    operations = frozenset({"step", "step_chunk"})

    def release_device_buffers(self) -> None:
        """Drop the chunk/step buffers and launch references of this kernel."""
        _release_cached_buffers()

    def step(
        self,
        y: Any,
        t: float,
        dt: float,
        params: dict[str, Any],
        noise: Any,
        backend: BackendBase,
    ) -> Any:
        del t
        return fused_step(y, dt, params, noise, backend)

    def step_chunk(
        self,
        y: Any,
        t: float,
        dt: float,
        params: dict[str, Any],
        noise: Any,
        backend: BackendBase,
        *,
        n_steps: int,
        save_offsets: tuple[int, ...],
        record_modes: tuple[int, ...],
    ) -> tuple[Any, Any]:
        del t
        return fused_step_chunk(
            y,
            dt,
            params,
            noise,
            backend,
            n_steps=n_steps,
            save_offsets=save_offsets,
            record_modes=record_modes,
        )
