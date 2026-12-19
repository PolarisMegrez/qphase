"""CuPy Cayley-Maruyama provider for the fully connected three-mode Kerr model.

This provider is the only holder of the Schur-complement path of the full
three-mode Kerr model: the plain :mod:`models.kernels.cayley_maruyama.kerr_3mode`
provider (and the Euler provider of both models) is unchanged and keeps its own
source.

Physics — identical to ``KerrFull3ModeModel.drift_matrix`` and ``.diffusion``
(``M`` is the drift matrix, ``L = I - h M / 2``, ``eta`` the noise increment)::

    M[0,0] = -gamma_a/2 - i (omega_a + 2 chi (|a|^2 - 1))    <- the only moving entry
    M[0,1] = M[1,0] = -i g_ab,  M[0,2] = M[2,0] = -i g_ac
    M[1,1] = -gamma_b/2 - i omega_b
    M[2,2] = +gamma_c/2 - i omega_c
    M[1,2] = M[2,1] = -i g_bc
    eta_m = sqrt(gamma_m / 4) (dW_m + i dW_{m+3}),  m = a, b, c

so ``L[0,0]`` is affine in ``|a|^2`` and every other entry is constant.  The
step itself is the shared private reduction of
:mod:`models.kernels.cayley_maruyama._schur3`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qphase.backend.base import BackendBase

from models.kernels.base import ModelKernelPlugin
from models.kernels.cupy_utils import (
    CHUNK_NOISE_LOGICAL_GROUP_BLOCK,
    broadcast_param,
    compile_cached_kernel,
    get_lru_buffer,
    require_kernel_buffer,
    require_kernel_noise,
    require_kernel_state,
    resolve_chunk_noise,
)
from models.kernels.cupy_utils import (
    synchronize_current_stream as _synchronize_current_stream,
)

from ._schur3 import SCHUR3_DEVICE_SOURCE

_DEVICE_SOURCE = r"""
struct kerr_full3_constants_$S$ {
    s3_constants_$S$ schur;
    $T$ sigma_a;
    $T$ sigma_b;
    $T$ sigma_c;
};

// L = I - h M / 2 from the model parameters, once per thread.
static __device__ __forceinline__ void kerr_full3_setup_$S$(
    kerr_full3_constants_$S$* constants,
    $T$ omega_a,
    $T$ omega_b,
    $T$ omega_c,
    $T$ chi,
    $T$ gamma_a,
    $T$ gamma_b,
    $T$ gamma_c,
    $T$ g_ab,
    $T$ g_ac,
    $T$ g_bc,
    $T$ dt
) {
    $T$ half_dt = ($T$)0.5 * dt;
    s3_constants_$S$* k = &constants->schur;
    // L[0,0] = 1 + h gamma_a/4 + i (h/2) (omega_a + 2 chi (|a|^2 - 1)):
    // the frequency shift keeps the shape of the model expression, so a
    // large chi never cancels a small omega_a out of the constant part.
    k->ell0 = s3_make_$S$(
        ($T$)1.0 + half_dt * gamma_a / ($T$)2.0, half_dt * omega_a
    );
    k->lin = s3_make_$S$(($T$)0.0, half_dt * ($T$)2.0 * chi);
    k->b0 = s3_make_$S$(($T$)0.0, half_dt * g_ab);
    k->b1 = s3_make_$S$(($T$)0.0, half_dt * g_ac);
    k->c0 = k->b0;
    k->c1 = k->b1;
    k->d00 = s3_make_$S$(
        ($T$)1.0 + half_dt * gamma_b / ($T$)2.0, half_dt * omega_b
    );
    k->d01 = s3_make_$S$(($T$)0.0, half_dt * g_bc);
    k->d10 = k->d01;
    k->d11 = s3_make_$S$(
        ($T$)1.0 - half_dt * gamma_c / ($T$)2.0, half_dt * omega_c
    );
    s3_prepare_$S$(k);
    constants->sigma_a = sqrt(gamma_a / ($T$)4.0);
    constants->sigma_b = sqrt(gamma_b / ($T$)4.0);
    constants->sigma_c = sqrt(gamma_c / ($T$)4.0);
}

static __device__ __forceinline__ void kerr_full3_advance_$S$(
    $CT$* alpha,
    $CT$* beta,
    $CT$* gamma,
    const $T$* noise,
    const kerr_full3_constants_$S$* constants
) {
    $CT$ a = *alpha;
    $CT$ b = *beta;
    $CT$ c = *gamma;
    $CT$ eta_a = s3_make_$S$(
        constants->sigma_a * noise[0], constants->sigma_a * noise[3]
    );
    $CT$ eta_b = s3_make_$S$(
        constants->sigma_b * noise[1], constants->sigma_b * noise[4]
    );
    $CT$ eta_c = s3_make_$S$(
        constants->sigma_c * noise[2], constants->sigma_c * noise[5]
    );
    $T$ amplitude = a.x * a.x + a.y * a.y;
    $CT$ r0 = s3_make_$S$(
        ($T$)2.0 * a.x + eta_a.x, ($T$)2.0 * a.y + eta_a.y
    );
    $CT$ r1 = s3_make_$S$(
        ($T$)2.0 * b.x + eta_b.x, ($T$)2.0 * b.y + eta_b.y
    );
    $CT$ r2 = s3_make_$S$(
        ($T$)2.0 * c.x + eta_c.x, ($T$)2.0 * c.y + eta_c.y
    );
    $CT$ next_a;
    $CT$ next_b;
    $CT$ next_c;
    s3_solve_$S$(
        &constants->schur, amplitude, r0, r1, r2, a, b, c,
        &next_a, &next_b, &next_c
    );
    *alpha = next_a;
    *beta = next_b;
    *gamma = next_c;
}
"""

_STEP_SOURCE = (
    _DEVICE_SOURCE
    + r"""
extern "C" __global__
void __kerr_full_3mode_cayley_step_func__(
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
    kerr_full3_constants_$S$ constants;
    kerr_full3_setup_$S$(
        &constants,
        ($T$)omega_a[i], ($T$)omega_b[i], ($T$)omega_c[i], ($T$)chi[i],
        ($T$)gamma_a[i], ($T$)gamma_b[i], ($T$)gamma_c[i],
        ($T$)g_ab[i], ($T$)g_ac[i], ($T$)g_bc[i], dt
    );
    kerr_full3_advance_$S$(
        &alpha, &beta, &gamma, &dW[i * 6], &constants
    );
    dy[i * 3 + 0] = s3_sub_$S$(alpha, old_alpha);
    dy[i * 3 + 1] = s3_sub_$S$(beta, old_beta);
    dy[i * 3 + 2] = s3_sub_$S$(gamma, old_gamma);
}
"""
)

_CHUNK_SOURCE = (
    _DEVICE_SOURCE
    + r"""
extern "C" __global__
void __kerr_full_3mode_cayley_chunk_func__(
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
    $T$ noise_scale,
    int noise_layout,
    int rows_per_point,
    int group_size,
    int groups_per_point,
    int tail_group_rows,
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
    // Constants of this row (one scan point) prepared once, before the loop.
    kerr_full3_constants_$S$ constants;
    kerr_full3_setup_$S$(
        &constants,
        ($T$)omega_a[i], ($T$)omega_b[i], ($T$)omega_c[i], ($T$)chi[i],
        ($T$)gamma_a[i], ($T$)gamma_b[i], ($T$)gamma_c[i],
        ($T$)g_ab[i], ($T$)g_ac[i], ($T$)g_bc[i], dt
    );
    int save_cursor = 0;
    // Addressing of this row's deviates, resolved once per thread.
    // Layout 0 keeps the historical (step, row, component) block; layout 1
    // reads the logical-group blocks: row i belongs to one scan point, one
    // group of that point and one row inside that group, whose block starts at
    // (i - row_in_group) * n_steps blocks and whose step stride is the group's
    // real row count (a short tail group is never padded).
    long long block_base = 0;
    int group_rows = n;
    int row_in_group = i;
    if (noise_layout == 1) {
        int point = i / rows_per_point;
        int row = i - point * rows_per_point;
        int local = row / group_size;
        row_in_group = row - local * group_size;
        group_rows = (local == groups_per_point - 1) ? tail_group_rows : group_size;
        block_base = (long long)(i - row_in_group) * (long long)n_steps;
    }

    for (int step = 0; step < n_steps; ++step) {
        long long noise_base = (
            noise_layout == 1
            ? (block_base + (long long)step * group_rows + row_in_group) * 6
            : ((long long)step * n + i) * 6
        );
        $T$ dW_row[6];
        for (int component = 0; component < 6; ++component) {
            dW_row[component] = dW[noise_base + component] * noise_scale;
        }
        kerr_full3_advance_$S$(
            &alpha, &beta, &gamma, dW_row, &constants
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

#: Noise conventions this provider's fused chunk entry implements.
_CHUNK_NOISE_LAYOUT = CHUNK_NOISE_LOGICAL_GROUP_BLOCK
_CHUNK_NOISE_SCALE = True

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
    full = SCHUR3_DEVICE_SOURCE + source
    if dtype == np.float32:
        typed = full.replace("$S$", f"f32_{operation}")
        typed = typed.replace("$T$", "float").replace("$CT$", "float2")
        return typed, "complex<float>"
    typed = full.replace("$S$", f"f64_{operation}")
    typed = typed.replace("$T$", "double").replace("$CT$", "double2")
    return typed, "complex<double>"


class KerrFull3ModeCayleyCuPyKernel(ModelKernelPlugin):
    """CuPy fused-step provider for the fully connected three-mode Kerr model."""

    scheme = "cayley_maruyama"
    backend_name = "cupy"
    operations = frozenset({"step", "step_chunk"})
    chunk_noise_layout = _CHUNK_NOISE_LAYOUT
    chunk_noise_scale = _CHUNK_NOISE_SCALE

    def __init__(self) -> None:
        self._step_buffers: dict[tuple[int, Any], Any] = {}
        self._step_buffer_keys: list[tuple[int, Any]] = []
        self._chunk_buffers: dict[tuple[int, int, int, Any], tuple[Any, Any]] = {}
        self._chunk_buffer_keys: list[tuple[int, int, int, Any]] = []
        self._launch_references: list[tuple[Any, ...]] = []
        super().__init__()

    def release_device_buffers(self) -> None:
        """Drop the per-shape step/chunk buffers and launch references."""
        _synchronize_current_stream(
            device_active=bool(
                self._step_buffers or self._chunk_buffers or self._launch_references
            )
        )
        self._step_buffers.clear()
        self._step_buffer_keys.clear()
        self._chunk_buffers.clear()
        self._chunk_buffer_keys.clear()
        self._launch_references.clear()

    def _retain_launch(self, *values: Any) -> None:
        self._launch_references.append(values)
        if len(self._launch_references) > 4:
            self._launch_references.pop(0)

    def _parameters(
        self, params: dict[str, Any], n: int, rdtype: Any, label: str
    ) -> list[Any]:
        """Return the ten per-row parameter vectors the kernel reads."""
        return [
            require_kernel_buffer(
                broadcast_param(params.get(name, 0.0), n, rdtype),
                label=f"{label} parameter {name!r}",
                dtype=rdtype,
                shape=(n,),
            )
            for name in _PARAMETER_NAMES
        ]

    def step(
        self,
        y: Any,
        t: float,
        dt: float,
        params: dict[str, Any],
        noise: Any,
        backend: BackendBase,
    ) -> Any:
        """Return one fused Schur Cayley-Maruyama increment on CuPy."""
        del t, backend
        import cupy as cp

        label = "KerrFull3 Cayley step"
        n, rdtype = require_kernel_state(y, label=label, n_modes=3)
        d_w = require_kernel_noise(
            noise, label=f"{label} noise", shape=(n, 6), rdtype=rdtype
        )
        params_device = self._parameters(params, n, rdtype, label)
        dy = require_kernel_buffer(
            get_lru_buffer(
                self._step_buffers,
                self._step_buffer_keys,
                (n, y.dtype),
                lambda: cp.empty_like(y),
            ),
            label=f"{label} output",
            dtype=y.dtype,
            shape=(n, 3),
        )
        source, ctype = _typed_source(_STEP_SOURCE, rdtype, "step")
        kernel = compile_cached_kernel("kerr_full_3mode_cayley_step", ctype, source)
        threads = 64
        kernel(
            ((n + threads - 1) // threads,),
            (threads,),
            (y, d_w, *params_device, rdtype.type(dt), n, dy),
        )
        self._retain_launch(d_w, *params_device)
        return dy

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
        noise_layout: Any | None = None,
    ) -> tuple[Any, Any]:
        """Advance a fixed full-Kerr three-mode chunk; see the scheme contract."""
        del t, backend
        import cupy as cp

        label = "KerrFull3 Cayley chunk"
        n, rdtype = require_kernel_state(y, label=label, n_modes=3)
        if not record_modes or len(set(record_modes)) != len(record_modes):
            raise ValueError("record_modes must be non-empty and unique")
        if any(mode not in (0, 1, 2) for mode in record_modes):
            raise ValueError(
                "KerrFull3 chunk record_modes must contain only 0, 1, or 2"
            )
        layout_code, addressing, scale = resolve_chunk_noise(
            noise,
            label=label,
            n_steps=n_steps,
            n_rows=n,
            noise_dim=6,
            noise_layout=noise_layout,
        )
        if any(offset < 1 or offset > n_steps for offset in save_offsets):
            raise ValueError("save_offsets must be within the chunk")
        if tuple(sorted(set(save_offsets))) != save_offsets:
            raise ValueError("save_offsets must be sorted and unique")

        d_w = require_kernel_noise(
            noise,
            label=f"{label} noise",
            shape=tuple(noise.shape),
            rdtype=rdtype,
        )
        params_device = self._parameters(params, n, rdtype, label)
        offsets = require_kernel_buffer(
            cp.asarray(save_offsets or (0,), dtype=cp.int32),
            label=f"{label} save offsets",
            dtype=cp.int32,
            shape=(max(1, len(save_offsets)),),
        )
        modes_device = require_kernel_buffer(
            cp.asarray(record_modes, dtype=cp.int32),
            label=f"{label} record modes",
            dtype=cp.int32,
            shape=(len(record_modes),),
        )
        n_saves = len(save_offsets)
        n_record_modes = len(record_modes)
        key = (n, n_saves, n_record_modes, y.dtype)
        final_state, saved_storage = get_lru_buffer(
            self._chunk_buffers,
            self._chunk_buffer_keys,
            key,
            lambda: (
                cp.empty_like(y),
                cp.empty((n, max(1, n_saves), n_record_modes), dtype=y.dtype),
            ),
            max_entries=1,
        )
        require_kernel_buffer(
            final_state,
            label=f"{label} final state",
            dtype=y.dtype,
            shape=(n, 3),
        )
        require_kernel_buffer(
            saved_storage,
            label=f"{label} saved states",
            dtype=y.dtype,
            shape=(n, max(1, n_saves), n_record_modes),
        )
        source, ctype = _typed_source(_CHUNK_SOURCE, rdtype, "chunk")
        kernel = compile_cached_kernel("kerr_full_3mode_cayley_chunk", ctype, source)
        threads = 64
        kernel(
            ((n + threads - 1) // threads,),
            (threads,),
            (
                y,
                d_w,
                *params_device,
                rdtype.type(dt),
                rdtype.type(scale),
                layout_code,
                *addressing,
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
        self._retain_launch(d_w, offsets, modes_device, *params_device)
        return final_state, saved_storage[:, :n_saves, :]
