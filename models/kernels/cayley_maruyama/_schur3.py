"""Private complex Schur-complement step for the three-mode Cayley solve.

The Cayley-Maruyama step of one three-mode model solves

    L_n y_{n+1} = (I + h M_n / 2) y_n + eta_n,        L_n = I - h M_n / 2,

for every mode.  Both models routed through this helper — ``kerr_full_3mode``
and ``collective_loss_kerr_3mode`` — have exactly one matrix element that moves
with the state: ``M[0,0]`` is affine in ``|a|^2`` while ``B`` (row 0, columns
1-2), ``C`` (column 0, rows 1-2) and the trailing block ``D`` (rows and columns
1-2) of ``L_n`` are constant over a chunk.  With ``z = y_{n+1} + y_n`` the
right-hand side is ``r = 2 y_n + eta_n`` (no matrix-vector product) and the
block system reduces to

    s = L[0][0] - rho,   rho = B D^{-1} C
    z_a = (r_a - w r_bc) / s,          w = B D^{-1}
    z_bc = D^{-1} r_bc - v z_a,        v = D^{-1} C
    y_{n+1} = z - y_n

with ``D^{-1}``, ``v``, ``w`` and ``rho`` prepared once per thread, before the
step loop of a chunk.  All three modes still advance every step; matrix
products carry no complex conjugation.

**Numerical guards.**  Two conditions decide whether the reduction may be used
at all; both compare the amplification of one rounding unit against
``eps**(1/4)`` (:data:`GUARD_LIMIT_RATIO`, ``2**-13`` for double, ``2**-5.75``
for float):

* the 2x2 block must satisfy ``|det D|^2 > limit^2 * (max|d_ij|^2)^2``, which
  bounds the amplification ``max|d|^2 / |det D|`` of the explicitly inverted
  ``D`` by ``1 / limit`` (:func:`prepare`);
* the Schur complement must satisfy ``|s|^2 > 2 * limit^2 * (|ell|^2 + |rho|^2)``
  (the factor 2 replaces ``|ell| + |rho|`` by the squared-magnitude bound), which
  bounds the amplification of forming ``s`` by ``1 / limit``.

The thresholds bound those two amplification factors (one order of the
rounding error of the reduced quantities, ``eps * (1 / limit) = eps**(3/4)``);
they are not a strict bound on the relative error of the inverse or of the
final state, which also depends on the conditioning of the full matrix.  The
accepted range is deliberately wide: over a wide sample of physical parameter
sets, step lengths and states both ratios sit more than three orders of
magnitude above the threshold, so the reduction is always the path taken there.

Beyond either condition the *same* equation is solved from the *same* state and
the *same* noise with partial pivoting on the full 3x3 matrix — never by
clipping the denominator or redrawing noise.  A matrix that is singular after
pivoting still divides by zero and yields the non-finite state the runtime
refuses before it publishes a product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["GUARD_LIMIT_RATIO", "SCHUR3_DEVICE_SOURCE", "SchurHook"]

#: ``eps**(1/4)`` per real dtype: the largest relative amplification of one
#: rounding unit a reduced quantity may carry (relative error below
#: ``eps**(3/4)``: 1.8e-12 for float64, 6.4e-6 for float32).
GUARD_LIMIT_RATIO: dict[str, float] = {
    "float64": float(np.finfo(np.float64).eps ** 0.25),
    "float32": float(np.finfo(np.float32).eps ** 0.25),
}

#: The device source keeps ``$T$``, ``$CT$`` and ``$S$`` open: the provider's
#: ``_typed_source`` resolves the precision and the per-operation suffix, so the
#: step and the chunk kernel of one provider never share a compiled symbol.
SCHUR3_DEVICE_SOURCE = r"""
// ---------------------------------------------------------------------------
// Private Schur-complement step of the three-mode Cayley equation.
// L = [[ell, B], [C, D]] with ell = ell0 + lin * (|a|^2 - 1).  See the Python module
// docstring for the reduction and for the two guards.
// ---------------------------------------------------------------------------
static __device__ __forceinline__ $T$ s3_abssq_$S$($CT$ v) {
    return v.x * v.x + v.y * v.y;
}

static __device__ __forceinline__ $CT$ s3_make_$S$($T$ x, $T$ y) {
    $CT$ z; z.x = x; z.y = y; return z;
}

static __device__ __forceinline__ $CT$ s3_add_$S$($CT$ a, $CT$ b) {
    return s3_make_$S$(a.x + b.x, a.y + b.y);
}

static __device__ __forceinline__ $CT$ s3_sub_$S$($CT$ a, $CT$ b) {
    return s3_make_$S$(a.x - b.x, a.y - b.y);
}

static __device__ __forceinline__ $CT$ s3_mul_$S$($CT$ a, $CT$ b) {
    return s3_make_$S$(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static __device__ __forceinline__ $CT$ s3_scale_$S$($CT$ a, $T$ s) {
    return s3_make_$S$(a.x * s, a.y * s);
}

static __device__ __forceinline__ $CT$ s3_neg_$S$($CT$ a) {
    return s3_make_$S$(-a.x, -a.y);
}

static __device__ __forceinline__ $CT$ s3_div_$S$($CT$ a, $CT$ b) {
    $T$ den = b.x * b.x + b.y * b.y;
    return s3_make_$S$(
        (a.x * b.x + a.y * b.y) / den,
        (a.y * b.x - a.x * b.y) / den
    );
}

struct s3_constants_$S$ {
    $CT$ ell0;
    $CT$ lin;
    $CT$ b0;
    $CT$ b1;
    $CT$ c0;
    $CT$ c1;
    $CT$ d00;
    $CT$ d01;
    $CT$ d10;
    $CT$ d11;
    $CT$ v0;
    $CT$ v1;
    $CT$ w0;
    $CT$ w1;
    $CT$ rho;
    $CT$ i00;
    $CT$ i01;
    $CT$ i10;
    $CT$ i11;
    int mode;
};

//: Guard ratio eps**(1/4) of the compiled precision: 2**-13 for double,
//: 2**-5.75 for float (GUARD_LIMIT_RATIO of the Python module).
static __device__ __forceinline__ $T$ s3_limit_$S$() {
    return (sizeof($T$) == 8)
        ? ($T$)1.220703125e-04
        : ($T$)0.018581361171917516;
}

// Factor D, v = D^-1 C, w = B D^-1 and rho = B v once per thread.
static __device__ __forceinline__ void s3_prepare_$S$(s3_constants_$S$* k) {
    $T$ dmax = max(
        max(s3_abssq_$S$(k->d00), s3_abssq_$S$(k->d01)),
        max(s3_abssq_$S$(k->d10), s3_abssq_$S$(k->d11))
    );
    $CT$ det = s3_sub_$S$(
        s3_mul_$S$(k->d00, k->d11), s3_mul_$S$(k->d01, k->d10)
    );
    $T$ det2 = s3_abssq_$S$(det);
    $T$ limit = s3_limit_$S$();
    k->mode = (det2 > limit * limit * dmax * dmax) ? 1 : 0;
    if (k->mode == 0) {
        $CT$ zero = s3_make_$S$(($T$)0.0, ($T$)0.0);
        k->v0 = zero; k->v1 = zero;
        k->w0 = zero; k->w1 = zero;
        k->rho = zero;
        k->i00 = zero; k->i01 = zero; k->i10 = zero; k->i11 = zero;
        return;
    }
    $CT$ inv = s3_div_$S$(s3_make_$S$(($T$)1.0, ($T$)0.0), det);
    k->i00 = s3_mul_$S$(k->d11, inv);
    k->i01 = s3_neg_$S$(s3_mul_$S$(k->d01, inv));
    k->i10 = s3_neg_$S$(s3_mul_$S$(k->d10, inv));
    k->i11 = s3_mul_$S$(k->d00, inv);
    k->v0 = s3_add_$S$(
        s3_mul_$S$(k->i00, k->c0), s3_mul_$S$(k->i01, k->c1)
    );
    k->v1 = s3_add_$S$(
        s3_mul_$S$(k->i10, k->c0), s3_mul_$S$(k->i11, k->c1)
    );
    k->w0 = s3_add_$S$(
        s3_mul_$S$(k->b0, k->i00), s3_mul_$S$(k->b1, k->i10)
    );
    k->w1 = s3_add_$S$(
        s3_mul_$S$(k->b0, k->i01), s3_mul_$S$(k->b1, k->i11)
    );
    k->rho = s3_add_$S$(
        s3_mul_$S$(k->b0, k->v0), s3_mul_$S$(k->b1, k->v1)
    );
}

// Gauss-Jordan with partial pivoting on the full 3x3 equation: the fallback
// used whenever the reduced quantities lose more than the guard allows.
static __device__ __forceinline__ void s3_pivoted_$S$(
    const s3_constants_$S$* k,
    $CT$ ell,
    $CT$ r0,
    $CT$ r1,
    $CT$ r2,
    $CT$* z0,
    $CT$* z1,
    $CT$* z2
) {
    $CT$ a[3][3];
    $CT$ b[3];
    a[0][0] = ell; a[0][1] = k->b0; a[0][2] = k->b1;
    a[1][0] = k->c0; a[1][1] = k->d00; a[1][2] = k->d01;
    a[2][0] = k->c1; a[2][1] = k->d10; a[2][2] = k->d11;
    b[0] = r0; b[1] = r1; b[2] = r2;
    #pragma unroll
    for (int pivot = 0; pivot < 3; ++pivot) {
        int best_row = pivot;
        $T$ best = s3_abssq_$S$(a[pivot][pivot]);
        #pragma unroll
        for (int row = pivot + 1; row < 3; ++row) {
            $T$ candidate = s3_abssq_$S$(a[row][pivot]);
            if (candidate > best) {
                best = candidate;
                best_row = row;
            }
        }
        if (best_row != pivot) {
            #pragma unroll
            for (int column = pivot; column < 3; ++column) {
                $CT$ temporary = a[pivot][column];
                a[pivot][column] = a[best_row][column];
                a[best_row][column] = temporary;
            }
            $CT$ temporary = b[pivot];
            b[pivot] = b[best_row];
            b[best_row] = temporary;
        }
        $CT$ divisor = a[pivot][pivot];
        #pragma unroll
        for (int column = pivot; column < 3; ++column) {
            a[pivot][column] = s3_div_$S$(a[pivot][column], divisor);
        }
        b[pivot] = s3_div_$S$(b[pivot], divisor);
        #pragma unroll
        for (int row = 0; row < 3; ++row) {
            if (row == pivot) continue;
            $CT$ factor = a[row][pivot];
            #pragma unroll
            for (int column = pivot; column < 3; ++column) {
                a[row][column] = s3_sub_$S$(
                    a[row][column], s3_mul_$S$(factor, a[pivot][column])
                );
            }
            b[row] = s3_sub_$S$(b[row], s3_mul_$S$(factor, b[pivot]));
        }
    }
    *z0 = b[0];
    *z1 = b[1];
    *z2 = b[2];
}

// One Cayley step: z = L^-1 r from the prepared constants, y+ = z - y.
static __device__ __forceinline__ void s3_solve_$S$(
    const s3_constants_$S$* k,
    $T$ amplitude,
    $CT$ r0,
    $CT$ r1,
    $CT$ r2,
    $CT$ y0,
    $CT$ y1,
    $CT$ y2,
    $CT$* out0,
    $CT$* out1,
    $CT$* out2
) {
    $CT$ ell = s3_add_$S$(
        k->ell0, s3_scale_$S$(k->lin, amplitude - ($T$)1.0)
    );
    $CT$ s = s3_sub_$S$(ell, k->rho);
    $T$ limit = s3_limit_$S$();
    $T$ scale2 = s3_abssq_$S$(ell) + s3_abssq_$S$(k->rho);
    if (k->mode != 0 && s3_abssq_$S$(s) > ($T$)2.0 * limit * limit * scale2) {
        $CT$ za = s3_div_$S$(
            s3_sub_$S$(
                r0, s3_add_$S$(
                    s3_mul_$S$(k->w0, r1), s3_mul_$S$(k->w1, r2)
                )
            ),
            s
        );
        $CT$ zb = s3_sub_$S$(
            s3_add_$S$(
                s3_mul_$S$(k->i00, r1), s3_mul_$S$(k->i01, r2)
            ),
            s3_mul_$S$(k->v0, za)
        );
        $CT$ zc = s3_sub_$S$(
            s3_add_$S$(
                s3_mul_$S$(k->i10, r1), s3_mul_$S$(k->i11, r2)
            ),
            s3_mul_$S$(k->v1, za)
        );
        *out0 = s3_sub_$S$(za, y0);
        *out1 = s3_sub_$S$(zb, y1);
        *out2 = s3_sub_$S$(zc, y2);
        return;
    }
    $CT$ z0;
    $CT$ z1;
    $CT$ z2;
    s3_pivoted_$S$(k, ell, r0, r1, r2, &z0, &z1, &z2);
    *out0 = s3_sub_$S$(z0, y0);
    *out1 = s3_sub_$S$(z1, y1);
    *out2 = s3_sub_$S$(z2, y2);
}
"""

@dataclass(frozen=True)
class SchurHook:
    """Private replacement point of the qpsgen Cayley template.

    ``helpers`` is inserted at device scope before ``advance_qpsgen_$S$``,
    ``advance_parameters`` / ``advance_arguments`` extend the signature and
    every call site, ``advance_body`` replaces the generated body (the formal
    parameter values are named ``p0..pN`` and the step length ``dt``), and
    ``setup`` is emitted once per thread in both kernel entry points with
    ``$PARAMETER_VALUES$`` and ``$FACTOR_ROW$`` still open.
    """

    helpers: str
    setup: str
    advance_parameters: str
    advance_arguments: str
    advance_body: str
