"""qpsgen-generated Cayley-Maruyama kernel for the collective-loss trimer.

The physics stays generated from qpsgen: the drift matrix ``M = -i H`` of the
model's own ``cam_qpsgen_dynamics`` keeps its expressions, its model
fingerprint and the ``diffusion_factor`` the model assembles.  Only the
per-step linear solve is replaced, through the private replacement point of
:class:`~models.kernels.cayley_maruyama.qpsgen.QPSGenCayleyCuPyKernel`: this
model's ``M`` has one moving entry (``M[0,0]``, affine in ``|a|^2``) and eight
constant ones — including the dissipative ``b-c`` couplings
``-(kappa_bright - kappa_dark)/4`` — so the Schur reduction of
:mod:`models.kernels.cayley_maruyama._schur3` applies with the same pump
``pump_a/2``, the same bright/dark channels, the same complex diffusion factor
and the same ``1/sqrt(2)`` noise convention.
"""

from __future__ import annotations

from typing import Any

from ._schur3 import SCHUR3_DEVICE_SOURCE, SchurHook
from .qpsgen import (
    QPSGenCayleyCuPyKernel,
    _cuda_expression,
    _qpsgen_symbolic_dynamics,
)

__all__ = ["CollectiveLossKerr3ModeCayleyCuPyKernel"]

#: The reduction is written for the three-mode partition ``a | (b, c)``.
_MODE_COUNT = 3


def _complex_pair(expression: Any) -> str:
    import sympy as sp

    value = sp.expand_complex(expression)
    real = _cuda_expression(sp.re(value))
    imag = _cuda_expression(sp.im(value))
    return f"({real}, {imag})"


def _constant_blocks(drift: Any, coordinates: tuple[Any, ...]) -> tuple[Any, Any, dict]:
    """Split the generated ``M`` into the moving ``M[0,0]`` and the constants.

    Returns ``(base, slope, constant)``: ``M[0,0] = base + slope (|a|^2 - 1)``
    with both parts free of the state, and ``constant[(row, column)]`` for the eight
    remaining entries.  A model whose generated matrix does not have this shape
    is refused here instead of being reduced wrongly.
    """
    import sympy as sp

    state = set(coordinates)
    amplitude = coordinates[0]
    base = sp.Integer(0)
    slope = sp.Integer(0)
    constant: dict[tuple[int, int], Any] = {}
    for row in range(_MODE_COUNT):
        for column in range(_MODE_COUNT):
            value = sp.expand_complex(drift[row, column])
            if (row, column) == (0, 0):
                base = value.subs(amplitude, 1)
                slope = sp.expand(value.diff(amplitude))
                if base.free_symbols & state or slope.free_symbols & state:
                    raise ValueError(
                        "the Schur path needs M[0,0] affine in |a|^2 with "
                        "state-free coefficients"
                    )
                if sp.expand(value - (base + slope * (amplitude - 1))) != 0:
                    raise ValueError(
                        "the Schur path needs M[0,0] to be affine in |a|^2"
                    )
                continue
            if value.free_symbols & state:
                raise ValueError(
                    "the Schur path needs every constant block entry of M to "
                    f"be state independent; entry ({row}, {column}) is not"
                )
            constant[(row, column)] = value
    return base, slope, constant


def _schur_hook(model: Any) -> SchurHook:
    """Build the hook of this model from its qpsgen drift matrix."""
    import sympy as sp

    if int(model.n_modes) != _MODE_COUNT:
        raise ValueError("the Schur path is written for three modes")
    drift, coordinates, parameters, _ = _qpsgen_symbolic_dynamics(model)
    base, slope, constant = _constant_blocks(drift, coordinates)
    half_dt = sp.Symbol("half_dt", real=True)
    one = sp.Integer(1)
    entries = {
        "ell0": one - half_dt * base,
        "lin": -half_dt * slope,
        "b0": -half_dt * constant[(0, 1)],
        "b1": -half_dt * constant[(0, 2)],
        "c0": -half_dt * constant[(1, 0)],
        "c1": -half_dt * constant[(2, 0)],
        "d00": one - half_dt * constant[(1, 1)],
        "d01": -half_dt * constant[(1, 2)],
        "d10": -half_dt * constant[(2, 1)],
        "d11": one - half_dt * constant[(2, 2)],
    }
    assignments = "\n".join(
        f"    k->{name} = s3_make_$S${_complex_pair(expression)};"
        for name, expression in entries.items()
    )
    parameters_source = "".join(
        f"    $T$ p{index},\n" for index in range(len(parameters))
    )
    setup_function = f"""
static __device__ __forceinline__ void qps_schur_setup_$S$(
    s3_constants_$S$* k,
{parameters_source}    $T$ dt
) {{
    $T$ half_dt = ($T$)0.5 * dt;
{assignments}
    s3_prepare_$S$(k);
}}
"""
    helpers = SCHUR3_DEVICE_SOURCE.rstrip() + "\n" + setup_function
    setup = """    s3_constants_$S$ qps_consts;
    qps_schur_setup_$S$(
        &qps_consts,
$PARAMETER_VALUES$        dt
    );
"""
    advance_body = """    $CT$ y0 = state[0];
    $CT$ y1 = state[1];
    $CT$ y2 = state[2];
    $T$ amplitude = y0.x * y0.x + y0.y * y0.y;
    $T$ inv_sqrt_two = ($T$)1.0 / sqrt(($T$)2.0);
    $CT$ n0 = s3_make_$S$(
        noise[0] * inv_sqrt_two, noise[3] * inv_sqrt_two
    );
    $CT$ n1 = s3_make_$S$(
        noise[1] * inv_sqrt_two, noise[4] * inv_sqrt_two
    );
    $CT$ n2 = s3_make_$S$(
        noise[2] * inv_sqrt_two, noise[5] * inv_sqrt_two
    );
    $CT$ eta0 = s3_add_$S$(
        s3_add_$S$(
            s3_mul_$S$(diffusion_factor[0], n0),
            s3_mul_$S$(diffusion_factor[1], n1)
        ),
        s3_mul_$S$(diffusion_factor[2], n2)
    );
    $CT$ eta1 = s3_add_$S$(
        s3_add_$S$(
            s3_mul_$S$(diffusion_factor[3], n0),
            s3_mul_$S$(diffusion_factor[4], n1)
        ),
        s3_mul_$S$(diffusion_factor[5], n2)
    );
    $CT$ eta2 = s3_add_$S$(
        s3_add_$S$(
            s3_mul_$S$(diffusion_factor[6], n0),
            s3_mul_$S$(diffusion_factor[7], n1)
        ),
        s3_mul_$S$(diffusion_factor[8], n2)
    );
    $CT$ r0 = s3_make_$S$(
        ($T$)2.0 * y0.x + eta0.x, ($T$)2.0 * y0.y + eta0.y
    );
    $CT$ r1 = s3_make_$S$(
        ($T$)2.0 * y1.x + eta1.x, ($T$)2.0 * y1.y + eta1.y
    );
    $CT$ r2 = s3_make_$S$(
        ($T$)2.0 * y2.x + eta2.x, ($T$)2.0 * y2.y + eta2.y
    );
    $CT$ z0;
    $CT$ z1;
    $CT$ z2;
    s3_solve_$S$(
        qps_consts, amplitude, r0, r1, r2, y0, y1, y2, &z0, &z1, &z2
    );
    state[0] = z0;
    state[1] = z1;
    state[2] = z2;"""
    return SchurHook(
        helpers=helpers,
        setup=setup,
        advance_parameters=",\n    const s3_constants_$S$* qps_consts",
        advance_arguments=",\n            &qps_consts",
        advance_body=advance_body,
    )


class CollectiveLossKerr3ModeCayleyCuPyKernel(QPSGenCayleyCuPyKernel):
    """CuPy fused provider generated from the collective-loss qpsgen model."""

    kernel_slug = "collective_loss_kerr_3mode"
    mode_count = 3

    def _schur_hook(self) -> SchurHook:
        return _schur_hook(self._model)
