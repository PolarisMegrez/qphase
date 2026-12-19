"""Kerr trimer with correlated bright/dark loss channels."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any, ClassVar

from pydantic import Field
from qphase.backend.xputil import get_xp

from .base import ModelConfig, QPSGenBackedSDEModel
from .kernels.base import ModelKernelPlugin
from .kernels.cayley_maruyama import CollectiveLossKerr3ModeCayleyCuPyKernel


class CollectiveLossKerr3ModeConfig(ModelConfig):
    """Configuration generated from the collective-loss master equation."""

    omega_a: Any = Field(json_schema_extra={"scanable": True})
    omega_b: Any = Field(json_schema_extra={"scanable": True})
    omega_c: Any = Field(json_schema_extra={"scanable": True})
    chi: Any = Field(json_schema_extra={"scanable": True})
    g_ab: Any = Field(json_schema_extra={"scanable": True})
    g_ac: Any = Field(json_schema_extra={"scanable": True})
    g_bc: Any = Field(json_schema_extra={"scanable": True})
    pump_a: Any = Field(json_schema_extra={"scanable": True})
    kappa_bright: Any = Field(json_schema_extra={"scanable": True})
    kappa_dark: Any = Field(json_schema_extra={"scanable": True})


class CollectiveLossKerr3ModeModel(QPSGenBackedSDEModel):
    """Pumped Kerr mode coupled to collectively damped bright/dark modes."""

    name: ClassVar[str] = "collective_loss_kerr_3mode"
    description: ClassVar[str] = "Three-mode Kerr oscillator with collective loss"
    config_schema: ClassVar[type[CollectiveLossKerr3ModeConfig]] = (
        CollectiveLossKerr3ModeConfig
    )
    mode_count: ClassVar[int] = 3
    steady_state_capacity: ClassVar[int] = 16
    #: Numerical implementation of the fused Cayley-Maruyama entry.  Bump it
    #: whenever the external kernel behaviour of this model changes: the
    #: checkpoint identity of the model is the sha256 of this file, so a new
    #: value (and the edit that carries it) invalidates old snapshots instead
    #: of letting them resume into another numerical path.
    numerical_implementation_version: ClassVar[str] = "cayley-schur3-v2"

    def kernel_plugins(self) -> Iterable[ModelKernelPlugin]:
        return (CollectiveLossKerr3ModeCayleyCuPyKernel(self),)

    def cam_bogoliubov_interaction(self, state: Any, params: dict[str, Any]) -> Any:
        """Return the gauge-fixed Kerr interaction block for Nambu linearization."""
        xp = get_xp(state)
        state = xp.asarray(state)
        interaction = xp.zeros_like(state, dtype=complex)
        interaction[..., 0, 0] = (
            2.0 * self.parameter(params, "chi", xp) * state[..., 0, 0]
        )
        return interaction

    @classmethod
    @lru_cache(maxsize=1)
    def cam_qpsgen_dynamics(cls) -> Any:
        """Derive Wigner CAM and Langevin dynamics from one master equation."""
        import sympy as sp
        from qpsgen import (
            LindbladChannel,
            MasterEquation,
            boson_modes,
            derive_kramers_moyal,
        )

        a, b, c = boson_modes("a", "b", "c")
        parameters = sp.symbols(
            "omega_a omega_b omega_c chi g_ab g_ac g_bc pump_a kappa_bright kappa_dark",
            real=True,
        )
        (
            omega_a,
            omega_b,
            omega_c,
            chi,
            coupling_ab,
            coupling_ac,
            coupling_bc,
            pump_a,
            kappa_bright,
            kappa_dark,
        ) = parameters
        bright = (b + c) * (1 / sp.sqrt(2))
        dark = (b - c) * (1 / sp.sqrt(2))
        master = MasterEquation(
            modes=(a, b, c),
            hamiltonian=(
                omega_a * a.dag * a
                + omega_b * b.dag * b
                + omega_c * c.dag * c
                + chi * a.dag**2 * a**2
                + coupling_ab * (a.dag * b + a * b.dag)
                + coupling_ac * (a.dag * c + a * c.dag)
                + coupling_bc * (b.dag * c + b * c.dag)
            ),
            channels=(
                LindbladChannel(a.dag, pump_a),
                LindbladChannel(bright, kappa_bright),
                LindbladChannel(dark, kappa_dark),
            ),
        )
        return (
            derive_kramers_moyal(master, "wigner")
            .truncate(2)
            .to_langevin()
            .to_second_moment_dynamics(
                parameters=parameters,
                parameter_domains={
                    omega_a: "real",
                    omega_b: "real",
                    omega_c: "real",
                    chi: "nonnegative",
                    coupling_ab: "nonnegative",
                    coupling_ac: "real",
                    coupling_bc: "real",
                    pump_a: "nonnegative",
                    kappa_bright: "nonnegative",
                    kappa_dark: "nonnegative",
                },
                layout="normal",
                closure="factorized_bilinear",
            )
        )
