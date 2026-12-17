---
layout: default
title: qphase_sde
parent: API Reference
nav_order: 2
---

# `qphase_sde` API Reference

The `qphase_sde` package is the stochastic-differential-equation (SDE) resource
package for QPhase. It provides:

*   `engine.sde` — the SDE simulation engine.
*   Integrator plugins (`euler_maruyama`, `cayley_maruyama`, `milstein`, `srk`).
*   SDE model implementations (`vdp_2mode`, `kerr_2mode`, `crosskerr_2mode`, `kerr_3mode`).
*   Analyser plugins (`psd`, `dist`, `pdist`, `coherence_matrix`,
    `moment_statistics`, `quadratic_moments`, `spectral_ridge`, `finite_delay_carrier`,
    `trajectory_diagnostics`, `allan_variance`,
    `allan_scaling`, `lorentz_fitter`).

This section documents `qphase_sde`-specific behavior. For the core framework
(scheduler, registry, plugin loading, result protocols), see the
[Core API](../core.md).

## Sections

*   [Engine](./engine.md) — `EngineConfig`, `SDEDataBundle`, `analysis_stride`, and analyze mode.
*   [Integrators](./integrators.md) — `Integrator` protocol and `GenericSRK`.
*   [Models](./models.md) — built-in models and the `SDEModel` protocol.
*   [Analysers](./analyzers.md) — PSD, distribution, and Lorentzian-fitting
    analysers.
*   [Output Schemas](./output.md) — the Artifact v4 layout and the typed products each analyser persists.
