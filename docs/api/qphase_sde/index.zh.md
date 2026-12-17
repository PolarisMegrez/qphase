---
layout: default
title: qphase_sde
parent: API 参考
nav_order: 2
---

# `qphase_sde` API 参考

`qphase_sde` 包是 QPhase 的随机微分方程（SDE）资源包，提供：

*   `engine.sde` — SDE 仿真引擎。
*   积分器插件（`euler_maruyama`、`cayley_maruyama`、`milstein`、`srk`）。
*   SDE 模型实现（`vdp_2mode`、`kerr_2mode`、`crosskerr_2mode`、`kerr_3mode`）。
*   分析器插件（`psd`、`dist`、`pdist`、`coherence_matrix`、
    `moment_statistics`、`quadratic_moments`、`spectral_ridge`、`finite_delay_carrier`、
    `trajectory_diagnostics`、`allan_variance`、
    `allan_scaling`、`lorentz_fitter`）。

本节专门记录 `qphase_sde` 的行为。核心框架（调度器、注册表、插件加载、结果协议）请参考 [Core API](../core.md)。

## 目录

*   [引擎](./engine.zh.md) — `EngineConfig`、`SDEDataBundle`、`analysis_stride` 与分析模式。
*   [积分器](./integrators.zh.md) — `Integrator` 协议与 `GenericSRK`。
*   [模型](./models.zh.md) — 内置模型与 `SDEModel` 协议。
*   [分析器](./analyzers.zh.md) — PSD、分布与 Lorentz 拟合分析器。
*   [输出格式](./output.zh.md) — Artifact v4 布局与各 analyser 持久化的 typed product 字段说明。
