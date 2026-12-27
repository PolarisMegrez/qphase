---
layout: default
title: SDE Simulation
parent: User Guide
nav_order: 5
---

# SDE Simulation Guide

The `qphase_sde` package provides a robust engine for solving Stochastic Differential Equations (SDEs) in the phase space. It is designed to be modular, allowing you to easily switch between different integration schemes and noise models.

## Overview

The SDE engine solves equations of the form:

$$ d\mathbf{y} = \mathbf{a}(\mathbf{y}, t) dt + \mathbf{b}(\mathbf{y}, t) d\mathbf{W} $$

where:
*   $\mathbf{y}$ is the state vector (e.g., phase-space coordinates).
*   $\mathbf{a}(\mathbf{y}, t)$ is the **drift** vector.
*   $\mathbf{b}(\mathbf{y}, t)$ is the **diffusion** matrix.
*   $d\mathbf{W}$ is the Wiener process increment (noise).

## Configuration

To use the SDE engine, configure it in a `qphase.workflow/2` document.

```yaml
engine:
  sde:
    dt: 1e-3              # Time step size
    t_max: 10.0           # Total simulation time
    n_traj: 1000          # Number of trajectories
    integrator:           # Integrator configuration
      name: "srk"         # Use the Generic SRK solver
      method: "heun"      # Specific method (heun, euler)
      tol: 1e-4           # Tolerance for adaptive stepping
    backend: "numpy"      # Backend (numpy, torch, cupy)
```

### Key Parameters

| Parameter | Type | Description |
| :--- | :--- | :--- |
| `dt` | `float` | The base time step size. For fixed-step solvers, this is the step used. For adaptive solvers, this is the initial step guess. |
| `t_max` | `float` | The end time of the simulation (starts at t=0). |
| `n_traj` | `int` | The number of parallel trajectories to simulate. |
| `integrator` | `dict` | Configuration for the numerical solver. |
| `backend` | `str` | The computational backend to use. |

### Trajectory escape guard

Models with only local attractors can leave their attraction basin during a
long stochastic run while remaining finite in floating-point arithmetic. Set
`max_state_norm` on `engine.sde` to reject such trajectories before PSD or
other stationary analysis is performed. `state_check_interval_steps` controls
the check cadence; accelerator runs synchronize only when a configured check
is due.

```yaml
engine:
  sde:
    max_state_norm: 30.0
    state_check_interval_steps: 1024
```

The bound is model- and parameter-dependent. It should lie above the stationary
fluctuation scale and, when known, near the outer edge of the attraction basin.
Exceeding it raises `TrajectoryDivergenceError`; it does not clip, reset, or
silently discard trajectories.

Independently of the bound, a **non-finite solve state** fails the batch with
the same error. The pass verifies its solve state at the end of every fused
chunk, at the configured check cadence, and at the end it really reaches —
including a batch that an online observer or an adaptive solver clock ended
before its nominal last step. A `NaN` in a published statistic (for example the
standard error of a single trajectory) is not a solve state and is still
published.

## Integrators

The framework supports several integration schemes. Choosing the right one is a trade-off between accuracy, stability, and computational cost.

### Available Methods

| Integrator | Interpretation | Strong order | Drift/diffusion evaluations per step | Typical use case |
| :-- | :-- | :-- | :-- | :-- |
| `euler_maruyama` | Itô | 0.5 | 1 | Large ensembles, additive noise, or when speed dominates accuracy. |
| `heun` (SRK) | Stratonovich | ~1.0 under suitable assumptions | 2 | Stratonovich SDEs; additive-noise Ito SDEs. |
| `milstein` | Itô | 1.0 | 1 + Jacobian | Diagonal/commutative multiplicative noise where strong-order-1.0 accuracy is needed. |

#### Euler–Maruyama

*   **Update rule**: `dy = a(y)·dt + L(y)·dW`.
*   **Pros**: One evaluation of drift and diffusion per step; fastest per-step cost; pairs naturally with fused drift+diffusion kernels on CuPy.
*   **Cons**: Low strong order (0.5). Errors accumulate linearly with `dt`, so it needs small time steps for stiff or multiplicative-noise systems. Can become unstable when the diffusion is state-dependent and `dt` is too large.
*   **When to use**: Additive or weakly multiplicative noise; very long trajectories where you primarily need statistical moments; GPU batch jobs where minimizing kernel launches is important.

#### Stochastic Heun (SRK method `heun`)

This is a Stratonovich predictor-corrector. It can be applied directly to Ito
SDEs only for additive noise, or after the state-dependent Ito diffusion has
been converted with the appropriate drift correction. QPhase does not perform
that conversion automatically.

*   **Update rule**: predictor–corrector using drift and diffusion at `y` and at a predicted `y_bar`.
*   **Pros**: Strong order ~1.0 under Stratonovich interpretation; more stable than Euler–Maruyama for state-dependent diffusion; no Jacobian required.
*   **Cons**: Two drift/diffusion evaluations per step, so roughly twice the compute of Euler–Maruyama. The predictor stage can also amplify transients if `dt` is large.
*   **When to use**: Multiplicative noise interpreted in the Stratonovich sense; parameter scans where you want better path-wise accuracy than EM without implementing a Jacobian.

#### Milstein

*   **Update rule**: `dy = a·dt + L·dW + 0.5·G·(dW² − dt)`, where `G` is a correction built from the diffusion Jacobian.
*   **Pros**: Strong order 1.0 in the Itô sense; captures leading-order multiplicative-noise corrections without the second evaluation of Heun.
*   **Cons**: Requires `model.diffusion_jacobian`; the Jacobian evaluation can be expensive and is not yet covered by the fused CuPy kernels, so the GPU speed advantage is smaller. Currently falls back to Euler–Maruyama when the model uses a complex noise basis and no compatible Jacobian is provided.
*   **When to use**: Diagonal or commutative multiplicative noise where Itô calculus is required and you need strong-order-1.0 accuracy.

### Stability and Cost Summary

*   **Cost (low → high)**: `euler_maruyama` < `milstein` (with cheap Jacobian) ≈ `heun` < `milstein` (with expensive Jacobian).
*   **Strong accuracy (low → high)**: `euler_maruyama` (0.5) < `heun` (~1.0) ≈ `milstein` (1.0).
*   **Multiplicative noise**: use `heun` for the Stratonovich form and `milstein` for supported Ito models; neither interpretation nor convergence order should be inferred from stability alone.
*   **GPU batching**: `euler_maruyama` benefits most from fused kernels because it only needs one fused drift+diffusion evaluation per step. `heun` currently needs two fused evaluations; a fully fused Heun kernel would close this gap.

### Adaptive Stepping

The `srk` integrator supports **adaptive stepping** using Richardson extrapolation (step doubling). This allows the solver to automatically reduce the step size `dt` when the error is high (e.g., during fast dynamics) and increase it when the system is stable.

To enable adaptive stepping, simply provide a `tol` (tolerance) parameter in the integrator config.

```yaml
integrator:
  name: "srk"
  method: "heun"
  tol: 1e-5  # Enables adaptive stepping with target error 1e-5
```

**Note**: With adaptive stepping, the engine interpolates onto regular grids. Analysis samples are spaced by `dt × analysis_stride`. If you publish trajectories, their samples are spaced by `dt × trajectory_output.stride`.

**Limitation**: Adaptive stepping does not support resource-partitioned execution. The error-controlled time grid is shared across the whole fused ensemble, so the planner rejects `adaptive` combined with trajectory batching (`trajectory_batching: required`, or an explicit `trajectory_batch_size` below `n_traj`) and with any scan tiling forced by the resource budget. `auto` therefore only tries the whole ensemble as one batch and one tile, and accepts it when the budget admits it. An adaptive job must fit the budget as a single batch and a single scan tile; unlike fixed-step runs, results are not guaranteed to be invariant under repartitioning.

## Defining Models

To simulate a system, you need to define a model that implements the `SDEModel` protocol. This involves specifying the `drift` and `diffusion` functions.

See the [Plugin Development](../../dev_guide/plugin_development.md) guide for details on how to write and register custom models.

## Resource-Aware Parameter Scans

SDE scans use an explicit job-level `ScanSpec`. The scheduler passes one
`ParameterGrid` and one `ExecutionContext` to the SDE engine; scan points are
never expanded into scheduler Jobs or per-point directories.

Before allocating trajectory arrays, the engine validates the time grid and
analyser bandwidth, estimates the state, noise, trajectory, and analyser
workspaces, and builds an execution plan. Host and device budgets are tracked
separately, including host-side analysers used with a CuPy backend. Resource policy is read from the
`ExecutionContext.resources` object. The SDE package does not discover or read
a system configuration file. On CuPy, the plan also queries current device
memory and applies the configured GPU memory fraction.

When analysers are configured and `trajectory_output` is null, the engine may split a
large scan into internal tiles and split each point into trajectory batches.
Each batch is integrated, analysed, merged with Chan/Welford statistics, and
released. Periodogram, Welch, and multitaper PSD estimators all support this
trajectory dimension batching; it preserves each estimator's time-domain
resolution and the existing `psd`, `psd_std`, and `psd_sem` result fields.
The focused `allan_variance` analyser also supports this path: it concatenates
per-trajectory Allan statistics, recomputes ensemble SEM and valid
non-overlapping window counts, and never writes the sampled trajectory when
`trajectory_output: null`.
On CuPy the Allan analysis itself is device-native: trajectory chunks of
`device_chunk_trajectories` rows are reduced on the GPU, phase is accumulated
in float64 regardless of the input precision, and only the per-trajectory tau
tables and final statistics are copied to the host. Host-resident inputs are
instead transferred one mode at a time in bounded `transfer_chunk_samples`
time chunks, so enabling several Allan modes never requires a simultaneous
host copy of the complete multi-mode record.
The `coherence_matrix`, `moment_statistics`, and `quadratic_moments` analysers
use the same merge contract for compact first-order matrices and c-number
moments. `quadratic_moments` evaluates named Hermitian forms in bounded time
chunks and retains trajectory-level moment summaries through fourth order.
Both moment analysers reduce bounded time chunks and therefore do not allocate
a full derived-observable trajectory in addition to the complex samples.
Stable logical RNG groups make results independent of the selected scan tile
and physical trajectory batch size for a fixed seed. Per-point streams are
derived per logical group of `rng_group_size` consecutive trajectories
(default 64), so physical batches must cover whole groups: budget-driven
batches round down to a whole multiple, a requested
`trajectory_batch_size` that is not a multiple is rejected, and a budget
that cannot fit one group fails during planning with a hint to lower
`rng_group_size`. The group size is numerical provenance: the same value
reproduces identical streams under any legal batching, while different
values draw different but distribution-equivalent realizations.

If the full trajectory is requested, it must fit the available resource budget
and is materialized as one logical result. With CuPy, an explicit
`trajectory_output: {stride: N}` runs analysis on device first and then transfers the retained
record to host memory for serialization. If even one trajectory plus analyser
accumulator cannot fit, planning fails before integration with a memory estimate
instead of relying on an out-of-memory error. Increasing
`analysis_stride` reduces the recorded signal and FFT sizes, and a coarser
`trajectory_output.stride` reduces the published trajectory, but neither
reduces the number of integration steps.

`trajectory_batching` accepts `auto` (default), `off`, or `required`.
`trajectory_batch_size` is an optional diagnostic/benchmark override; normal
jobs should leave it unset so current host/device resources determine the batch.
With `auto` (and no explicit `trajectory_batch_size`) the planner enumerates the
whole multiples of the logical RNG group up to one point batch, splits the scan
points into `T = ceil(S / P)` contiguous intervals whose lengths differ by at
most one (the extra points go last), and keeps the candidate with the largest
parallel trajectory count `P x B`; ties are broken by fewer work units, fewer
tiles and then the larger batch. Only legal candidates take part: a graph or
reducer that cannot be batched is dropped from the search rather than
rejecting the whole job. `required` keeps its historical meaning: the physical
batch never exceeds one logical RNG group. An explicit `trajectory_batch_size`
is honoured as a single candidate. `off` means the whole ensemble is one
physical point: it is the only candidate and an explicit `trajectory_batch_size`
is ignored. Under `adaptive` stepping, `auto` likewise has the whole ensemble
as its only candidate; the job is accepted when that single batch and single
tile fit the budget and refused with the budget error otherwise.

With `checkpoint.level: batch` one work unit is one physical batch of one scan
tile. A CuPy job replays the interrupted unit on resume, so a larger physical
batch buys throughput with a coarser resume granularity; the plan publishes the
expected commit interval through the unit geometry it reports. Snapshots carry
the planner version and the execution layout, and a snapshot written by another
split (same tile count, different boundaries) is refused instead of re-sliced.

The selected tile size, estimated byte counts, resource budget, and random
stream strategy are recorded in result metadata under `execution_plan`, together
with the time dimension (`time_plan`), the per-node execution phases
(`node_plans`), the scan split actually decided (`tile_intervals`,
`tile_lengths`, `trajectory_batch_intervals`), the candidate table the planner
compared (`candidate_table`) with the winning rule (`candidate_selection`) and
the device/host memory decomposition (`budget`).

## CPU Time-Streaming Example

A small CPU workflow with `time_streaming: required`, no published trajectory
and a segmented moment reduction. It is valid on any machine with the NumPy
backend; `--plan` checks the logical workflow without running it:

```yaml
schema: qphase.workflow/2
id: stream_cpu_example
title: CPU time-streaming example
collection: examples
jobs:
  - name: stream_cpu
    save: true
    engine:
      sde:
        t0: 0.0
        t1: 1.0
        dt: 0.01
        n_traj: 8
        seed: 7
        ic: [["1.0+0.0j", "0.0+0.0j", "0.0+0.0j"]]
        analysis_stride: 1
        record_modes: [0, 1, 2]
        trajectory_output: null
        trajectory_batching: required
        trajectory_batch_size: 4
        rng_group_size: 4
        time_streaming: required
    backend:
      numpy: {float_dtype: float64}
    integrator:
      cayley_maruyama: {fused: auto, chunk_steps: 16, max_modes: 16}
    model:
      kerr_3mode:
        omega_a: 0.0
        omega_b: 0.2
        omega_c: -0.2
        chi: 0.001
        gamma_a: 1.0
        gamma_b: 0.5
        gamma_c: 1.0
        g_ab: 0.1
        g_ac: 0.05
    analyser:
      moment_statistics:
        modes: [0, 1, 2]
        time_blocks: 2
        min_block_samples: 8
        time_chunk_samples: 32
```

```bash
qphase run stream_cpu_example --plan
qphase run stream_cpu_example
```

Check the published product through the public reader rather than by counting
lines or inferring the grid: the observation window has 100 integration steps
and 101 full states, the plan reports a bounded chunked working set
(`budget.bounded_working_bytes` far below `budget.materialized_record_bytes`),
and the product metadata names the sampling grid and segments:

```python
import numpy as np
from qphase.data import load_products

products = load_products(session_dir / "stream_cpu")
moments = products["moment_statistics"]
assert int(np.asarray(moments.handle("n_samples").materialize())) == 101
assert np.isclose(float(np.asarray(moments.handle("dt").materialize())), 0.01)
assert float(np.asarray(moments.handle("t0").materialize())) == 0.0
assert moments.attributes["moment_family"]["family_id"] == "sde-occupation-moments"
assert "trajectories" not in products
```

## Multitime Expression Example

This example defines four real channels from two complex amplitudes. At each
anchor `n`, it takes the real and imaginary parts of
`conj(alpha_1[n]) * alpha_0[n]` and
`conj(alpha_1[n]) * (alpha_0[n+1] - alpha_0[n])`. The second product uses
the forward difference of mode 0 and evaluates mode 1 at the left endpoint.

```yaml
analyser:
  trajectory_statistics:
    time_blocks: 4
    observables:
      left_0_real:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: real
          scale: 1.0
      delta_0_real:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 1}
          part: real
          scale: 1.0
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: real
          scale: -1.0
      left_0_imag:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: imag
          scale: 1.0
      delta_0_imag:
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 1}
          part: imag
          scale: 1.0
        - factors:
            - {mode: 1, conjugate: true}
            - {mode: 0, lag: 0}
          part: imag
          scale: -1.0
```

Alternatively, pass the same expressions to `multitime_observable` and feed
its output to `trajectory_statistics: {channels: [...]}`. Both forms use the
same anchors.

For `S` sampled states per trajectory, the maximum lag of one leaves `S - 1`
anchors for all four channels. At each scan point, `per_trajectory_sum` has
shape `(n_trajectories, 4)` with columns ordered by `channel_names`.
The block counts satisfy `sum(block_count) == n_samples == S - 1`. The sample
interval is `dt_integration * analysis_stride`. In the same job,
`moment_statistics` operating directly on the states still counts all `S` samples.

## Online Observers

Observers are plugins that inspect the live state without mutating it or
consuming RNG. They are separate from analysers: an observer may request
whole-batch control flow while an analyser consumes recorded trajectories.

```yaml
observer:
  first_passage:
    rule: state_norm
    direction: above
    threshold: 100.0
    check_interval_steps: 100
    debounce_checks: 2
    action: record
```

`observer.first_passage` supports `state_norm`, `mode_magnitude`,
`linear_projection`, and canonical-R `matrix_projection` rules. Its actions
are `record`, `stop_batch`, and `fail_job`. A non-hit is right-censored and is
stored with `first_hit_time=NaN` and `first_hit_step=-1`.

On CuPy, observables and debounce masks remain on the active device; only
newly confirmed event indices and values are copied to the host. Observer
cadence can clamp a fused chunk so that checks occur on exact integration
steps, but it does not disable the CuPy backend or the fused kernel. Progress
continues to report actual completed trajectory-steps through the existing
engine reporter. A smaller cadence may reduce throughput and is recorded as
`effective_chunk_steps` in the execution plan.

Observer implementations return a generic `ObserverDecision` and own their
trajectory-batch payload merge and fused-scan payload split. Consequently each
scan point view contains only its own trajectory events and recomputed aggregate
counters. The SDE engine only schedules checks and
applies `stop_batch`/`fail_job`; it does not interpret plugin-specific fields.

## Trajectory Diagnostics

`analyser.trajectory_diagnostics` provides reduced time-domain diagnostics:
complex first-order coherence and model fits, angular-frequency Allan
variance, non-overlapping block statistics and spectra, stationarity details,
and optional canonical-R matrix projection. It is intended for selected,
reduced experiments rather than unrestricted production trajectories.

The current implementation materializes its input on the host. In a CuPy job,
this means an explicit device-to-host transfer after sampling; it does not
change the integration backend. Leave `matrix_projection_keep_coordinates`
disabled unless the full coordinate trajectory is required. The analyser
declares this host/full-record requirement and its workspace to the planner.
Its internal coherence, Allan, block-spectrum, projection, and stationarity
children share one host trajectory and one lazily built canonical-coordinate
array. The scheduler treats them as part of the analyser. These diagnostics require materialized input.

For production Allan scans, prefer `analyser.allan_variance` over enabling the
Allan child inside `trajectory_diagnostics`. A downstream
`analyser.allan_scaling` job can then detect a common long-time white-FM tau
window, perform trajectory bootstrap, and test the scan exponent without raw
trajectory storage. This is trajectory batching and post-integration reduction,
not time streaming: one physical trajectory record must still fit the resource
budget.

When trajectory batching and parameter scanning are both active, each scan
tile is integrated as one fused backend workload. Reducer state is independent
for every scan point, so changing tile or trajectory-batch boundaries does not
change parameter/RNG pairing or sampling uncertainty. Only analysers that
directly consume trajectories need a reducer; downstream graph nodes run once
after reduction. A graph whose published ragged products would require several
scan tiles is rejected during planning, before integration.

## Kernelized Terms (CuPy)

Some built-in models provide an optional **fused drift+diffusion kernel** for the CuPy backend. When a kernel is available and the job uses `backend: cupy`, the integrator prefers the kernel path over calling the Python `drift` and `diffusion` methods separately. This removes Python-layer dispatch overhead and fuses the two term evaluations into a single CUDA launch.

Current models with CuPy kernels:

* `model.vdp_2mode`
* `model.kerr_2mode`
* `model.crosskerr_2mode`
* `model.kerr_3mode`
* `model.kerr_full_3mode`
* `model.pair_hopping_2mode`

Kernelization is **automatic**; there is no explicit switch in the job file. If the model advertises support for the active backend, the integrator uses it. Otherwise it falls back to the standard Python implementation, so switching `backend` between `numpy` and `cupy` always produces valid results.

### Example: CuPy Kernel Workflow

```yaml
scan:
  axes:
    omega_a:
      target: model.vdp_2mode.omega_a
      values: [0.001, 0.00251189, 0.01]
engine:
  sde:
    t0: 0.0
    t1: 2000.0
    dt: 0.1
    n_traj: 20
backend:
  cupy:
    float_dtype: float32
    device: cuda
model:
  vdp_2mode:
    omega_a: 0.001
    omega_b: 0.0
    gamma_a: 2.0
    gamma_b: 1.0
    Gamma: 0.00001
    g: 0.5
```

Because `omega_a` has three values and the backend is CuPy, the SDE adapter
fuses as many points as the execution plan permits. The `vdp_2mode` kernel
evaluates each internal tile with fused CUDA kernels. The scheduler still sees
one logical job.
