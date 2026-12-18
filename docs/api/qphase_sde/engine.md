---
layout: default
title: Engine
parent: qphase_sde
grand_parent: API Reference
nav_order: 1
---

# SDE Engine

The SDE engine (`qphase_sde.engine.Engine`) orchestrates the integration loop,
data storage, and optional per-step analysis.

## `EngineConfig`

Top-level keys live under `engine.sde` in a job file:

| Key | Type | Description |
| :-- | :-- | :-- |
| `dt` | `float` | Integration time step. Must be small enough for stability. |
| `t0` | `float` | Observation start. The engine integrates from physical time zero and discards the warm-up interval `[0, t0)`. |
| `t1` | `float` | Integration and observation end time. |
| `n_traj` | `int` | Number of trajectories in the ensemble. |
| `seed` | `int \| None` | Random seed for reproducibility. |
| `ic` | `Any \| None` | Initial condition. |
| `analysis_stride` | `int` | Store every `N`-th integrated step of the root analysis signal. Does not control trajectory output. |
| `trajectory_output` | `{stride: int, modes: list[int]} \| None` | Published trajectory product. `null` publishes none. |
| `time_streaming` | `"off" \| "auto" \| "required"` | Time-streaming policy; quote the value in YAML. |
| `record_modes` | `list[int] \| None` | Physical modes to retain; `None` stores all modes. |
| `checkpoint` | `{level: "off" \| "batch" \| "time", time_interval_steps: int \| None}` | Resume level and time-snapshot interval in integration steps; see "Checkpoint and resume". |

`keep_traj` and `save_stride` were removed: the schema rejects them and names
the replacement. `trajectory_output` is the only switch deciding whether a
trajectory product exists and at which interval.

## Warm-up and observation

The high-level engine always initializes the model at physical time zero. It
integrates without retaining samples until `t0`, then stores samples from `t0`
through `t1`. Both boundaries must be integer multiples of a fixed `dt`.
Time-dependent models therefore continue to receive their physical integration
time during warm-up.

The warm-up is part of computational work but not stored trajectory memory. A
nonzero `t0` removes initial-condition relaxation from stationary PSD and
time-domain statistics; it does not remove stationary soft-mode fluctuations.

## `analysis_stride` and memory control

`analysis_stride` lets the integrator take the small `dt` required for stability
while only analysing (and later FFTing) every `N`-th sample. The analysed
signal has effective sample interval `dt * analysis_stride`, which narrows the
PSD Nyquist frequency but leaves the true frequency resolution unchanged:

```text
df = 1 / (t1 - t0)                       # frequency resolution (unchanged)
f_Nyquist = pi / (dt * analysis_stride)  # Nyquist frequency (reduced)
```

Rough memory for the recorded signal:

```text
memory ~ n_traj * ((t1 - t0) / (dt * analysis_stride)) * n_modes * dtype_bytes
```

Trajectory output is configured separately. `trajectory_output: null` publishes
no `trajectories` product; `{stride: N, modes: [...]}` keeps every `N`-th
integration step of the selected physical modes. The two sampling grids are
independent: one integrator call returns the union of both grids and each
consumer keeps its own columns, so `stride` needs no relation to
`analysis_stride`:

```yaml
engine:
  sde:
    analysis_stride: 1
    record_modes: [0, 1, 2]
    trajectory_output: {stride: 32, modes: [1]}
```

`record_modes` reduces the final factor without changing the simulated state.
The trajectory stores `meta.mode_indices`, and SDE analysers continue to accept
physical mode numbers:

```yaml
engine:
  sde:
    record_modes: [0]
analyser:
  psd:
    modes: [0]
```

Stored trajectory arrays retain the state dtype. A `complex64` CuPy simulation
therefore produces `complex64` history instead of being promoted to
`complex128`.

For a narrow low-frequency peak, choose `analysis_stride` so that
`f_Nyquist` stays well above the highest frequency of interest. For example,
with `dt = 0.1` and a peak near `0.1` rad/s, `analysis_stride = 50` gives
`f_Nyquist ~ 0.63` rad/s, which is plenty.

```yaml
engine:
  sde:
    t0: 0.0
    t1: 10000.0
    dt: 0.1
    analysis_stride: 50
    trajectory_output: null
    n_traj: 100
```

## `time_streaming`

| Value | Behaviour |
| :-- | :-- |
| `"off"` | Run the materialized reference path. |
| `"auto"` | Prefer a streaming plan and fall back within budget, recording the reason in the execution plan. |
| `"required"` | Only accept a time-bounded streaming plan. |

PyYAML parses a bare `off` as boolean `False`, so the enum rejects booleans and
asks for `time_streaming: "off"`. The execution plan records the requested
policy, the resolved strategy and every blocker (`time_streaming_requested`,
`time_streaming_resolved`, `streaming_blockers`, plus the full `time_plan` and
`budget` sections). `required` fails at planning time, before anything is
allocated, when no bounded time plan exists. A plan that resolves to the
streaming strategy runs the time-chunked runtime: each trajectory batch
advances chunk by chunk and hands its samples to the time consumers of the
analyser graph, so no whole-record buffer is allocated. A chunk-local transform
chain is executed by that loop: one transform runs once per chunk however many
successors read its output, and the samples its lookahead holds back are
delivered to the successors before they are finalized. What this build still
cannot wire is refused with a located error instead of being run on the
materialized path: a product that would have to be *published* while the run
advances (the trajectory record, or a chunk-local transform output) needs an
incremental writer, and a chunk-local transform that feeds no successor would
be dropped silently. The materialized reference path is never refused.

**What the scheduler guarantees on an early stop.** A consumer only ever
receives the ranges the loop really produced, in order and contiguously, and an
early stop hands a downstream node a *prefix* of its stream: the scheduler
checks that the prefix is the one the predecessor delivered and that it does
not exceed the length the plan propagates. It cannot check the *completeness*
of that prefix against a transform's declaration: whether a third-party
chunk-local transform emits every anchor its `max_lookahead_samples` /
`anchor_lag_samples` promises when the batch stops before the planned end is
the transform's own contract. The built-in transformations
(`multitime_observable`, `observable_transform`) implement it and are covered
by `tests/qphase_sde/runtime/test_early_stop_anchors.py`; a reduction that
needs the final record length refuses an early stop outright instead of
segmenting a truncated record.

### Capabilities, limits and memory magnitudes

| Consumer or feature | Time streaming | Behaviour when it is not available |
| :-- | :-- | :-- |
| `moment_statistics`, `trajectory_statistics`, `quadratic_moments`, `coherence_matrix`, `coherence_carrier`, `multitime_observable`, `observable_transform` | Supported | Can be planned and executed chunk by chunk, including a single scan point and a single trajectory batch. |
| `psd`, `allan_variance`, `trajectory_diagnostics` and other analysers that need the complete time axis (including raw field input) | Not supported | A located `no_time_streaming` / `materialized_time_axis` blocker; `required` fails at planning time, `auto` falls back for the whole graph. |
| Publishing `trajectories` or an intermediate transform output while advancing | Refused in V1 | `missing_incremental_writer`: the shipped `npz/3` provider declares `incremental_write = false`. Keep `trajectory_output: null` and publish the bounded statistics. |
| Observers | Only when the observer declares a bounded state and payload (`FirstPassageObserver`) | `unbounded_observer_state` blocks `required`; an observer that can stop a batch early blocks segmented reductions (`unknown_length_with_early_stop`). |
| Adaptive stepping | Refused | `adaptive_stepping`; V1 never silently converts it to a fixed grid. |
| `mode: analyze` | Refused for `required` | The upstream record already exists; no time-chunked path over file input exists in V1. |

The two memory orders of magnitude are reported separately and are never
added: for a physical trajectory batch `B`, chunk capacity `U`, recorded complex
modes `D`, complete effective sample count `N` and full-state count `S`, the
streamed working set is `O(B · U · D)` (plus `O(B · chunk_steps · noise_dim)`
noise, `O(B · A)` chunk channels and the declared cross-chunk consumer state)
and is independent of `N`; the materialized reference path is `O(B · N · D)`.
The plan reports `budget.bounded_working_bytes` and
`budget.materialized_record_bytes` side by side with `estimated = true`; they
are planning estimates, not a measured runtime peak. No vector, coordinate
array or Python list of length `O(N)` is created while planning or streaming.

Exact RNG-state restore and batch replay are different contracts. NumPy
reports `recoverability = exact`: `checkpoint.level: time` can export and
restore the complete generator position, so a restart continues at the safe
integration boundary. CuPy reports `replay_only`: no portable arbitrary-time
RNG state exists, so the planner refuses `time` and `batch` is the supported
long-job recovery — a restart replays the interrupted trajectory batch from its
committed boundary with the same random stream. Both contracts refuse a changed
scientific configuration or execution layout instead of silently reseeding.

## Checkpoint and resume

`engine.sde.checkpoint` states only what resume level the job *requires*.
Whether a checkpoint is written at all, how many generations are retained and
whether they are cleaned after success stay under the shared
`system.scan_runtime.checkpoint` policy (`enabled`, `keep_on_success`,
`retain_generations`, `interval_chunks`). A level other than `off` requested
while the shared service is disabled is refused at planning time instead of
silently redoing the whole job.

| Level | Commit point | Notes |
| :-- | :-- | :-- |
| `off` | none | No checkpoint; a failure redoes the whole job. |
| `batch` | one trajectory batch of one scan tile, already folded into its reducers | The SDE layer defines the work unit. A restart *replays* the interrupted batch from that boundary with the same random stream, so no RNG state has to be exported; this is the default long-job recovery when a GPU RNG cannot be exported. |
| `time` | a safe integration boundary inside a batch, after every consumer processed it | Also holds the physical step, the state, every RNG handle state, the observer states, both sample cursors and every node's consumer state and bounded history per scan point. Capability gate: the backend must export an exact RNG state (NumPy), every time-phase consumer must declare `supports_restore`, every observer `exact_state`. CuPy reports `replay_only`, so an explicit `time` request is refused at planning time and points at batch replay. |

`time_interval_steps` is counted in **integration steps** (never in progress
refresh intervals). The plan's `checkpoint_plan` describes the safe boundaries
aligned upward as a constant-size arithmetic grid (`snapshot_grid`: first
boundary, stride, count and last boundary — never an expanded per-chunk list,
so planning memory does not grow with the record length) and the largest
number of steps a restart may have to redo (`max_redo_steps`, `min(N, I + C - 1)`
for a requested interval `I` and the largest chunk `C`). Observer checks and the
state-norm guard can only shorten a chunk, so a snapshot moves earlier, never
past the declared bound.

One snapshot holds the protocol and algorithm version, the normalized
scientific configuration and its fingerprint, the graph, plugin and model
kernel fingerprints (including the SHA-256 of each plugin's source file, so an
uncommitted project plugin is not identified by a git revision alone), the
dtype, the time grid, the RNG algorithm and logical grouping, the backend
limits, the execution layout (tile, batch and chunk geometry), the completed
interval and next work unit, references to the staged compact products of the
completed scan tiles (content-addressed keys of the same store, verified for
availability, array shapes and non-overlapping point intervals on load) and the
trajectory reducer state of the tile in progress. A restore rebuilds derived
indices, temporary buffers and compiled objects; device pointers, closures and
streams are never persisted. Overlapping intervals, a wrong count, mismatched
labels or shapes, and a changed scientific configuration or execution layout
are refused (V1 refuses a resume that changes the tile, batch or chunk
geometry). Only settings outside the scientific fingerprint may change:
`system.reporting`, `system.logging`, `system.scan_runtime.checkpoint`, the
storage layout settings and cosmetic job fields such as `save` or `tags`.

```yaml
engine:
  sde:
    time_streaming: required
    trajectory_output: null
    checkpoint:
      level: time
      time_interval_steps: 500
```

## `mode: analyze`

Setting `engine.sde.mode: analyze` runs the configured analysers on upstream
input data without performing a new simulation. This is used for downstream
post-processing, for example fitting Lorentzians to a logical scan dataset:

```yaml
- name: fit
  input:
    from: sim
    mode: dataset
  engine:
    sde:
      mode: analyze
  analyser:
    lorentz_fitter:
      scan_param: epsilon
      mode: 0
```

The compiler freezes the analyser `ProductGraph` into the compiled job. At
runtime every analyser consumes named `Dataset` inputs and returns its declared
typed products directly; no untyped result containers are rebuilt between
nodes. Trajectory batching applies typed reducers
only to graph-frontier producers that directly consume trajectories. Reducers
keep independent state for each scan point; after all batches, their completed
products re-enter the frozen graph and downstream nodes execute once. Scan
tiles remain fused during integration, while core schema-driven composition
combines dense tile products. Observer payloads are reduced per scan point and
remain selectable through `point_view()`.

The typed analyser `execute()` contract receives the scheduler execution
context explicitly. Built-in pointwise analysers check cancellation between
scan points; other analysers may use the same context for domain-level progress
and cancellation without placing runtime services in scientific metadata.

## `SDEDataBundle`

Every `engine.run()` exit point returns an `SDEDataBundle`: a catalog of named,
typed data products plus job provenance. The scheduler persists it through
`qphase.data` as an Artifact v4 directory inside the job folder:

*   `artifact_manifest.json` — the validated manifest (`qphase.artifact/4`):
    full product schemas, the `sde.bundle/1` bundle descriptor (scan grid and
    product roles), provenance, and per-variable payload references.
*   payload files — NumPy `.npz` chunks written by the `npz/3` storage adapter
    in native dtypes (never pickled objects). `storage_layout: single` writes
    one `.npz` per product; `sharded` splits large variables into byte-bounded
    chunk files.

Restore with `qphase.data.load_bundle(job_dir)` (core's `load_result` uses the
same path on resume): the manifest is fully validated, products reopen as
lazily backed datasets, and the registered `sde/1` bundle adapter rebuilds the
`SDEDataBundle` — including scan `axes`/`shape` and per-point
`point_view(index)` views.
