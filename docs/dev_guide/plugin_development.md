---
description: Plugin Development Guide
---

# Plugin Development Guide

This guide outlines the procedure for developing extensions (plugins) for the QPhase framework. The most common extension point is the **Model**, which defines the physical system to be simulated.

## The Plugin Contract

QPhase utilizes **Structural Subtyping** (Duck Typing). A class is recognized as a valid plugin if it satisfies the interface contract defined by the corresponding Protocol (e.g., `PluginBase`, `ModelBase`). Inheritance from framework base classes is optional but not required.

To implement a plugin, three components are necessary:
1.  **Configuration Schema**: A Pydantic model defining the parameters.
2.  **Implementation Class**: The class containing the logic.
3.  **Registration**: An entry in the plugin registry.

---

## 1. Defining the Configuration Schema

Parameters are defined using **Pydantic** models. This ensures strict type validation and automatic documentation generation.

```python
from pydantic import BaseModel, Field

class MyModelConfig(BaseModel):
    """Configuration schema for MyModel."""

    # Required parameter (no default)
    chi: float = Field(..., description="Nonlinearity strength")

    # Optional parameter with default
    kappa: float = Field(1.0, gt=0, description="Decay rate (must be positive)")
```

---

## 2. Implementing the Logic

The implementation class must accept the configuration object and a backend instance in its constructor.

**Critical Requirement**: All mathematical operations must be performed using the injected `backend` instance (conventionally `self.xp`). Direct usage of `numpy` or `torch` breaks hardware agnosticism.

### Example: SDE Model Implementation

An SDE model typically implements `drift` and `diffusion` methods.

```python
from typing import Any, ClassVar
from qphase.backend.xputil import get_xp

class MyModel:
    # Metadata for the Registry
    name: ClassVar[str] = "my_model"
    description: ClassVar[str] = "Kerr oscillator with additive noise"
    config_schema: ClassVar[type] = MyModelConfig

    def __init__(self, config: MyModelConfig, **kwargs: Any):
        self.cfg = config
        # Backend is inferred from data in drift/diffusion

    def drift(self, state: Any, t: float, params: dict) -> Any:
        """
        Calculate the deterministic drift vector: A(X, t)
        dx = A(X, t)dt + B(X, t)dW
        """
        xp = get_xp(state)
        x = state
        chi = self.cfg.chi
        kappa = self.cfg.kappa

        # Use xp for tensor operations
        # -1j * chi * |x|^2 * x - kappa * x
        term1 = -1j * chi * (xp.abs(x)**2) * x
        term2 = -kappa * x
        return term1 + term2

    def diffusion(self, state: Any, t: float, params: dict) -> Any:
        """
        Calculate the diffusion matrix: B(X, t)
        """
        xp = get_xp(state)
        # Additive noise: returns a scalar or constant tensor
        return xp.sqrt(self.cfg.kappa)
```

### Example: Analyser Implementation

Analysers consume and produce typed data products through the ProductGraph.

```python
from typing import Any, ClassVar
import numpy as np
from qphase.backend.base import BackendBase
from qphase.data import (
    DataKind, Dataset, ProductDeclaration, ProductRequirement,
    ProductSchema, StatisticsDataset, VariableSchema,
)
from qphase_sde.analyser.base import Analyser

class MyAnalyser(Analyser):
    name: ClassVar[str] = "my_analyser"
    description: ClassVar[str] = "Calculates mean photon number"
    config_schema: ClassVar[type] = MyAnalyserConfig

    def __init__(self, config: MyAnalyserConfig, **kwargs: Any):
        self.cfg = config

    def input_requirements(self):
        return [ProductRequirement(
            name="trajectories", kind=DataKind.TIME_SERIES,
            required_fields=["alpha"],
        )]

    def output_specs(self, *, label: str):
        return (ProductDeclaration(
            name=label, kind=DataKind.STATISTICS,
            quantity="mean_power", fields=["mean_power"],
        ),)

    def execute(self, inputs, *, backend: BackendBase, label: str,
                metadata=None, context=None):
        del backend, metadata
        if context is not None and context.cancellation is not None:
            context.cancellation.raise_if_cancelled()
        alpha = inputs["trajectories"].handle("alpha").materialize()
        mean_power = np.asarray(np.mean(np.abs(alpha) ** 2))
        schema = ProductSchema(
            kind=DataKind.STATISTICS,
            variables=[VariableSchema(
                name="mean_power", dtype="float64", value_domain="real",
                quantity="mean_power",
            )],
        )
        return {label: StatisticsDataset.from_arrays(
            schema, {"mean_power": mean_power}, owner="my_package",
        )}
```

### Example: Engine Implementation with Manifest

Engines orchestrate the simulation. They must declare their dependencies using `EngineManifest`.

Engines whose plugin requirements depend on the task (e.g. the SDE engine)
instead declare `task_profiles`/`profile_selector` dotted paths on the
manifest; the compiler then validates against the selected task profile
rather than the legacy `required_plugins`/`input_plugins` sets.

```python
from typing import ClassVar
from qphase.core.protocols import EngineManifest

class MyEngine:
    name: ClassVar[str] = "my_engine"
    description: ClassVar[str] = "Custom simulation engine"
    config_schema: ClassVar[type] = MyEngineConfig

    # Declare dependencies
    manifest: ClassVar[EngineManifest] = EngineManifest(
        required_plugins={"model", "backend"},
        optional_plugins={"analyser"}
    )

    def __init__(self, config: MyEngineConfig, plugins: dict):
        self.cfg = config
        self.model = plugins["model"]
        self.backend = plugins["backend"]
        # Handle optional plugin
        self.analyser = plugins.get("analyser")

    def run(self, input_data=None, *, context=None):
        # ... simulation loop ...
        pass
```

SDE analysers should inherit `qphase_sde.analyser.base.Analyser`. The base class
provides conservative planner defaults. Override `execution_capabilities()` with an
`AnalyserExecutionCapabilities` value and `workspace()` with separate
host/device byte estimates whenever the analyser transfers a full trajectory,
supports trajectory batching or time streaming, or allocates a substantial
workspace. Do not advertise batching/streaming until the corresponding public
accumulator/stream protocol is implemented; these declarations control memory
planning, not only documentation.

### Minimum Interface of a Time-Streaming Analyser

A time-phase analyser needs **both halves** of the contract; a declaration
without an implementation is refused at planning time
(`TimeConsumerContractError` → a located `TimeBlocker`), and an implementation
without a declaration is never time-phase.

```python
class MyAnalyser(Analyser):
    name: ClassVar[str] = "my_analyser"
    config_schema: ClassVar[type] = MyConfig

    def execution_capabilities(self):
        return AnalyserExecutionCapabilities(
            preferred_location="backend",
            supports_trajectory_batching=True,
            supports_time_streaming=True,
            supports_scan_tiling=True,
            time_streaming=TimeStreamingDeclaration(
                max_lookahead_samples=1,      # forward delay L in samples
                real_channels=12,             # channels it materializes at once
                statistical_blocks=4,         # segments K
                retains_covariance=True,      # O(A^2) accumulator
                state_bytes_per_trajectory=…, # backend accumulators per trajectory
                state_bytes_per_point=…,      # backend accumulators per point
                host_state_bytes_per_trajectory=…,  # host counters per trajectory
                host_state_bytes_per_point=…,       # host counters per point
                requires_known_length=True,   # segmentation needs the final length
                supports_early_termination=False,
                sampling_stride=None,         # None: the plan's analysis grid
            ),
        )

    def time_consumer(self):                  # the implementation half
        return MyTimeConsumer(self)           # capabilities/prepare/consume/
                                              # finalize/checkpoint/restore
```

The consumer protocol returned by `time_consumer()` supplies the methods the
runtime calls in order: `capabilities()` (`TimeConsumerCapabilities`),
`resolve_capabilities(schema)` (the final declaration for the real input
stream), `prepare(schema, plan, backend)` (independent state per node and scan
point), `consume(chunk, state, context)` (fold a borrowed view; return a
`TimeChunk` for a transform or `None` for a reduction), `finalize(state, end)`
(the typed products of the complete ensemble), `checkpoint(state)` /
`restore(snapshot, plan, backend)` (the portable complete cross-chunk state when
`supports_restore=True`), and optional `close(state)` for resource cleanup. Use
the supplied context cancellation hook at chunk boundaries; never keep a
reference to a chunk array.

Optional hooks: `resolve_time_streaming(schema)` and the consumer's
`resolve_capabilities(schema)` resolve the *final* declaration against the
actual input stream (channel count, dtype, sample count) and are checked again
against each other.

A second optional hook, `time_streaming_modes()`, states which **incoming
channels** the time consumer reads: without it the planner selects columns by
`config.modes`; returning `None` means "every incoming channel"
(`coherence_carrier` needs that: its `modes` name the bare-mode readouts it
measures, while its readout matrices index the whole recorded mode vector).

A third optional hook, `reduction_spec(schema)`, describes *what* the consumer
reduces as a read-only `contracts.reduction.ReductionSpec`: the resolved input
(source, mode-to-column map, dtype, length, actual `sample_dt`, history and
lookahead), the observable (a compiled delayed-product expression or a
structured occupation description), the accumulation (per-trajectory and
per-segment sums, counts, precision, covariance merge), the scope (anchor grid,
segment boundaries, empty-window and tail behaviour) and the execution (the
selected implementation and any fallback reason, the template version, the
channel grouping, the state layout, the scratch it needs and the resume
protocol version). It is resolved from the validated configuration and the
resolved input schema only — it allocates nothing, compiles nothing and draws
no random number — and the plan reports it per node. A plain `TimeConsumer`
needs no description and the planner keeps the generic implementation for one
that has none; a description may also declare that the generic fold stays
selected, with the reason. The two implementations always write the same state
arrays, so a fallback can never change a published product or a checkpoint.
`numerics.reduction_cuda.prepare_fused_reduction` turns a description into the
generated kernels a CuPy job runs; tests force a selection with
`numerics.reduction_cuda.forced_reduction_implementation`, never with a YAML
switch.

An optional batched delivery entry lets one plugin instance read a whole scan
tile in one call: `capabilities().batched_delivery = True` plus
`prepare_tile(schemas, plan, backend, columns=...)` and
`consume_tile(tile_chunk, tile_state, context)`. `TimeTileChunk` is a borrowed
point-major view `(P * B, U, D)` with the absolute `point_indices`, the
selected `columns` mapped onto the source columns of that view, and the
optional point-major bounded `history` (`TileHistory`, one `ChunkHistory` per
point). `P` is the tile point count, `B` the real batch size (a tail batch is
just its true length), `U` the new samples and `D` the node's source columns;
an empty delivery, a single point, a single trajectory, a column subset and a
non-contiguous view are all ordinary descriptors, never a copied tile. The
schedule keeps every per-point validation (next sample index, expected total,
chunk sequence, absolute `trajectory_start`, effective time and terminal
state), gives every node exactly one correct copy of the stream, evaluates a
shared transform once, and leaves branches that cannot batch on the original
per-point schedule. Both producers use it for their root reductions; a
third-party plugin needs neither method.

A consumer that folds only the **valid prefix** of a window must say so with
`capabilities().supports_padded_window = True` (the default is `False`). The
runtime checks that declaration at every entry — the per-point `consume`, the
batched `consume_tile` and every view a transform hands downstream — and
refuses a window with `valid_length < n_new` *before* calling a consumer that
does not declare it, instead of letting padding be folded as data. Both
production statistics plugins declare it and still reject a padded window with
`contracts.streaming.require_unpadded_window`.

### Model kernel providers: noise layout and scale

A fused chunk kernel may declare two optional capabilities through its model
kernel provider (`models/kernels/base.py`): `chunk_noise_layout()` names the
physical layout it reads and `chunk_noise_scale()` whether the kernel applies
the `sqrt(dt)` of the Wiener increments itself. Undeclared is the historical
convention: the step-major `(C, B, Z)` block scaled by the engine, which keeps
every provider that says nothing unchanged. A provider that declares the
logical-group block receives one contiguous `(C, c_g, Z)` block per logical RNG
group (each group still drawn by one call of the same generator, so the stream
and the next draw are bit-identical); the addresses are computed at run time
from the real group sizes and noise dimension, never from constants. A
declaration mismatch in either direction is refused with an error rather than
read with the wrong convention. Planning bills the fallback temporary only for
providers that do not declare the layout — and, because the backends write a
float64 target in place only when it is contiguous, a float32 noise buffer is
billed the float64 draw plus its cast copy in either layout. The plan report
records the resolved declaration (`fused_chunk_layout`,
`noise_scale_execution`: `in_kernel` or `engine`, `fused_chunk_layout_reason`)
and each run's metadata records what it really read (`noise_layout`: declared,
resolved, `reason` for a fallback, `scale_execution`), so a change of the
physical layout or of the multiplication place is visible in the plan and the
run rather than only in the numbers.

A **transform** (``kind="transform"``, output a `TimeSeriesDataset`) returns
`TimeChunk` views from `consume`/`finalize` and declares its output contract:
`anchor_lag_samples` (trailing anchors that lack future samples),
`output_modes`, `output_dtype`, `channel_names`, `units`. A **reduction**
(``kind="time_reduction"``, output a statistics product) returns `None` from
`consume` and its typed products from `finalize`. Both must state whether they
retain history (`retains_history` / `max_history_samples`), whether they
survive an empty chunk, and whether they accept a shorter record.

#### Ownership and accounting rules

* A chunk's `samples` is a **borrowed view**: the next fused integrator call
  overwrites it. Anything kept beyond `consume` must be copied
  (`contracts.streaming.owned_copy`) or folded into an accumulator.
* `sample_start`/`sample_stop` are the half-open range of samples **first
  reached** by the call; samples already delivered are never counted again.
  `ChunkHistory` carries the last `L` samples the runtime owns for a retaining
  consumer (capacity `L + 1`).
* Cross-chunk state lives per `(node id, scan point)`. Never share it between
  points, batches or jobs, and never keep a reference to a chunk array.
* `AnalyserWorkspaceRequest` separates the two sample counts:
  `saved_samples` is the complete effective sample count of the node's stream
  (bill only products that really hold the whole stream by it, for example a
  published time series) and `delivery_samples` the largest count one call
  hands the node. Block-local temporaries are billed by the latter, so a
  50-million-step job costs the same workspace as a short one.
* Accumulate in `float64` (or `complex128`) and count samples in 64-bit
  integers; use compensated sums or a pairwise merge for a long record with a
  large offset. Keep the accumulators on the samples' backend and move only the
  small summaries to the host at `finalize`.
* `checkpoint(state)` / `restore(snapshot, plan, backend)` are the `time` resume
  level's interface: the runtime calls them at every safe integration boundary,
  so the payload must be the *complete* cross-chunk state (including anything a
  transform has not delivered yet) and only portable host values
  (`contracts.snapshot.portable_snapshot_payload` converts and validates it).
  A consumer that cannot do this keeps `supports_restore=False`: the planner
  then refuses the `time` level for a job configuring it, while the `batch`
  level replays the interrupted trajectory batch and needs no state snapshot.

#### Required test boundaries

Every new time analyser must cover at least:

1. an independent full-record NumPy expression of each statistic (§15.1), not
   only a comparison between two of its own paths;
2. the same record under several chunkings — including a chunk of one sample,
   a chunk larger than the record, an empty chunk and a prime length — giving
   identical results;
3. every boundary: the first anchor, the last anchor, the trailing samples that
   form no anchor, and `time_blocks` larger than the valid sample count;
4. a single trajectory (`NaN` ensemble error, never `0`) and the sample-count
   identity `sum(block_count) == n_samples`;
5. a large offset with small fluctuations, with the achieved accuracy recorded;
6. a declaration/implementation mismatch being refused, and an early stop being
   accepted (a length-independent consumer) or refused (a segmented one);
7. a planning-only run of a very long record showing that the node's workspace
   does not grow with the number of steps;
8. a `checkpoint`/`restore` round trip at chunk boundaries for every consumer
   claiming `supports_restore=True`, reproducing the uninterrupted state and
   products exactly;
9. for a transform plus reduction, both graph paths (transform then `channels`,
   versus the direct `observables` reduction) agree on the shared anchor grid,
   channel labels, units and numbers, and any application-layer compact readout
   is cross-checked against an independent raw-record computation.

### Analyser Instance Labels

The analyser namespace supports multiple instances of one registered
implementation. The mapping key is the instance label used by ProductGraph node
ids, progress stages, input bindings, publish declarations, and output labels;
`plugin` is the registry implementation name:

```yaml
analyser:
  raw_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [0, 1], representation: complex}
  diagnostic_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [2], representation: complex}
```

The shorthand `analyser: {psd: {...}}` normalizes to label `psd`, plugin
`psd`. Project defaults are resolved by implementation name before the instance
config is applied. Compiled jobs and snapshots store only the normalized
`{label: {plugin, config}}` form; runtime code never infers an implementation
from a label. Labels are non-empty strings, cannot contain `.`, and cannot be
the reserved source name `input`.

### Batch-Local ProductGraph Nodes

`supports_trajectory_batching=True` permits a node to execute inside one
physical trajectory batch. It does not require that node itself own a reducer.
A non-reducing batch-local node is valid only when every output is transient,
all consumers are batch-local, and no output is published. Reducer nodes form
the batch frontier: their completed products re-enter the post-batch graph.
Published, terminal, or cross-boundary outputs require a reducer and are
rejected by planning otherwise. This lets one transform execute once per batch
and feed multiple reducer consumers without retaining its output across batches.
The current reducer contract accepts exactly one Dataset output. Analyser
`workspace()` estimates declare per-point invocation memory as `host_bytes` /
`device_bytes`. `retained_host_bytes` / `retained_device_bytes` cover memory that
must remain available while assembling and finalizing the output, including
cross-batch reducer state when trajectory batching is active. The planner counts
retained memory for both single- and multi-batch execution and multiplies it by
the scan tile size. `request.n_traj` is the candidate physical batch size while
`request.total_n_traj` is the complete per-point ensemble size. Retained
estimates must cover every payload held through finalize, fixed metadata/arrays
repeated per batch, and conservative concatenation space. Do not also count the
same host arrays as invocation memory.

### Scan-Aware Engines

The scheduler passes scan and runtime services through `ExecutionContext`.
Engines own the numerical strategy; core does not expand the grid into jobs.

```python
from qphase.core.scan import execute_pointwise

def run(self, input_data=None, *, context=None):
    grid = None if context is None else context.parameter_grid
    if grid is None:
        return self.solve_one()

    # Use a resource-specific tile/batch strategy, or the core helper.
    rows = execute_pointwise(
        grid,
        self.solve_point,
        context=context,
        chunk_size=16,
    )
    return MyDatasetResult.from_points(grid, rows)
```

A scan result should implement `DatasetResultProtocol`: named `axes`, logical
`shape`, `point_view(index)`, and `save_dataset(path, layout,
shard_target_bytes)`. This lets downstream jobs use `dataset` or lazy `map`
input without exposing internal tiles as scheduler jobs. Engines may also read
resource hints, report progress, check cancellation, and save completed chunks
through the context.

Do not add a generic core planner for a resource-specific algorithm. If the
engine can fuse trajectories, run batched Newton, or schedule model-specific
tiles, keep that policy in the resource package and treat `ParameterGrid` as the
portable input contract.

### Subplugin Slots

A plugin may expose a recursively validated child selection without turning the
child into a scheduler job. Keep child implementations in a flat reusable
registry namespace and declare their relationship in the parent manifest:

```python
from qphase.core.protocols import PluginManifest, SubpluginSlot

class SpectrumAnalyser:
    manifest = PluginManifest(
        subplugins={
            "estimator": SubpluginSlot(
                namespace="spectral_estimator",
                cardinality="one",
                default="periodogram",
                protocol="my_package.base:SpectralEstimator",
            )
        }
    )

    def __init__(self, config, *, subplugins=None):
        self.config = config
        self.estimator = subplugins["estimator"]
```

The YAML slot contains exactly one selected implementation:

```yaml
analyser:
  spectrum:
    estimator:
      welch:
        nperseg: 4096
```

Each child remains a normal plugin with `name`, `description`, and
`config_schema`. Core performs cardinality, schema, protocol, cycle, and depth
validation before constructing the parent. Parents must not call the registry
again. Child plugins do not own job directories, artifacts, progress streams,
or scheduler DAG nodes.

---

## 3. Registration

Plugins can be registered via two mechanisms:

### A. Local Registration (Development)
Create a `.qphase_plugins.yaml` file in your project root. This maps the plugin namespace and name to the Python class path.

```yaml
model.my_model: "plugins.my_physics:MyModel"
analyser.my_analyser: "plugins.my_analysis:MyAnalyser"
```

### B. Package Registration (Distribution)
If distributing the plugin as a Python package, use standard entry points in `pyproject.toml`.

```toml
[project.entry-points.qphase]
"model.my_model" = "my_package.models:MyModel"
"analyser.my_analyser" = "my_package.analysis:MyAnalyser"
```

## Online SDE Observer Plugins

An online observer inherits `qphase_sde.observer.Observer`, declares a strict
`config_schema`, and implements `initialize`, `observe`, and `finalize`.
`observe` returns either `None` or an `ObserverDecision`; it must not return
plugin-specific action strings or require the SDE engine to inspect its result
fields. The observer also owns `merge_payloads` and `split_payload`, normally by
declaring `per_trajectory_keys` and `invariant_payload_keys` on the base
implementation. Override `_finalize_group_payload` when aggregate counters must
be recomputed after either trajectory-batch merging or fused-scan splitting.

Observers may use backend array operations on the live state but must not
mutate it or consume RNG. Keep device-to-host transfers limited to event-size
payloads. Child-specific error details belong in `ObserverDecision.details`;
the engine wraps them in the generic `ObserverTriggeredError`.

## Optional: Kernelized Terms for CuPy

For models that are evaluated many times per time step, you can provide an optional **fused drift+diffusion kernel** that the SDE integrator will use when the active backend is CuPy. This is purely optional: if the kernel is not available or the backend is not CuPy, the integrator falls back to the standard `drift`/`diffusion` methods.

### Protocol

Add two optional methods to your model class:

```python
def has_kernelized_terms(self, backend: BackendBase) -> bool:
    """Return True if a fused kernel is available for *backend*."""
    return str(backend.backend_name()).lower() == "cupy"

def kernelized_terms(
    self, y: Any, t: float, params: dict[str, Any], backend: BackendBase
) -> tuple[Any, Any]:
    """Return (drift, diffusion) for the whole ensemble in one call."""
    ...
```

* `has_kernelized_terms` should be conservative: return `False` unless the kernel has been tested for the active backend.
* `kernelized_terms` receives the full state ensemble `y` of shape `(n_traj, n_modes)` and the model parameters. It must return drift and diffusion tensors with the same shapes as `drift()` and `diffusion()` would.
* Parameters may be scalars or per-trajectory arrays (for batched scans), so the kernel wrapper must broadcast them to shape `(n_traj,)` before launching.

### Reusing the Kernel Cache

Model-specific CUDA compilation and caching belongs beside the model kernels,
not in `qphase_sde`. The workspace models provide
`models.kernels.cupy_utils.compile_cached_kernel`, which caches by name, dtype,
compiler options, and source hash for the current process.

```python
from models.kernels.cupy_utils import compile_cached_kernel

def kernelized_terms(self, y, t, params, backend):
    import cupy as cp
    import numpy as np

    n = y.shape[0]
    rdtype = y.real.dtype
    if rdtype == np.float32:
        source = _MY_SOURCE.replace("$T$", "float").replace("$CT$", "float2")
        ctype = "complex<float>"
    else:
        source = _MY_SOURCE.replace("$T$", "double").replace("$CT$", "double2")
        ctype = "complex<double>"

    kernel = compile_cached_kernel("my_model_terms", ctype, source)

    # Broadcast scalar parameters to per-trajectory arrays.
    p = cp.full((n,), float(params["kappa"]), dtype=cp.float64)

    drift = cp.empty_like(y)
    diffusion = cp.zeros((n, n_modes, n_noise), dtype=y.dtype)
    kernel((blocks,), (threads,), (y, p, n, drift, diffusion))
    return drift, diffusion
```

Keep kernel implementations under the integration-scheme namespace. See `models/kernels/euler_maruyama/vdp_2mode.py` for a complete example.

For an integration-specific fused step or chunk, implement a
`ModelKernelPlugin` and register it from the model's `kernel_plugins()` method.
Declare `scheme`, `backend_name`, and the supported `operations` (`step`,
`step_chunk`, or `terms`). This keeps CUDA formulas model-owned while the SDE
integrator consumes one stable capability interface.

A RawKernel wrapper must define output ownership and stream completion. In
particular, it must not return while a caller-visible cached output or a noise
buffer that the engine may recycle can still be written or read on an
untracked stream. Use the active CuPy stream consistently and establish a
completion boundary before returning whenever the surrounding buffer protocol
cannot carry a CUDA event. Test both isolated launches and `step -> chunk`
call order; passing only a single kernel comparison does not detect reuse
races.

### Numerical implementation versions

A workspace model has no distribution version to bump. The identity a
checkpoint records for it is the SHA-256 of the module that defines the model
class (`qphase_sde.runtime.resume.source_fingerprint`), so a numerical change
in a **kernel module the model imports** is invisible to the resume check while
the model file is untouched. Declare the version of the fused numerical path in
the model class, inside that fingerprinted file:

```python
class KerrFull3ModeModel(Kerr3ModeModel):
    numerical_implementation_version: ClassVar[str] = "cayley-schur3-v2"
```

Rules that go with it:

* Bump the string whenever the external kernel behaviour of that model changes
  (a new solver, another operation order that moves the rounding, a changed
  noise convention). Editing the file is what invalidates the old snapshots;
  the string documents what changed.
* Declare it in the model module, never in the kernel module and never as a
  user-settable config field.
* Changing the string (or any other line of that file) conservatively
  invalidates the checkpoints of the model's *other* integration paths too.
  That cost is accepted: the alternative is a resume that silently computes
  with a different numerical path.
* Resume stays strictly version-matched. There is no compatibility list,
  migration or force option, and an old snapshot stays readable: it is refused
  before any integration or product is produced, without being rewritten.

### Private replacement points

An algebra change inside one provider is a private matter of that provider.
`models/kernels/cayley_maruyama/_schur3.py` is one such private helper: the
three-mode complex Schur-complement reduction shared by `kerr_full_3mode` and
`collective_loss_kerr_3mode`. A qpsgen-backed provider replaces only the
generated advance body through `QPSGenCayleyCuPyKernel._schur_hook`; every
other model keeps the generated physics and its pivoted elimination unchanged.

Such a path never trades correctness for speed:

* the reduction is taken only while the amplification of one rounding unit
  stays below `eps**(1/4)` (the block determinant at preparation, the Schur
  complement at every step);
* outside that range the *same* equation is solved from the *same* state and
  noise with partial pivoting — never by clipping a denominator, redrawing
  noise or lowering the precision;
* a system that is singular after pivoting still divides by zero and yields the
  non-finite state the runtime refuses — with or without `max_state_norm`, and
  at the end of the batch whether the batch reached its nominal last step or an
  observer or adaptive clock ended it earlier — before any product exists;
* the guards, their thresholds and the fallback are covered by directed tests
  with a conditioning-aware tolerance, stated before the results are measured.
