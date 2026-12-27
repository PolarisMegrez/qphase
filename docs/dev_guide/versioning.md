---
description: Public interfaces, data compatibility and workflow migration in QPhase 2.0
---

# QPhase 2.0 compatibility and migration

## Supported interfaces

For 1.x results, keep the original release and runtime environment. QPhase 2.0
does not include a 1.x migration command. Check the schema identifiers in
each artifact independently of the package version. Loading an artifact
leaves the source files unchanged.

The public distributions are `qphase`, `qphase-sde` and `qphase-viz`.
CAM is a workspace package. The repository's `models/` directory supplies
project plugins separately. Reproducing a run requires the corresponding
models, workflow, input data, plugin versions and numerical environment.

| Audience | Supported in 2.x |
|---|---|
| Researchers | Documented CLI commands and options, `qphase.workflow/2` Job and input declarations, documented SDE and Viz configuration, and the public product and artifact operations below |
| Python applications | Documented project discovery, `qphase.core.workflow.load_workflow`, `SchedulerService` planning and execution, and documented `Scheduler.run` arguments and result semantics |
| Plugin authors | The [plugin protocols](protocols.md), [resource declarations](resource_packages.md), declared configuration schemas and `qphase` entry points such as `engine.*`, `backend.*`, `analyser.*` and `visualizer.*` |

Internal queue records, compiled request payloads, planner objects, cache
layouts and kernel implementations may change. Edit the Workflow declaration
and compile it again, or use the service to revise an eligible pending Job.
Compilation snapshots the declaration. A post-compilation edit to the
original document cannot update a submitted task. Use a trusted project
for the local GUI because project plugin code can load in its process.

Use `qphase.data.load_products`, `load_bundle` and `save_products` with
the documented Dataset and Artifact contracts. A restored bundle copied
unchanged keeps its ID. Saving a selected scan point creates a new identity
and records the published source as a parent. If a reference points to a
replaced artifact, reopen an original copy or use a new reference from the
replacement. Supply an appropriate bundle adapter to publish a derived
selection whose private descriptor needs rewriting.

For aligned inputs, declare the parameter coordinate and backing variable
in the same units across products. Use `1` for a known dimensionless quantity.
Convert units explicitly before comparing grids. Recompute dependent
uncertainties before publishing statistics for a reduced sample population.
Trajectory plots require physical time coordinates and the field amplitude
on the selected variable. The low-level SDE types `State` and `TrajectorySet`
are developer utilities. Archive results through the Artifact interface.
## Streaming and checkpoint migration
### Streaming and restart migration

- Replace `save_stride` with `analysis_stride` for the analysis grid. Replace
  `keep_traj` with `trajectory_output: null` to omit trajectories, or e.g.
  `trajectory_output: {stride: 8}` to publish every eighth integration step.
  Set both strides explicitly to preserve a shared sampling grid.
- Remove `stream_analysis`. Choose `time_streaming` from `"off"`, `"auto"`
  and `"required"` according to consumer capabilities. Use SDE's registered
  `multitime_observable` and `trajectory_statistics` analysers directly.
- For workspace estimates, replace `AnalyserWorkspaceRequest.n_record_modes`
  with `n_channels` for the resolved input. Plan readers should use the
  arithmetic `snapshot_grid` in place of `snapshot_boundaries`.
- Reopen published results independently of checkpoints. Resume requires
  matching plugin versions, numerical identities and protocol checks.
  Keep the original environment for old `chunk-N.pkl` checkpoints.
  CuPy supports batch replay. Exact time snapshots require NumPy and
  compatible consumers and observers. See the [SDE engine](../api/qphase_sde/engine.md).

## Migrating PSD and Allan measurements

When upgrading an SDE workflow, update both the measurement settings and the
input bindings. The analysers reject removed configuration keys. If you
read product metadata, update the producer attribute and check variable units.

1. **PSD/Allan `measurement` union.** `PsdAnalyserConfig` and
   `AllanVarianceConfig` dropped the top-level `kind`/`modes` keys in favour of
   a strictly discriminated `measurement` union. PSD takes
   `measurement: {complex_field: {channels, representation, orientation?}}` or
   `measurement: {sampled_scalar: {channels, ...}}`; Allan takes
   `measurement: {phase_frequency: {channels, orientation, amplitude_floor, min_independent_windows}}`
   or `measurement: {sampled_scalar: {channels, min_nonoverlap_pairs}}`. All
   phase-only knobs (`orientation`, `amplitude_floor`,
   `min_independent_windows`) moved into the `phase_frequency` variant; the
   `sampled_scalar` variants are `extra="forbid"` and reject `orientation`.

   ```yaml
   # before
   analyser:
     psd: {modes: [0], kind: complex, orientation: phase_decreasing}
     allan_variance: {modes: [0], min_independent_windows: 4}

   # after
   analyser:
     psd:
       measurement:
         complex_field:
           channels: [0]
           representation: complex
           orientation: phase_decreasing
     allan_variance:
       measurement:
         phase_frequency:
           channels: [0]
           min_independent_windows: 4
   input_bindings:
     psd: {signal: input.trajectories}
     allan_variance: {signal: input.trajectories}
   ```

2. **Requirement `trajectories` renamed to `signal`.** The typed input
   requirement of both analysers is now named `signal`, so a workflow must bind
   it explicitly:
   `input_bindings: {<analyser_label>: {signal: input.trajectories}}`.
3. **`source_analyser` renamed to `producer_analyser`.** The typed-product
   attribute (and provenance entry) written by `assemble_typed_product` uses
   the new key everywhere; consumers reading `attributes["source_analyser"]`
   must switch to `producer_analyser`.
4. **Typed products carry per-variable units.** `assemble_typed_product`
   gained a `variable_units` parameter, and the spectral analysers annotate
   every numeric leaf at the product boundary. The sampled-scalar PSD variables
   `psd`, `psd_std` and `psd_sem` all carry `<value-units>^2/inverse_time`
   (`1/inverse_time` when the source observable is dimensionless);
   sampled-scalar Allan variance, SEM and per-trajectory leaves carry
   `<value-units>^2` (`1` when dimensionless). Phase-path variance leaves
   declare `inverse_time^2` and the mean-frequency leaves `inverse_time`.
   Source units `"1"` and `""` both normalise to the documented dimensionless
   form. Spectral PSD products expose `convention`, and complex-field products
   additionally `representation`, as top-level attributes.
5. **`kind: modular` removed.** The magnitude PSD of the complex field is
   `representation: magnitude` inside `measurement.complex_field`.
