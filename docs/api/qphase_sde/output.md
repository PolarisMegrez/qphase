---
layout: default
title: Output Formats
parent: qphase_sde
grand_parent: API Reference
nav_order: 5
---

# Output Formats

The SDE engine produces one logical result per job: an `SDEDataBundle` of named, typed data products (trajectories plus analyser products). A scan is one bundle whose products carry named parameter axes; `point_view(index)` yields lazily backed per-point views.

## Artifact directory

Each saved SDE job writes one Artifact v4 directory:

| Entry | Description |
| :-- | :-- |
| `artifact_manifest.json` | Validated manifest (`qphase.artifact/4`): full product schemas, the `sde.bundle/1` bundle descriptor (scan grid, product roles), provenance, and per-variable payload references. |
| `<stem>.npz` | `storage_layout: single`: one file per product holding every variable as a declared key. |
| `<stem>__<variable>.npz` / `<stem>__<variable>__<NNNN>.npz` | Default/sharded layout: one `"data"` key per file, variables split into byte-bounded chunks. |

Payload arrays are stored in native dtypes — restoring never needs
`allow_pickle`. Load it from Python:

```python
from qphase.data import load_bundle

bundle = load_bundle("runs/2026/08/<session-id>/sim")
psd = bundle.products["psd"]      # lazily backed; no payload read yet
point = bundle.point_view((0,))   # per-scan-point view of the bundle
```

## PSD output

The `psd` analyser stores:

*   `axis` — frequency or angular-frequency vector.
*   `psd` — mean PSD values per mode.
*   `psd_std` / `psd_sem` — cross-trajectory sample standard deviation and standard error.
*   `orientation` and its defining formula fields — the sign convention of the
    frequency axis. Missing orientation metadata is a producer/schema error and
    the consumer rejects the product.

For a scan, the PSD product carries the named scan axis of the logical SDE
bundle. A downstream `mode: analyze` job consumes that bundle once with the
`lorentz_fitter` analyser.

With `storage_layout: sharded`, the same logical dataset is split into bounded
chunk files under one job directory. The manifest records the chunk layout and
the `npz/3` storage adapter id; `qphase.data.load_bundle` restores the full
bundle lazily regardless of the physical layout.

## Lorentz fit output

`lorentz_fitter` persists one typed statistics product (named after the analyser
label) whose fields hold one fit row per scan point — columns are described in
[Analysers](./analyzers.md) — plus the merged PSD and PSD-SEM traces aligned with
the reference frequency axis. No side files are written; load it with
`qphase.data.load_products(job_dir)`.

## Band-limited carrier output

`band_limited_carrier` persists three auditable typed products (`carrier`,
`carrier.candidates`, `carrier.platforms`):

*   `carrier` — local resolution status plus the separately tracked scan
    carrier. A local or tracked frequency may be `NaN` when the data do not
    support a unique platform.
*   `carrier.candidates` — every bandwidth/lag fit, including phase residual,
    frequency drift, decay rate, lag bounds, and rejection reason.
*   `carrier.platforms` — every frequency platform retained before scan-level
    path tracking, including support and score.

The reported diagnostic uncertainty is conditional estimator sensitivity, not
a trajectory SEM. The product metadata states this explicitly.

In ridge-conditioned mode, all three products additionally carry
`ridge_candidate_index`, `ridge_retention_tier`, ridge-center uncertainty,
nearest-ridge bandwidth limits, `ridge_carrier_correction`, and
`ridge_conditioned_uncertainty_upper`. There can be several rows per scan point.

`finite_delay_carrier` persists a typed `carrier` product with one row per scan
point, readout, and detector rate. Each row contains the measurement name and
kind, direct detector carrier, its zero-delay SDE limit, finite-delay
correction, coherent weight, and numerical lag range.

`spectral_ridge` persists two typed products: `ridge` holds one selected ridge
per scan point and readout, `ridge.candidates` the complete scale-supported
candidate set. Selected rows include peak frequency, local and scale
uncertainty, curvature diagnostics, PSD-SEM confidence bounds, relative-height
plateau bounds, competing-ridge ambiguity bounds, path-selection index, and
status. Candidate rows additionally contain `retained_for_association`,
`retention_tier`, `tracking_path_ranks`, and `tracking_best_cost_delta`.

## Allan output

`allan_variance` remains inside the logical SDE dataset. It stores overlapping
and non-overlapping Allan variance, per-trajectory estimates, SEM, and valid
window counts, but not the original complex trajectories when
`trajectory_output` is null. The downstream `allan_scaling` analyser persists one typed product with
two parts:

*   `rows` — one row per perturbation with the detected white-FM tau range,
    `tau * sigma_A^2`, SEM, effective non-overlapping window count, mean angular
    frequency, and gate status.
*   `summary` — selected common tau/epsilon windows, pure-power Allan fit,
    frequency-response fit, bootstrap interval, normal-form expectations, and
    explicit gate failures.

Distribution and polar-distribution results are typed products of their own
analysers; `lorentz_fitter` no longer merges them into NPZ/PKL exports.

For details on the Session and Job directory layout, see [User Guide: Output](../../user_guide/output.md).
