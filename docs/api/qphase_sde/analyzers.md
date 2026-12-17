---
layout: default
title: Analysers
parent: qphase_sde
grand_parent: API Reference
nav_order: 4
---

# Analysers

Analysers run after the SDE integration loop; their payloads become named products of the job's `SDEDataBundle`. They can also be invoked in `mode: analyze` for post-processing.

The analyser key is an instance label. To run one implementation more than
once, configure `{plugin, config}` explicitly:

```yaml
analyser:
  raw_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [0, 1], representation: complex}
  mode_2_psd:
    plugin: psd
    config:
      measurement:
        complex_field: {channels: [2], representation: complex}
input_bindings:
  raw_psd: {signal: input.trajectories}
  mode_2_psd: {signal: input.trajectories}
```

Project defaults are keyed by implementation (`psd`); instance config is keyed
by label and overrides those defaults. Labels must be non-empty strings, cannot
contain `.`, and cannot be `input`. Graph bindings, progress stages, publish
declarations, and default product names use the label.

## `psd`

Estimates the power spectral density (PSD) of selected channels. The required
`measurement` key selects exactly one measurement variant: `complex_field`
for the recorded complex field (selected by physical mode index), or
`sampled_scalar` for a real sampled-observable product (selected by channel
name).

### Configuration

```yaml
analyser:
  psd:
    measurement:
      complex_field:
        channels: [0]
        representation: complex
        orientation: phase_decreasing
    expected_freq_max: 0.34
    estimator:
      periodogram:
        window: null
  peaks:
    scan_param: omega_a
    finder:
      scipy: {}
input_bindings:
  psd: {signal: input.trajectories}
```

| Key | Type | Description |
| :-- | :-- | :-- |
| `measurement.complex_field` | variant | Complex-field PSD. `channels` lists the physical mode indices; `representation` is `complex` for the field itself or `magnitude` for `|alpha|`; the optional `orientation` sets the positive-frequency convention (`phase_decreasing` maps `exp(-i*omega*t)` to `+omega`; `phase_increasing` preserves the forward-FFT axis). |
| `measurement.sampled_scalar` | variant | One-sided PSD of a real sampled-observable product. `channels` lists observable channel names; `detrend` is `none` (default) or `constant`. This variant is `extra="forbid"` and has no `orientation` key — signed frequency orientation belongs to the complex-field path only. |
| `expected_freq_max` | `float \| None` | Optional largest expected frequency magnitude in output-axis units. Analysis fails when it reaches the Nyquist limit. |
| `estimator` | child selection | Exactly one of `periodogram`, `welch`, or `multitaper`. |

Estimator comparison:

| Estimator | Child fields | Resolution and cost |
| :-- | :-- | :-- |
| `periodogram` | `window` | Uses the full saved duration; highest frequency resolution and largest per-trajectory FFT. |
| `welch` | `window`, `nperseg`, `noverlap`, `nfft` | Lower variance and bounded segment FFT memory; physical resolution is set by `nperseg * sample_dt`. `nfft > nperseg` only interpolates bins. |
| `multitaper` | `nw`, `k_tapers` | Full-duration resolution with taper averaging; additional FFT work per taper. |

All three support online aggregation across trajectory batches. The selected
estimator is a child plugin of `analyser.psd`, so it is discoverable with
`qphase list --parent analyser.psd` and queryable with
`qphase config schema analyser.psd/estimator.welch`.

### Input requirement and typed product

The analyser declares one typed input requirement named `signal`; a simulation
job binds it explicitly to the retained trajectory product with
`input_bindings: {<label>: {signal: input.trajectories}}`. For `complex_field`
the requirement accepts the complex field-amplitude time-series product (the
`alpha` variable); the legacy `kind: modular` form is expressed as
`representation: magnitude`. For `sampled_scalar` it requires a real
`sampled_observable` time-series product with dims
`(scan?, trajectory, time, channel)`, a float64 `value` variable and an int64
`valid_length` censoring variable — typically the output of an upstream
observable transform.

In the sampled-scalar product the `psd`, `psd_std` and `psd_sem` variables all
carry units `<value-units>^2/inverse_time` (`1/inverse_time` when the source
observable is dimensionless), and the spectral attributes read
`orientation: unsigned` and `sidedness: one_sided`. The complex-field product
declares the same units on all three leaves, derived from the source `alpha`
variable units (`1/inverse_time` when `alpha` carries none). Both paths expose
`convention` as a top-level attribute; the complex-field product additionally
exposes `representation`.

### Frequency axis

The estimator first uses the standard NumPy/CuPy forward DFT. For the
`complex_field` measurement the reported frequency grid then applies the
selected orientation (sampled-scalar spectra are one-sided and unsigned, so no
sign convention applies there):

```text
omega_fft = np.fft.fftfreq(n_saved, dt * analysis_stride) * 2 * pi
phase_decreasing: omega = -omega_fft, reordered increasingly
phase_increasing: omega = +omega_fft, reordered increasingly
```

`phase_decreasing` is the default QPhase convention. It corresponds to the
quantum-optical emission-spectrum definition
`S(omega) = integral C(tau) exp(+i*omega*tau) d tau` for
`C(tau) = <a^dagger(t) a(t+tau)>`, and therefore maps
`a(t) ~ exp(-i*omega0*t)` to the positive carrier `+omega0`.
`phase_increasing` is available for generic signal processing and exact
reproduction of the raw forward-FFT axis. Orientation changes neither PSD
normalization nor linewidth or integrated power.

Every typed spectral product must declare its orientation. Missing orientation
metadata is a producer error and analysis fails; no FFT-orientation fallback is
applied.

For concise input, `physical` is accepted as an alias of `phase_decreasing`,
and `fft` as an alias of `phase_increasing`. These are config-only aliases:
serialized configuration and result metadata always use the canonical names.
Here `physical` means the QPhase default, not a claim of a universal convention.

For a narrow peak, choose `analysis_stride` so the Nyquist frequency is well above the peak.
For angular-frequency conventions, `omega_Nyquist = pi / (dt * analysis_stride)`.
Increasing `t1` improves resolution `2*pi/t1` but does not increase this bandwidth.
Set `expected_freq_max` to turn an otherwise silent aliasing error into an explicit
configuration failure.

### Output payload

The analyser stores:

*   `axis` — frequency or angular-frequency axis.
*   `psd` — mean PSD for each requested mode.
*   `psd_std` — sample standard deviation across trajectories (`ddof=1`).
*   `psd_sem` — standard error of the mean, `psd_std / sqrt(n_traj)`.
*   `uncertainty` — metadata identifying `psd_sem`, the independent unit, and sample count.
*   `orientation`, `positive_frequency_time_dependence`, and `spectrum_kernel`
    — explicit frequency-sign metadata.

`lorentz_fitter` propagates the same metadata to its result and adds an
`orientation` field to each fit row of its typed product. It rejects inputs that
mix the two orientations instead of silently fitting incompatible axes.

For Welch and multitaper estimates, segments or tapers are averaged within each
trajectory first. The uncertainty is then computed across trajectories, so
correlated segments are not counted as independent samples. With one trajectory,
`psd_std` and `psd_sem` contain `NaN` and uncertainty is marked unavailable.

`analyser.peaks` publishes detected positions and intensities as a typed grouped
candidate table. PSD never embeds peak fields in its metadata.

## `coherence_carrier`

Estimates the carrier of a fixed experimental readout from its short-delay
first-order coherence. It runs with the simulation, supports trajectory
batching, and does not save trajectories when `trajectory_output: null`:

```yaml
analyser:
  coherence_carrier:
    modes: [0]
    include_trace: true
    channels:
      bright: ["0+0j", "0.70710678+0j", "0.70710678+0j"]
    polynomial_order: 2
    minimum_lag_points: 4
    maximum_lag_points: 12
```

For a positive-semidefinite readout matrix `W`, the estimator uses

```text
C_W(tau) = mean(alpha(t)^dagger W alpha(t + tau))
omega_W = orientation_sign * Im[C_W'(0+) / C_W(0)].
```

`modes` creates bare-mode projectors, `include_trace` uses `W=I` on the
recorded-mode subspace, and each
fixed coherent channel `c=l^dagger alpha` uses `W=l l^dagger`. Channel vectors
are indexed by physical mode and use the same convention as the CAM
`coherence_pole_spectrum` postprocessor. All modes with nonzero channel weights
must be listed in `engine.sde.record_modes`. Record every model mode when the
SDE trace is intended to match the full CAM trace.

This observable has a direct CAM correspondence. For the drift
`d alpha/dt = -i H(R) alpha + noise`, stationarity and the CAM moment closure
give

```text
C_W'(0+) = -i Tr[W H(R) R].
```

With the default `phase_decreasing` orientation, the reported value therefore
reduces to the generalized Rayleigh quotient

```text
Re Tr[W H(R) R] / Tr[W R].
```

The implementation computes only a small number of short-lag correlations. It
fits nested local phase polynomials constrained to pass through zero delay and
selects the largest window consistent with shorter windows in trajectory
jackknife uncertainty units. The point estimate is always formed from the
ensemble correlation ratio; per-trajectory quantities are used only for the
jackknife. Outputs include frequency and SEM, `recorded_modes`, the readout
matrices in that basis, the selected lag, all nested
candidate estimates, phase residuals, first-lag coherence, and a Nyquist
fraction diagnostic.

The estimator does **not** identify a long-time pole or a linewidth and does
not assume a Lorentz profile. It requires stationary sampled trajectories,
adequate short-delay resolution, and a readout with positive intensity. A high
`nyquist_fraction`, unstable nested windows, or low first-lag coherence means
the saved sample spacing should be reduced. The result is an operational
finite-bandwidth first-order-coherence carrier; it is not guaranteed to equal
the center of every peak when several spectral components coexist.

**Time streaming.** The reduction keeps, per trajectory and readout, the complex
correlation sum of every lag `0 .. maximum_lag_points` with its Neumaier
compensation term and the number of pairs each lag really received; the
trailing selection, phase fit, validity check and jackknife run once on the
complete ensemble. The lag set and the history depth are configuration
constants (`maximum_lag_points <= 256`), never the record length or a trial run
of the estimator, so the state is bounded by the readouts and the lags. Each
lag is normalized by **its own** valid pair count `S - lag` — the shared anchor
grid of the delayed-product observables is deliberately not imposed on the
correlation function — and the left sample is the conjugated one, so the phase
of `C_W` grows by `+omega` per lag. Because the pair counts are real, an early
stop only shortens every average and is accepted. A readout whose estimate
fails (zero intensity, a censored record) publishes a full-width row of `NaN`
candidates next to its `status` and `error` text instead of changing the
product shape.

## `band_limited_carrier`

Estimates the carrier of an experimentally filtered, long-time first-order
coherence from an existing PSD dataset. It is a downstream `mode: analyze`
plugin and leaves `coherence_carrier` unchanged:

```yaml
- name: carrier
  input: {from: sim, mode: dataset}
  engine:
    sde: {mode: analyze}
  analyser:
    band_limited_carrier:
      scan_param: omega_a
      readout: trace
      freq_min: -0.75
      freq_max: 0.2
      bandwidth_multipliers: [0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0]
      minimum_lag_span: 24.0
      max_phase_fit_rms: 0.05
      tracking_enabled: true
```

`readout` accepts a recorded physical mode or `trace`, the incoherent sum of
all recorded modal PSDs. The search interval is part of the measurement
definition and must isolate the carrier family from remote bands.

The estimator subtracts a robust baseline and uses the standard deviation of
the squared excess spectrum as its concentration scale. This scale equals the
HWHM for an ideal, untruncated Lorentzian. It generates nested cosine-tapered
passbands and reconstructs each filtered `G^(1)`. Within each bandwidth it
searches contiguous lag windows and accepts only phase-linear intervals whose
weighted residual and quadratic frequency drift pass configured gates. It then
identifies frequency platforms supported across a finite logarithmic bandwidth
span. No reference-width fallback is used: an unresolved point returns
`NaN` rather than an arbitrary candidate.

The local status is `ok`, `ambiguous_multiband`, or
`no_bandwidth_plateau`; individual candidates also record
`nonlinear_phase` and other failure reasons. `frequency` is populated only for
a unique local platform. The `carrier.candidates` product retains every
lag-filtered bandwidth estimate, while `carrier.platforms` retains all competing
local platforms.

When `tracking_enabled` is true, the analyser additionally follows supported
platforms through the ordered scan using local platform quality and
divided-difference curvature. It writes `tracked_frequency`,
`tracked_platform_index`, and `tracked_status` without replacing the local
fields. The path cost never uses CAM, a target exponent, or a theoretical
frequency. Missing platforms break the path; excessive curvature is reported
as `discontinuous_path` rather than forcing a connection.

`regression_std` is a HAC phase-regression uncertainty conditional on one lag
window. `bandwidth_std` is sensitivity within one accepted platform, not a
trajectory SEM. `diagnostic_uncertainty` combines these two conditional terms.
Formal sampling uncertainty still requires per-trajectory sufficient
statistics or repeated runs; the current PSD mean cannot reconstruct it.

The optional `center.spectral_ridge` mode applies the same lag-bandwidth tests
independently around every retained data-only ridge:

```yaml
band_limited_carrier:
  scan_param: omega_c
  readout: trace
  freq_min: -0.3
  freq_max: -0.1
  tracking_enabled: false
  center:
    maximum_neighbor_fraction: 0.45
    spectral_ridge:
      scan_param: omega_c
      readouts: [trace]
      minimum_prominence_fraction: 0.03
      tracking_path_count: 2
```

The ridge center is used as a coarse local-oscillator frequency before phase
unwrapping. Every retained ridge produces a separate result row. Passbands are
capped at `maximum_neighbor_fraction` of the nearest scale-supported ridge,
including candidates excluded from final association. When several
lag-bandwidth platforms remain, the platform nearest the data-only ridge center
is selected; no CAM or theoretical frequency is consulted.
`ridge_carrier_correction` is the fine phase-frequency correction to the ridge
center.

`ridge_conditioned_uncertainty_upper` conservatively adds the conditional
carrier diagnostic uncertainty and ridge-center standard deviation. It is an
upper diagnostic bound, not a trajectory-bootstrap SEM, because both terms come
from the same ensemble PSD.

## `spectral_ridge`

Extracts local PSD maxima without assuming a Lorentzian or using a model target.
The analyser constructs a one-dimensional Gaussian scale space, refines maxima
with local quadratic fits, groups maxima supported at multiple scales, and can
track one ridge across a parameter scan using only peak evidence and frequency
continuity.

```yaml
analyser:
  spectral_ridge:
    scan_param: omega_c
    readouts: [0, 1, 2, trace]
    freq_min: -0.3
    freq_max: -0.1
    tracking_gap_factor: 1.5
```

`tracking_gap_factor` is opt-in. It splits path tracking at an explicitly large
scan-axis gap, such as an omitted bifurcation point; leave it unset for general
irregular or logarithmic scans. Ridge selection never uses a CAM frequency.

Tracking retains the lowest-cost `tracking_path_count` data-only paths. A Huber
transition loss limits the influence of real rapid frequency motion. Strict
candidates satisfy the configured relative-height, scale-support, and curvature
thresholds; a high candidate belonging to a path within
`tracking_max_cost_delta` is marked `continuity_rescued`. If neither class is
available, exactly one highest-evidence `fallback_low_confidence` candidate is
retained. Candidate rows of the typed `<label>.candidates` product expose the
retention tier, path ranks, and best path-cost delta. These fields define
candidates available to downstream association; they do not use or imply a
model target.

The output separates local peak-location uncertainty, smoothing-scale drift,
curvature and curvature significance, a PSD-SEM confidence interval, and the
descriptive relative-height plateau. A separate ambiguity envelope spans all
scale-supported candidates whose peak height reaches `plateau_fraction` of the
strongest candidate; it is a model-selection diagnostic, not a confidence
interval. `frequency_bin_covariance: diagonal` uses
the usual asymptotic diagonal-bin approximation for an unwindowed periodogram;
`conservative` treats all frequency-bin errors as fully correlated. Trace SEM
always uses a conservative upper bound over recorded modes because cross-mode
PSD covariance is not saved.

## `finite_delay_carrier`

Computes a finite-bandwidth detector carrier directly from the complete saved
PSD. For the reconstructed first-order coherence `G(tau)` and detector rate
`kappa`, it evaluates

```text
Omega(kappa) = integral exp(-2*kappa*tau)
                 Im[conj(G) dG/dtau] dtau
               / integral exp(-2*kappa*tau) |G|^2 dtau.
```

```yaml
analyser:
  finite_delay_carrier:
    scan_param: omega_c
    readouts: [0, 1, 2, trace]
    detector_rates: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    maximum_lag: 4096.0
```

`readouts` evaluates several recorded bare modes and the incoherent trace in a
single dataset traversal. The singular `readout` field remains available for a
single selection. Coherent superpositions require cross-spectral information;
use the integration-time `coherence_carrier.channels` interface when the raw
trajectory is available.

This remains one operational detector observable when several poles interfere;
it does not select one pole or assume a Lorentzian. Increasing `kappa`
concentrates the measurement near zero delay, where direct SDE data approach
the exact SDE instantaneous coherence carrier. That limit need not equal the
CAM Rayleigh quotient when moment closure fails.

The corresponding CAM postprocessor uses the same rates and all closed-CAM
pole residues. Its zero-delay limit is exactly the generalized Rayleigh
quotient. The `finite_delay_carrier` typed product stores, per row, the detector
rate, carrier, measurement name and kind, instantaneous limit, finite-delay
correction, coherent weight, and numerical lag range. Sampling uncertainty is unavailable
from an ensemble-mean PSD alone.

## `coherence_matrix`

Computes the ensemble first-order coherence matrix

```text
R_ij = mean_trajectory,time(alpha_i * conj(alpha_j))
rho_R = R / Tr(R)
P_R = Tr(rho_R^2).
```

`P_R` is the purity of the normalized modal coherence matrix. It is not the
purity of the complete many-body quantum density operator.

```yaml
analyser:
  coherence_matrix:
    modes: [0, 1, 2]
    time_blocks: 8
    min_block_samples: 32
    time_chunk_samples: 8192
    confidence_level: 0.95
```

The output includes `matrix`, `normalized_matrix`, eigenvalues, `purity`,
effective rank, spectral entropy, principal-mode fraction, connected
covariance, and normalized first-order coherence. Matrix-element SEM is
computed across independent trajectory-level time averages. Purity uncertainty
uses a leave-one-trajectory-out jackknife and reports `purity_sem` and
`purity_ci`.

Contiguous `time_blocks` report matrices, purities, traces, and drift distances
for stationarity diagnostics. They are explicitly not treated as independent
samples. The analyser supports trajectory batching and can be used with
`trajectory_output: null`; only compact matrix statistics are retained.
`time_chunk_samples` bounds the backend workspace; the analyser does not
materialize a second full trajectory when selecting modes.

No phase-space ordering correction is applied. For Wigner trajectories the
payload therefore follows the raw amplitude convention used by the configured
model and CAM equations. A normal-order correction must be introduced through
an explicit model-aware analysis, not by silently subtracting `1/2` here.

All modes needed in `R` must be present in `engine.sde.record_modes`. Omit
`modes` to analyze every recorded mode.

**Time streaming.** The reduction keeps, per trajectory, the complex amplitude
sum and the complex matrix sum `alpha_i conj(alpha_j)` (each with a Neumaier
compensation term) plus the same matrix sum per statistical segment, and runs
Hermitian projection, normalization, spectrum and the purity jackknife once on
the complete ensemble. The state grows with the selected modes and the
segments, never with the record length; the block temporaries are bounded by
`time_chunk_samples` and the delivery capacity. The elements are `alpha_i
conj(alpha_j)` — the second factor is conjugated, so the off-diagonal phase is
`phi_i - phi_j`. Segmentation needs the final record length, so `time_blocks`
combined with a possibly early stop is a planning blocker and a truncated
stream is refused.

## `moment_statistics`

Computes c-number occupation moments from recorded complex amplitudes:

```text
n_i = |alpha_i|^2
G2_ij = mean_trajectory,time(n_i n_j)
g2_ij = G2_ij / (mean(n_i) mean(n_j)).
```

```yaml
analyser:
  moment_statistics:
    modes: [0, 1, 2]
    time_blocks: 16
    time_chunk_samples: 8192
```

The result contains modal occupations, fourth moments, all cross-mode
occupation products, covariances, normalized `g2`, trajectory-level SEM, and
contiguous-block stationarity diagnostics. `g2_sem` uses a
leave-one-trajectory-out jackknife. The analyser supports trajectory batching
and recomputes nonlinear ratios after merging all batches.

`time_chunk_samples` bounds temporary backend memory. The analyser never
materializes the complete `|alpha|^2` trajectory, so its workspace is
independent of the total observation length once that chunk size is reached.
No Wigner-to-normal-order correction is applied; the payload explicitly uses
the configured model's raw c-number convention.

## `quadratic_moments`

Computes moments of named real Hermitian quadratic observables

```text
x_o = alpha^dagger Q_o alpha - center_o
    = Tr[Q_o (alpha alpha^dagger - R_ref,o)].
```

```yaml
analyser:
  quadratic_moments:
    modes: [0, 1]
    max_order: 4
    time_blocks: 16
    time_chunk_samples: 8192
    observables:
      population_difference:
        matrix:
          - ["1+0j", "0+0j"]
          - ["0+0j", "-1+0j"]
        center: 0.0
      coherent_quadrature:
        matrix:
          - ["0+0j", "0.5+0.25j"]
          - ["0.5-0.25j", "0+0j"]
        reference_matrix:
          - ["1+0j", "0+0j"]
          - ["0+0j", "1+0j"]
```

Each matrix must be Hermitian and use the configured physical-mode order.
`center` and `reference_matrix` are mutually exclusive; a reference matrix is
converted to `center=Tr(Q R_ref)`. The result reports raw moments, central
moments, cumulants, trajectory-level raw moments, and contiguous time-block
summaries through `max_order` (at most four). Raw-moment SEM uses independent
trajectory time averages. Cumulant uncertainty uses a leave-one-trajectory-out
jackknife.

The analyser supports trajectory batching and recomputes cumulants only after
all batches have been merged. Its backend workspace is bounded by
`time_chunk_samples`, so it can be used with `trajectory_output: null` without
materializing a quadratic-observable time series. Time blocks diagnose drift
and are not treated as independent samples. No phase-space ordering correction
is applied.

**Time streaming.** The reduction stages the compiled matrices and centers once
per point on the backend the samples live on, maps every chunk through the same
quadratic form `Re(alpha^dagger Q alpha) - center` the `observable_transform`
uses (one shared numerics layer) and folds the raw moment sums of order
`1 .. max_order` per trajectory and per statistical segment. The centered form
removes a large direct current before the powers are accumulated, and the
accumulators are `float64` with Neumaier compensation whatever precision the
record carries. The state grows with the observables, the order and the
segments, never with the record length. Segmentation needs the final record
length, so an early stop is refused.

## `observable_transform`

Maps complex field trajectories to real sampled-observable time series

```text
y_o(t) = Re(alpha^dagger Q_o alpha) - center_o
```

through the same Hermitian quadratic mathematics `quadratic_moments` uses
(`qphase_sde.numerics.observable`); there is one evaluator, not two.

```yaml
analyser:
  observable_transform:
    units: "1"
    modes: [0, 1]
    observables:
      energy:
        matrix: [["1+0j", "0+0j"], ["0+0j", "1+0j"]]
      cross:
        matrix: [["0+0j", "0.5j"], ["-0.5j", "0+0j"]]
        center: 0.25
input_bindings:
  observable_transform:
    signal: input.trajectories
```

The output closes the `sampled_observable` template: the source scan /
trajectory / time axes and `valid_length` are mirrored, the channel axis indexes
the configured observables, and `channel_names`, `channel_units`,
`matrices_requested`, `matrices_used`, `centers`, `reference_matrices` and the
Hermitian residuals travel with the product. The transform declares no reducer,
so its output is legal batch-locally (consumed inside the same trajectory
batch) or when its consumers stay in the same batch; publishing it needs an
incremental writer.

**Time streaming.** The transform is block-local: `consume` maps one chunk to
one view for its successors, keeps no sample of the record and reports
`anchor_lag_samples = 0`, so every delivered sample produces its own observable
sample and a successor's anchor grid is numbered by physical sample index. Its
cross-chunk state is two counters and the staged observable definition; the
chunk temporaries are billed by the delivery capacity. The output dtype is the
real projection of the input stream dtype (`complex64 -> float32`,
`complex128 -> float64`) and a real input stream is refused by the declaration.
Publishing the intermediate series would need an incremental writer which V1
does not have, so the planner blocks it (`required` fails, `auto` falls back to
the materialized reference path).

## `multitime_observable`

Real sampled observables composed from delayed products of complex field
amplitudes:

```text
y_c(t_n) = sum_terms  scale * project_part( prod_factors alpha_mode(n + lag) )
```

```yaml
analyser:
  multitime_observable:
    units: "1"
    observables:
      phase:
        - factors:
            - {mode: 0, conjugate: true}
            - {mode: 0, lag: 1}
          part: angle
          scale: -1
      power:
        - factors: [{mode: 0, conjugate: true}, {mode: 0}]
```

Every channel is a sum of real terms. A term multiplies a non-empty list of
field samples, optionally conjugated, projects the product with `real`, `imag`,
`abs` or `angle`, and multiplies by a finite real `scale`. `mode` is a physical
mode index, `lag` a non-negative forward delay in sampled signal indices and
`conjugate` whether that factor enters conjugated. Defaults: lag `0`, part
`real`, scale `1`, units `"1"`. `angle` is the principal argument in radians
with the branch cut on the negative real axis (`arctan2`); a phase is never
unwrapped across anchors.

**Anchor grid.** All channels of one instance share one grid: with `S` valid
samples and a maximum lag `L` over *every* factor of *every* term of *every*
channel, anchor `n` runs from `0` to `S - L - 1` and reads the samples
`n .. n + L`. A left sample product and its forward difference therefore stay
aligned sample by sample, and the trailing `L` samples of a record form no
anchor. The output product is `sampled_observable` (`value` real, per-trajectory
`valid_length` = `S - L`, `channel_names`, `channel_units`, `anchor_convention`).

The published format keeps a channel's units in one variable, so channels of
different physical units need separate instances. The request is compiled once
into a fixed column selection and a vectorisable expression list; repeated
products (for example the left product shared by a value channel and its
difference) are evaluated once per window. Configuration is never interpreted as
code.

**Time streaming.** The transform is block-local and declares
`anchor_lag_samples = L` and `max_lookahead_samples = L`: the planner propagates
`S - L` anchors to its successors. The runtime owns the bounded history window
(`L + 1` samples); the transform keeps no sample of its own, emits each anchor
exactly once when its last needed sample arrives and needs no record-sized
memory, so `chunk_size < L`, an empty chunk and a first chunk without an anchor
are all legal. It does not need the final record length, so it accepts an early
stop (a stopped stream emits the anchors it completed). The transform itself
emits no typed product on the streamed path: its views are handed to its
successors, and publishing the series would need an incremental writer, which
V1 does not have — the planner refuses that and `auto` falls back to the
materialized path.

## `trajectory_statistics`

Per-trajectory, per-segment and ensemble statistics of real sampled channels:

```yaml
analyser:
  trajectory_statistics:
    channels: [phase, power]
    time_blocks: 4
    time_chunk_samples: 8192
    covariance: true
input_bindings:
  trajectory_statistics:
    signal: multitime_observable.multitime_observable
```

Exactly one source must be configured:

* `channels`: named real channels of an incoming `sampled_observable` time
  series (for example the product of `multitime_observable`). The channels are
  resolved by name, so the incoming channel order is irrelevant.
* `observables`: the same delayed-product request as `multitime_observable`,
  reduced directly from the field record. No time series is materialized, and
  the reduction keeps its own share of the maximum lag: with `S` samples and
  `L` the largest lag it reports `S - L` anchors.

Both paths emit the same product for the same record: same anchor grid, same
labels and units, same numbers.

**Output variables.** `per_trajectory_sum`, `per_trajectory_mean`,
`per_trajectory_integral` (sample sum times the *actual* sample interval `h`;
no trapezoidal endpoint weight), `block_mean` (trajectory, block, channel),
`block_count` (block), `ensemble_mean`, `ensemble_sem`, `n_samples`, `dt`, `t0`,
`n_traj`, and with `covariance: true` also `time_covariance` (trajectory,
channel, channel_2) and `ensemble_covariance` (channel, channel_2). A real scan
prepends the `scan` axis.

* **Segments** are contiguous over the whole valid sequence and cut at
  `floor(k * S_valid / time_blocks)`; `time_blocks` larger than the valid sample
  count leaves empty segments that report `block_count = 0` and `NaN`.
  `sum(block_count) == n_samples` always. Segments are never averaged against a
  neighbour of another length.
* **Integral** = sample sum x `h`, where `h` is the real spacing of the reduced
  stream (`dt` in the product).
* **`time_covariance`** is the per-trajectory covariance along time with the
  valid sample count as divisor (`ddof = 0`), accumulated by the pairwise merge
  of §7.3 (`n = n1 + n2`, `d = m2 - m1`, `m = m1 + d n2 / n`,
  `S = S1 + S2 + d dᵀ n1 n2 / n`) so the between-chunk mean difference is
  preserved instead of being averaged away.
* **`ensemble_sem`** and **`ensemble_covariance`** use the per-trajectory mean
  as one observation and `ddof = 1`; a single trajectory keeps `NaN` — an
  undefined ensemble error is never a zero.
* Sample counts are 64-bit integers, every accumulator is `float64` whatever
  precision the integrator runs in, and the accumulators are compensated sums
  (Neumaier) so a large DC offset with small fluctuations stays stable.

**Trajectory batching.** Batches are merged by global trajectory order; only the
per-trajectory rows are retained and the ensemble moments are recomputed on the
complete set after merging. Per-batch standard errors, covariances or nonlinear
ratios are never averaged.

**Checking a product.** Read `n_samples`, `block_count`, `channel_names` and
`dt` first, then compare with the record you reduced:

```python
stats = bundle.products["trajectory_statistics"]
samples = int(stats.handle("n_samples").materialize())
counts = stats.handle("block_count").materialize()
assert int(counts.sum()) == samples          # segment counts sum to the anchors
assert stats.handle("per_trajectory_sum").shape[1] == len(
    stats.attributes["channel_names"]
)
```

(`per_trajectory_sum` has dims `(trajectory, channel)`; the channel count is
`shape[1]` and the anchor count is `n_samples`.) For a transform product,
`valid_length` is the anchor count (`S - L`) and `channel_names` names each
channel; for one record, `per_trajectory_sum` of the reduction equals the
transform's `value` summed over time.

**Time streaming.** The reduction folds each chunk into the bounded sufficient
statistics of one trajectory batch (sums, per-segment sums and counts, optional
mean and scatter matrix) and emits its product once at the end. Two deliveries
counts are kept apart: the workspace of a block is bounded by
`time_chunk_samples` and the delivery capacity, not by the record length.
Segmentation needs the final record length, so the reduction declares
`requires_known_length`: an observer that may stop the batch early is a planning
blocker, and a stream that ends before its planned length is refused instead of
being published with segments that never matched it.

## `dist`

Computes marginal distributions of selected modes.

## `pdist`

Computes pairwise or higher-dimensional distributions for selected observables.

## `trajectory_diagnostics`

Computes time-domain diagnostics without assuming a Lorentzian or any other
spectral line shape. This is useful for separating nonstationarity,
trajectory-to-trajectory heterogeneity, loss of coherence, and phase-frequency
noise before interpreting a fitted PSD linewidth.

```yaml
analyser:
  trajectory_diagnostics:
    modes: [0]
    orientation: phase_decreasing
    block_durations: [100.0, 1000.0]
    coherence: true
    coherence_max_lag: 500.0
    allan: true
    allan_taus: null
    allan_points: 24
    allan_min_windows: 8
    amplitude_floor: 0.0
```

The same `orientation` contract as `psd` applies to phase-increment means and
complex block-spectrum peaks. Coherence arrays retain their complex time-domain
phase. Allan variances are invariant under a global frequency-sign reversal.

The payload contains `mode_results[mode]` with:

*   `block_statistics`: per-trajectory, non-overlapping block means of the
    complex amplitude, amplitude, power, and angular frequency.
*   `phase_increment`: per-trajectory mean angular frequency, largest saved
    phase step, and fraction of steps within 10% of the Nyquist phase boundary.
*   `coherence`: complex `g1`, normalized `g1`, and cross-trajectory SEM
    magnitude versus lag.
*   `allan`: overlapping phase-second-difference angular-frequency Allan
    variance, per-trajectory values, ensemble mean, and cross-trajectory SEM.

All configured durations are physical times and must align with the saved
sample interval `dt * analysis_stride`. Auto-selected Allan averaging times are
logarithmically spaced integer sample counts. The SEM treats trajectories as
the independent units; overlapping time windows do not inflate the sample
count.

A Lorentzian core with HWHM close to a soft-mode decay rate describes the
stationary recovery after stochastic perturbations. It is not, by itself, the
one-time relaxation from the configured initial condition. A nonzero engine
`t0` removes that initial transient before this analyser and the PSD run.

The first implementation materializes each supplied trajectory ensemble on the
host and does not provide online trajectory-batch aggregation. Use it for
reduced diagnostic jobs; streaming accumulation is reserved for a later phase.

## `allan_variance`

Computes focused angular-frequency Allan statistics when coherence and the
other trajectory diagnostics are not needed. Unlike `trajectory_diagnostics`,
this analyser supports trajectory batching and can be used with
`trajectory_output: null`:

```yaml
analyser:
  allan_variance:
    measurement:
      phase_frequency:
        channels: [0]
        orientation: phase_decreasing
        amplitude_floor: 0.0
        min_independent_windows: 4
    points: 40
    min_windows: 8
    transfer_chunk_samples: 8192
    device_chunk_trajectories: 16
input_bindings:
  allan_variance: {signal: input.trajectories}
```

The required `measurement` key selects exactly one variant:

| Key | Type | Description |
| :-- | :-- | :-- |
| `measurement.phase_frequency` | variant | Angular-frequency Allan of the complex field, selected by physical mode index in `channels`. All phase-path knobs live inside the variant: `orientation`, `amplitude_floor`, `min_independent_windows`. |
| `measurement.sampled_scalar` | variant | Allan variance of a real sampled-observable product, selected by observable channel name in `channels`; `min_nonoverlap_pairs` gates the non-overlapping block-mean estimate. This variant is `extra="forbid"` and has no `orientation` or `amplitude_floor` keys. |

`taus`, `points`, `min_windows`, `transfer_chunk_samples` and
`device_chunk_trajectories` remain top-level keys shared by both variants.
Like `psd`, the typed input requirement is named `signal` and is bound with
`input_bindings` (`input.trajectories` for the complex field, or an upstream
sampled-observable product for `sampled_scalar`).

`orientation` controls the reported per-trajectory mean angular frequency.
The Allan variance itself is unchanged because it is built from squared phase
second differences.
`allan_scaling` propagates the orientation to its rows, summary, and product
metadata, and likewise rejects a scan assembled from mixed orientations.

For each tau it reports both the established overlapping estimate and a
non-overlapping phase-second-difference estimate. The payload includes the
per-trajectory values, cross-trajectory SEM, actual valid non-overlapping
window counts, and the nominal windows per trajectory. "Independent" here
means that the time blocks do not overlap; colored dynamics may still correlate
adjacent blocks. Trajectory bootstrap is therefore preferred over treating all
blocks as exchangeable samples.

For the `sampled_scalar` measurement the non-overlapping adjacent block-mean
difference is the primary estimator (`sampled_scalar_variance`) and the
overlapping variant carries the `overlap_` prefix; adjacent pairs share one
block mean, so `min_nonoverlap_pairs` counts nominal, not independent, pairs.
Each variance variable of the typed product carries units
`<value-units>^2` (`1` when the source observable is dimensionless), and the
`<key>_sem` and per-trajectory leaves declare the same units. On the
phase-frequency path the variance leaves declare `inverse_time^2` and the
mean-frequency leaves `inverse_time`. The product attributes record
`measurement_model` (`phase_frequency` or `sampled_scalar`); a signed
`orientation` attribute exists only on the phase-frequency path.

On CuPy backends the analysis is device-native: trajectories are processed in
chunks of `device_chunk_trajectories` rows, and only the per-trajectory tau
tables and the final statistics are copied to the host. Phase is accumulated
in float64 on device regardless of the input precision, so complex64 long
records stay consistent with the host path. When the input is host-resident
(for example reloaded artifacts), modes are instead copied one at a time in
bounded `transfer_chunk_samples` blocks. Both paths preserve the Allan
definition while avoiding a simultaneous host copy of every recorded mode.

## `allan_scaling`

Consumes a logical SDE scan dataset in `mode: analyze`. It detects a long-time
white-FM region at every scan point, intersects those regions across contiguous
perturbation points, computes
`N_A = tau * angular_frequency_allan_variance`, and fits the background-free
law `N_A = C * abs(epsilon) ** (-q)`. Per-trajectory bootstrap supplies the
exponent interval. The phase-increment mean frequency is fitted separately as
`omega = omega0 + A * abs(epsilon) ** p`. A linear model is retained only as a
null hypothesis for resolving nonlinearity; no linear correction is included
in the power-law model.

```yaml
analyser:
  allan_scaling:
    scan_param: omega_c
    critical_value: 1.0
    mode: 0
    min_scaling_points: 5
    target_scaling_decades: 1.0
    normal_form: {n: 3, k: 1, m: 0, observable_order: 2}
```

For the normal form `epsilon**k * x**m + x**n = 0`, the expected frequency
exponent is `observable_order * k / (n - m)`. With regular projected white
noise, the expected Allan-intensity exponent is
`2 * (n - observable_order) * k / (n - m)`. Final `status: ok` requires
sufficient epsilon span, an acceptable Allan power-law fit, resolved frequency
nonlinearity, and agreement with configured normal-form exponents. The analyser
persists its `rows` and `summary` in one typed `allan_scaling` product. Legacy
`trajectory_diagnostics` payloads remain readable, but their independent
window counts are explicitly marked as estimated rather than measured.

## `lorentz_fitter`

Fits Lorentzians to PSD point views from a logical SDE scan dataset. It is a
downstream analyser intended for `mode: analyze`.

### Configuration

```yaml
analyser:
  lorentz_fitter:
    scan_param: omega_a
    mode: 0
    uncertainty: auto
    fit_window: [0.1, 0.2]
    freq_min: -0.1
    freq_max: 0.1
    clip_by_std: true
    clip_sigma: 10.0
    min_r2: 0.5
```

| Key | Type | Description |
| :-- | :-- | :-- |
| `scan_param` | `str` | Sweep parameter used to merge PSDs. |
| `mode` | `int` | Mode index to fit. |
| `uncertainty` | `auto \| required \| off` | `auto` propagates `psd_sem` when present and otherwise uses residual covariance; `required` rejects missing SEM; `off` always uses residual covariance. It never changes fit weights. |
| `fit_window` | `list[float] \| None` | Manual `[min, max]` frequency window. If `None`, the window is derived from `freq_min`/`freq_max` or peak search. |
| `freq_min` / `freq_max` | `float \| None` | Optional global frequency bounds. |
| `clip_by_std` | `bool` | Enable squared-PSD-weighted clipping to ignore distant tails. |
| `clip_sigma` | `float` | Clip frequencies farther than `clip_sigma * std` from the squared-weighted mean. |
| `min_r2` | `float` | Minimum acceptable `R^2`. |
| `min_peak_height` | `float \| None` | Minimum fitted peak height. |
| `max_linewidth` | `float \| None` | Maximum acceptable FWHM linewidth. |

### Output fields (fit rows)

| Column | Meaning |
| :-- | :-- |
| `scan_param` | Named scan axis read from the logical SDE dataset. |
| `center` | Lorentzian peak center (rad/s). |
| `center_std` | Standard deviation of the fitted center. |
| `linewidth` | Full width at half maximum (FWHM). |
| `linewidth_std` | Propagated standard deviation of `2 * gamma`. |
| `base` | Constant baseline. |
| `base_std` | Standard deviation of the baseline. |
| `amplitude` | Lorentzian amplitude. |
| `amplitude_std` | Standard deviation of the amplitude. |
| `peak_intensity` | `amplitude + base`. |
| `peak_intensity_std` | Standard deviation including amplitude/base covariance. |
| `R2` | Coefficient of determination. |
| `reduced_chi2` | Reduced chi-square when fitting with `psd_sem`; otherwise `NaN`. |
| `uncertainty_source` | `psd_sem_sandwich` or `residual_covariance`. |
| `status` | `ok` or `failed`. |
| `error` | Empty unless fitting failed. |
| `warning` | Diagnostics, e.g. std/FWHM mismatch. |

### Clipping rationale

PSD data often extends over a very wide frequency range determined by `dt`, while the peak is narrow. The analyser computes the mean and standard deviation of the frequency axis weighted by `(PSD - min(PSD))^2`, then drops samples outside `mean ± clip_sigma * std`. This removes irrelevant tails while keeping the peak and enough nearby continuum for a stable baseline estimate.

A warning is emitted when the squared-weighted `std` deviates from the Lorentzian expectation `std ≈ linewidth / 2` by more than a factor of 2, which can indicate multiple peaks or insufficient frequency resolution.

PSD uncertainty does not change the unweighted `curve_fit` objective or fitted
parameters. Instead, the fitter evaluates the Lorentzian Jacobian at the fitted
parameters and propagates `psd_sem` with a heteroscedastic sandwich covariance.
This treats frequency bins as independent; windowing, leakage, and finite
trajectory dynamics can correlate neighboring bins, so the reported values are a
diagonal input-covariance approximation rather than a complete spectral covariance
model.
