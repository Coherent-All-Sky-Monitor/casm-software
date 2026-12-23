# SVD Calibration Reference

## Overview

`svd_calibrate` takes a fringe-stopped result from `casm_vis_analysis` and
the full-triangle visibilities from `casm_io`, builds a per-channel Hermitian
visibility matrix, and extracts per-antenna complex gains via rank-1 SVD.

The central assumption is that the time-averaged, fringe-stopped visibility
matrix is approximately rank-1: V_ij = g_i * g_j*. The ratio sigma_1/sigma_2
(the two largest singular values) measures how well the data satisfies this
assumption per channel.

## Run a calibration

Use the UTC filename prefix of a solar observation, its matching
single-polarization layout and an active reference antenna. This example
averages 16 channels per solve, flags two frequency ranges in the saved NPZ
and writes a diagnostic PDF for rank-1 ratio, gain phase and gain amplitude.

```bash
casm-svd-calibrate --data-dir /path/to/visibilities --obs 2026-06-28-19:00:00 \
  --layout /path/to/layout.csv --source sun --ref-ant 5 \
  --threshold 5 --svd-mode phase-only --block-size 16 --fill-mode nearest \
  --rfi-mask-range 400 402 --rfi-mask-range 450 452 --min-alt 10 \
  --amp-weighting inverse-variance --output cal_weights.npz --plots diagnostics.pdf
```

Choose `--block-size 1` for per-channel solutions. `--fill-mode` accepts
`interpolate`, `nearest` and `zero`. `--svd-mode` accepts `phase-only`,
`cross-only` and `raw`. Use `--nfiles` to bound the number of files,
`--time-start` and `--time-end` for a time cut, and `--verbose` for console details.

Use the Python API to select a window across observations, fringe-stop it and
write an HDF5 product for `bf_weights_generator`.

```python
from casm_io.correlator import AntennaMapping, load_format, read_visibilities
from casm_vis_analysis.fringe_stop import fringe_stop
from casm_calibrator import SVDConfig, SVDMode, save_calibration, svd_calibrate

ant = AntennaMapping.load("/path/to/layout.csv").with_inactive([3])
data = read_visibilities(
    data_root="/path/to/observations", fmt=load_format("layout_64ant"),
    time_start="2026-06-28T19:00", time_end="2026-06-28T19:20", time_tz="UTC",
)
fs = fringe_stop(data, ant, ref_ant=5, source="sun", sign=-1)
cfg = SVDConfig(threshold=5, svd_mode=SVDMode.PHASE_ONLY, masked_band_strategy="zero")
cal = svd_calibrate(fs, ant, data=data, config=cfg)
print(f"{cal['flags'].sum()} of {cal['flags'].size} channels pass")
save_calibration(cal, "cal_weights.h5", n_time_averaged=int(fs["time_mask"].sum()))
```

For a smooth gain model, group adjacent channels and fit a polynomial across
valid subbands. Reuse `fs`, `ant` and `data` from the preceding example.

```python
smooth_cfg = SVDConfig(
    threshold=5, subband_size=32, smooth_order=3, fill_failed="smooth_fit",
)
smooth_cal = svd_calibrate(fs, ant, data=data, config=smooth_cfg)
print(smooth_cal["flags"].sum())
```

## Primary function

```python
svd_calibrate(fs, ant, *, data, config=None, time_mask=None) -> CalibrationResult
```

| Parameter | Type | Notes |
|-----------|------|-------|
| `fs` | dict (FringeStoppedData) | Output of `casm_vis_analysis.run_fringe_stop`. Provides `freq_mhz`, `time_unix`, `ref_ant`, `source`, `time_mask`, `freq_mask`. |
| `ant` | `AntennaMapping` | Active antenna set; respects `with_inactive` overrides. |
| `data` | VisibilityResult or dict-like | **Keyword-only, required.** Full-triangle visibilities from `casm_io.read_visibilities`. The `vis` key must be `(T, F, n_bl)` complex64. |
| `config` | `SVDConfig` or None | Defaults to `SVDConfig()` (threshold=4.0, PHASE_ONLY, per-channel). |
| `time_mask` | bool ndarray, shape (T,) or None | Restricts time average. Defaults to `fs['time_mask']` if present. |

`data` is keyword-only because the full-triangle array (N*(N+1)/2 baselines)
is structurally different from the ref+target subset carried on `fs`. Accepting
it positionally would make it easy to pass the wrong thing silently.

### Why fringe-stop before time-averaging

`svd_calibrate` builds the Hermitian matrix by fringe-stopping each baseline
toward `fs['source']` before time-averaging. Without this, the rotating
geometric phase washes out the source signal across the integration window and
sigma_1/sigma_2 collapses. This happens inside `_build_hermitian_matrix` and
is automatic when `fs['source']` is set.

### Reference antenna remapping

`svd_calibrate` maps `fs['ref_ant']` (an antenna ID) onto the 0-indexed
position in `sorted(ant.active_antennas())` and injects that as `ref_ant_idx`
in the config. Do not set `ref_ant_idx` manually in `SVDConfig` when calling
`svd_calibrate`; it will be overwritten. Set it only when calling
`SVDCalibrator.calibrate` directly on an externally-built matrix.

## SVDConfig

```python
from casm_calibrator import SVDConfig, SVDMode

cfg = SVDConfig(
    threshold=5.0,                       # recommended for strong cal sources
    svd_mode=SVDMode.PHASE_ONLY,         # solve for phase with unit amplitudes
    ref_ant_idx=0,                       # overwritten by svd_calibrate; set only for direct SVDCalibrator use
    block_size=1,                        # 1 = per-channel SVD (default)
    fill_mode="interpolate",             # failed-block fill strategy
    subband_size=None,                   # None = per-channel path (default)
    subband_min_good_frac=0.5,
    smooth_order=3,
    fill_failed="smooth_fit",
    masked_band_strategy="zero",         # recommended
    min_baseline_wavelengths=None,
    amp_weighting="none",
)
```

`svd_mode` accepts either an `SVDMode` enum member or its string value
(e.g. `"phase-only"`). `__post_init__` coerces strings automatically. Unknown
strings raise `TypeError`.

### Field reference

#### `threshold`

Minimum sigma_1/sigma_2 ratio for a channel or subband to be flagged good.

| Value | Use case |
|-------|----------|
| `5.0` | **Recommended** for production Sun calibration. Yields ~753 good channels of 3072 in typical daytime observations. |
| `3.0`-`4.0` | Weaker sources (Cas A, Cyg A) or shorter integrations. |
| `2.0` | Legacy compatibility with pre-`casm_calibrator` pipelines (correlator_analysis default). Passes more channels but accepts noisier solutions. |

Lower thresholds pass more channels at the cost of noisier gains. Check
`int(np.sum(cal['flags']))` before deploying any calibration file.

#### `svd_mode`

How to prepare the per-channel visibility matrix before SVD.

| Mode | Enum | String | Input matrix | Gain extraction |
|------|------|--------|-------------|-----------------|
| **Phase-only** | `SVDMode.PHASE_ONLY` | `"phase-only"` | Unit-amplitude cross-correlations | Unit-amplitude, phase-referenced |
| Complex | `SVDMode.COMPLEX` | `"complex"` | Complex cross-correlations | `U[:, 0] * sqrt(sigma_0)`, phase-referenced |
| Cross-only | `SVDMode.CROSS_ONLY` | `"cross-only"` | Complex cross-correlations | Unit-amplitude, phase-referenced |
| Raw | `SVDMode.RAW` | `"raw"` | Complex cross-correlations | Unit-amplitude, phase-referenced |

All modes zero the autocorrelation diagonal before the decomposition.
`COMPLEX` is available through the Python API and retains amplitude in the
gain solution. `CROSS_ONLY` and `RAW` use the same matrix and gain extraction.

#### `masked_band_strategy`

Controls what happens at channels the user-provided RFI mask marks bad. Channels in the RFI mask get
gains zeroed and flags set to False. This is the safe default: RFI is
typically 30-50 dB above thermal noise and a phase-only calibration cannot
reduce power, so passing the channel through any calibration loses more than
it gains.

| Strategy | Gains at masked channels | Flags | Use when |
|----------|--------------------------|-------|----------|
| `"zero"` | 0 (default, **recommended**) | False | Always safe |
| `"geo_fallback"` | 1+0j (unit cal) | True | Channel known clean at observation time but flagged at cal build time |
| `"extrapolate"` | Polynomial smooth-fit values | True | Low-cal-SNR but actually clean channels; requires subband path |

Note: `masked_band_strategy` is applied twice in the subband path (once inside
`_subband_svd_with_smooth_fit`, once in `svd_calibrate`). For `"zero"` and
`"geo_fallback"` this is idempotent. For `"extrapolate"`, it can flip `flags`
unexpectedly. Tracked as SF-2.

#### `block_size`

Number of channels averaged before SVD. `1` (default) gives per-channel
solutions. Values like `32` or `64` boost SNR on weaker sources at the cost
of frequency resolution. Failed blocks are filled by the `fill_mode` strategy.

#### Subband + smooth-fit path

Activated when `subband_size` is not None (integer). Instead of per-channel
SVD, this path:

1. Groups channels into subbands of `subband_size` channels.
2. Runs SVD on each subband mean (skipping RFI-flagged channels inside the mean).
3. Marks subbands failed if too few clean channels remain (`subband_min_good_frac`) or if sigma_1/sigma_2 < threshold.
4. Fits a per-antenna polynomial of order `smooth_order` across valid subband gains (phase unwrapped before fitting).
5. Evaluates the polynomial at every channel.

**Do not promote `smooth_order=1, subband_size=16` to production default.**
It improves image SNR by ~18% but degrades beam-transit SNR. See
`project_validation_final_state_2026_05_15.md`. The default (no smoothing) is
the safer choice until further testing.

If every subband fails, `_subband_svd_with_smooth_fit` returns all-zero gains
and all-False flags with no error. Always check
`int(np.sum(cal['flags']))` before writing or deploying a calibration file.

#### `min_baseline_wavelengths`

Excludes baselines shorter than N wavelengths (at the highest in-band
frequency) from the SVD input matrix. Set to `1.5` when calibrating on the Sun:
at 410 MHz, sub-1.5-lambda baselines see solar corona and Galactic background
structure that violates the rank-1 source assumption and contaminates
sigma_2. Default `None` preserves current behavior (no cut).

## CalibrationResult

`svd_calibrate` returns a `TypedDict` with the following fields:

| Key | Shape | dtype | Description |
|-----|-------|-------|-------------|
| `gains` | `(n_ant, n_chan)` | complex128 | Per-antenna complex gains |
| `weights` | `(n_ant, n_chan)` | complex128 | `conj(gains)` |
| `flags` | `(n_chan,)` | bool | True = good channel |
| `rank1_ratios` | `(n_chan,)` | float64 | sigma_1/sigma_2 per channel |
| `singular_values` | `(n_chan, n_ant)` | float64 | Full singular value spectrum |
| `freqs_mhz` | `(n_chan,)` | float64 | Channel frequencies |
| `ant_ids` | `(n_ant,)` | int | Active antenna IDs |
| `ref_ant_id` | scalar | int | Reference antenna ID (phase = 0) |
| `source` | none | str | Calibrator source name |
| `layout_version` | none | dict | Antenna layout provenance (when available) |

The `CalibrationResult` TypedDict docstring in `__init__.py` lists `gains` as
`(n_chan, n_ant)` but `svd_calibrate` returns the SVDResult convention:
`(n_ant, n_chan)`. Use `cal['gains'].shape` to confirm before indexing.

## Low-level engine

For one-shot SVD on an externally-built `(F, N, N)` Hermitian matrix:

```python
from casm_calibrator import SVDCalibrator, SVDConfig, SVDMode

result = SVDCalibrator(
    SVDConfig(threshold=5.0, svd_mode=SVDMode.PHASE_ONLY)
).calibrate(vis_avg)
# result: SVDResult dataclass with gains, weights, flags, rank1_ratios, singular_values
```

`SVDResult` is a dataclass (not a TypedDict). Its `gains` are `(n_ant, n_chan)`.
`ref_ant_idx` in the config is respected directly here (no remapping).

## Diagnostic plots

```python
from casm_calibrator import plot_calibration

figs = plot_calibration(
    cal,
    threshold=5.0,
    rfi_ranges=[(375, 390), (450, 452)],
    output_path="cal_diagnostics.png",   # None = plt.show()
    ant=ant,                              # optional; enables richer labels
)
# figs: list of 3 Figure objects (rank1, phase, amplitude)
```

When `output_path` is given, saves three PNGs:
`{base}_rank1.png`, `{base}_phase.png`, `{base}_amp.png`.
When `output_path` is None, calls `plt.show()`.
