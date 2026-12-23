# Imaging functions

## Beamformer variants

The four alt-az functions in `casm_imaging.imaging.beamformer` return
`(image, daz_deg, dalt_deg)`. Only `make_altaz_image` takes `workers`.

```
(npix, npix) float64, (npix,) float64, (npix,) float64
```

Image axes are `(n_alt, n_az)`. The pixel grid runs from `-ang_max_deg` to
`+ang_max_deg` centered on the source's mean position over the window.

### make_altaz_image

```python
make_altaz_image(
    vis,                      # (T, F, n_bl) complex64, calibrated cross-visibilities
    freq_hz,                  # (F,) float64, Hz
    baselines_enu,            # (n_bl, 3) float64, ENU meters, convention: target - ref
    target_alt_rad,           # (T,) float64
    target_az_rad,            # (T,) float64
    ang_max_deg=15.0,
    npix=101,
    fs_sign=-1,               # recommended: always -1 for CASM
    include_conjugates=False,
    workers=1,
    verbose=True,
)
```

Beamforms per time sample: for each time `t`, uses the actual source position
at that sample to compute steering phases. This tracks the source over long
windows where the source moves significantly.

Runtime scales as `O(n_time * npix^2 * n_freq * n_bl)`.

### make_altaz_image_fast

Takes the same inputs as `make_altaz_image` without `workers`. Time-averages the visibilities first,
then beamforms using the mean source direction. Faster by a factor of `n_time`,
but incorrect for windows longer than roughly 30 minutes because the time-averaged
visibility no longer peaks at a single image position as the source drifts.

Use `fast_mode=True` only for short windows or diagnostic checks.

### make_altaz_image_real

Takes the real part of the coherent sum. Requires fringe-stopped, delay-corrected input with flat
residual phase near zero. Applies differential steering: at offset `(0,0)`
no additional phase is applied since the data is already pointed at the target.

### make_altaz_image_real_fast

Real-part variant with time averaging. Same tradeoffs as `make_altaz_image_fast`.

### Parameter notes

| Parameter | Recommended value | Notes |
|---|---|---|
| `fs_sign` | `-1` | Always `-1` for CASM; changing this breaks the sign convention shared with `casm_vis_analysis` |
| `include_conjugates` | `False` | Doubles baselines by adding conjugates; rarely needed when cal is antenna-based |
| `ang_max_deg` | `5.0` for cal-path; `15.0` for self-cal | Match to expected beam FWHM |
| `npix` | `51` for cal-path; `101` for self-cal | Odd numbers center the grid on zero offset |

## make_phased_sum_image

Self-cal pipeline. No external cal needed; fits a linear delay per baseline
from the fringe-stopped data, then beamforms.

```python
from casm_imaging.imaging.pipeline import make_phased_sum_image

result = make_phased_sum_image(
    "sun", "2026-06-28T12:00", "2026-06-28T12:20", "./images",
    data_dir="/path/to/visibilities",
    layout_file="/path/to/imaging-layout.csv", ref_feng_idx=0,
    ang_max_deg=15.0,
    npix=101,
    fs_sign=-1,
    fast_mode=False,
)
```

Choose the reference input index from the fitted imaging CSV. The times use
Pacific time. The pipeline saves PNG and NPZ files in the output directory.

Return dict keys: `image`, `daz_deg`, `dalt_deg`, `delays_ns`,
`coherence_raw`, `coherence_fs`, `coherence_delay`, `baselines`,
`baselines_enu`, `snr_info`, `snr_comparison`, `visibility_info`,
`figures`, `metadata`.

Notes:

- Forces `freq_order="ascending"` when calling `read_visibilities`. Do not
  assume downstream arrays are in descending order.
- `fast_mode=True` time-averages before beamforming. For a 4-hour solar
  transit the Sun moves roughly 60 degrees; the fast path produces a smeared
  image. Use `fast_mode=False` for any window longer than ~30 minutes.
- `fs_sign="auto"` runs `auto_detect_sign` on the first baseline to pick the
  sign from data. This adds runtime and can misfire on low-coherence data;
  pass `-1` explicitly unless you have a reason not to.

## image_around_source

Use the SVD calibration with the matching antenna layout and visibility window.

```python
from casm_imaging.imaging.pipeline import image_around_source

result = image_around_source(
    "cyg-a", cal_h5="/path/to/cal.h5",
    time_start="2026-06-28T11:00", time_end="2026-06-28T11:20",
    time_tz="UTC", data_root="/path/to/observations",
    ang_max_deg=5, npix=51, fs_sign=-1, output_path="cyg-a.png",
)
```

Return dict keys: `image`, `daz_deg`, `dalt_deg`, `source_alt_deg`,
`source_az_deg`, `time_unix`, `baselines`, `snr_info`, `figure`.

`baselines` is a dict with: `n_baseline`, `active_antennas`, `baselines_enu`,
`labels`.

### Imaging paths

| Aspect | `image_around_source` | `make_phased_sum_image` |
|---|---|---|
| Cal source | SVD HDF5 (`cal_h5`) | Per-baseline linear delay fit from data |
| Antenna layout | `casm_io.AntennaMapping` | Local legacy CSV reader |
| Steering | Absolute phase per integration | Differential phase after fringe-stopping and delay fitting, with optional `fast_mode` time averaging |
| Source names | All names in `casm_vis_analysis.sources` | `"sun"`, `"casa"`, `"taua"` only |
| Output | Figure + dict; optional save | PNG + NPZ saved to `output_dir` |

### Cal application

Each baseline uses `V'_ij = cal_i * conj(cal_j) * V_ij`. The antenna-based
correction preserves closure phases.

The function verifies that every active antenna in `ant` has a matching entry
in `cal_h5`. It raises `ValueError` with the missing antenna IDs otherwise.

The function also auto-adapts the SNR annulus to fit inside the image:
`inner_radius_deg = ang_max_deg * 0.4`, `outer_radius_deg = ang_max_deg * 0.85`.
Do not pass `ang_max_deg < 2` or the annulus degenerates.

### Loading visibilities

Both pipelines use [`casm_io.correlator.read_visibilities`](../../casm_io/docs/correlator.md)
with ascending frequencies. Use `data_dir` to pin a directory or `data_root`
to discover and stitch observations. The local `casm_imaging.io` reader
remains available for existing callers. Use the `casm_io` reader for new code.

## Coordinate conventions

```
        North (+Y)
            |
West -------+-------> East (+X)
            |
        South (-Y)

Z = Up (perpendicular to local horizon)
```

- Baseline convention: `target_pos - ref_pos`
- Fringe-stop sign: `-1` removes geometric phase toward the source
- Beamformer steering sign: `-1` (differential steering from fringe-stop
  direction)

All beamformer functions use `altaz_to_enu` from `casm_imaging.utils.coordinates`
to convert pixel alt/az to ENU unit vectors.

## Calibrated tangent-plane dirty image

Use a matching layout CSV, full-band SVD calibration HDF5 and visibility
window. `grid="lm"` follows the source on a tangent-plane (SIN) projection
through transit. Its default `estimator="real"` produces a signed linear
dirty image. Set `estimator="abs"` for magnitude on the same grid. The default
`grid="altaz"` produces a magnitude image on an altitude and azimuth offset grid.

```python
from casm_io.correlator import AntennaMapping
from casm_imaging.imaging import image_around_source

result = image_around_source(
    "sun", cal_h5="/path/to/cal.h5",
    ant=AntennaMapping.load("/path/to/layout.csv"),
    data_dir="/path/to/visibilities", time_tz="UTC",
    time_start="2026-06-28T19:00", time_end="2026-06-28T19:20",
    grid="lm", ang_max_deg=5, npix=51, workers=2,
    rfi_mask_version=None, normalize_bandpass=True, freq_avg=32,
    output_path="dirty-image.png",
)
print(result["snr_info"]["snr"])
```

`rfi_mask_version=None` uses the full band. The default uses static mask v2.
Bandpass normalization divides each channel and baseline by its median
amplitude over time. `freq_avg` averages adjacent retained channels before
imaging. Use `min_baseline_m` to exclude short baselines and `inactive_antennas`
to exclude antenna IDs.

## Point spread function

Replay the baselines, frequencies, source track, grid and estimator recorded
by `image_around_source`. Compare the measured and simulated peak-to-sidelobe
ratios using the same annulus.

```python
from casm_imaging.imaging import compute_image_snr, psf_for_result

psf, x_deg, y_deg = psf_for_result(result, workers=2)
annulus = result["snr_info"]
ceiling = compute_image_snr(
    psf, x_deg, y_deg, inner_radius_deg=annulus["inner_radius_deg"],
    outer_radius_deg=annulus["outer_radius_deg"],
)
print(annulus["snr"], ceiling["snr"])
```

Supply geometry directly with `simulate_psf_image`. This synthetic example
also shows the input shape and absolute steering convention for `make_lm_image`
at zenith. For measured data, pass calibrated cross-visibilities in
`(time, frequency, baseline)` order and source tracks in radians.

```python
import numpy as np
from casm_imaging.imaging import make_lm_image, simulate_psf_image

baselines = np.array([[8., 0., 0.], [0., 12., 0.]])
freq_hz = np.array([420e6, 430e6])
alt, az = np.array([np.pi / 2]), np.array([0.])
psf, x_deg, y_deg = simulate_psf_image(
    baselines, freq_hz, alt, az, ang_max_deg=10, npix=51, grid="lm",
)
vis = np.ones((1, 2, 2), dtype=np.complex64)
image, x_deg, y_deg = make_lm_image(
    vis, freq_hz, baselines, alt, az, ang_max_deg=10, npix=51,
)
```

## All-sky time lapse

Beamform one calibrated integration every 30 minutes. Use a data root
containing `visibilities_*` directories, a matching layout and an SVD
calibration. The renderer saves MP4 with FFmpeg or falls back to GIF.

```python
from casm_io.correlator import AntennaMapping
from casm_imaging.imaging import allsky_snapshots, render_allsky_movie

frames = allsky_snapshots(
    "2026-06-28T18:00", "2026-06-28T21:00", 30,
    cal_h5="/path/to/cal.h5", ant=AntennaMapping.load("/path/to/layout.csv"),
    data_root="/path/to/observations", time_tz="UTC", workers=2,
    min_baseline_m=5, freq_avg=32, normalize_bandpass=True,
)
print(render_allsky_movie(frames, "allsky", fps=6, time_tz="UTC"))
```

Each frame covers the visible hemisphere and marks catalog sources. The
renderer scales each frame independently by default. Pass `scale="fixed"`
for a shared color scale. The default magnitude estimator with bandpass
normalization shows phase coherence. For signed dirty images, pass
`estimator="real"` to `allsky_snapshots` and use a diverging colormap such as
`"RdBu_r"`. Set `normalize_bandpass=False` to retain visibility amplitudes.
Increase `npix` for longer baselines or shorter wavelengths.

Save one annotated frame with the shared normalization for the sequence.

```python
import matplotlib.pyplot as plt
from casm_imaging.imaging import allsky_norm, plot_allsky_frame

fig, ax = plt.subplots()
image = plot_allsky_frame(ax, frames[0], norm=allsky_norm(frames), time_tz="UTC")
fig.colorbar(image, ax=ax)
fig.savefig("allsky-frame.png")
```

`make_allsky_image` images one prepared integration. For custom loading,
`BaselineSet` derives geometry, flat visibility indices and per-baseline
calibration from the antenna mapping and visibility format.
