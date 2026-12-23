# SNR functions

Both functions live in `casm_imaging.imaging.snr`.

Compare a calibrated image's measured SNR with a radiometer-equation estimate.
Reuse `result` from the [calibrated imaging example](imaging.md#image_around_source).
Set the frequency, bandwidth and integration duration for the data you imaged.

```python
from casm_imaging.imaging import theoretical_snr

theory = theoretical_snr(
    source_name="sun", freq_mhz=440, bandwidth_mhz=32,
    n_baselines=result["baselines"]["n_baseline"], integration_s=1200,
)
print(result["snr_info"]["snr"], theory["snr_theoretical"])
```

## compute_image_snr

Measures peak-to-noise ratio directly from a beamformer image.

```python
compute_image_snr(
    image,                    # (npix_alt, npix_az) float64
    daz_deg,                  # (npix,) float64, azimuth offset axis
    dalt_deg,                 # (npix,) float64, altitude offset axis
    inner_radius_deg=10.0,    # boundary between peak search and background
    outer_radius_deg=14.0,    # outer edge of background annulus
) -> dict
```

Return dict keys:

| Key | Type | Description |
|---|---|---|
| `peak` | float | Maximum value within `inner_radius_deg` of image center |
| `peak_location` | (float, float) | `(daz_deg, dalt_deg)` of peak |
| `background_mean` | float | Median of pixels in the annulus (`inner` to `outer`) |
| `background_std` | float | Standard deviation of annulus pixels |
| `snr` | float | `(peak - background_mean) / background_std` |
| `inner_radius_deg` | float | Radius used for peak search |
| `outer_radius_deg` | float | Outer radius of background annulus |

Background uses the median (not mean) for robustness against sidelobe
contamination in the annulus.

### Annulus defaults and small fields

The defaults `inner_radius_deg=10.0, outer_radius_deg=14.0` are sized for
images with `ang_max_deg=15.0`. For smaller fields the annulus falls outside
the image, leaving zero background pixels, and `snr` becomes `inf` or `0`.

Rules of thumb:

| `ang_max_deg` | Recommended `inner_radius_deg` | Recommended `outer_radius_deg` |
|---|---|---|
| 15.0 | 10.0 (default) | 14.0 (default) |
| 5.0 | 2.0 | 4.25 |
| 3.0 | 1.2 | 2.55 |

`image_around_source` auto-computes these as `0.4 * ang_max_deg` and
`0.85 * ang_max_deg`, so you only need to pass explicit values when calling
`compute_image_snr` directly after `make_phased_sum_image`.

## theoretical_snr

Radiometer equation prediction for a given source, bandwidth, and integration.

```python
theoretical_snr(
    source_name,              # "sun", "casa", or "taua"
    freq_mhz,                 # float, center frequency in MHz
    n_baselines,              # int
    bandwidth_mhz,            # float
    integration_s,            # float, total integration time in seconds
    t_sys_k=400.0,            # recommended default for CASM
    a_eff_m2=1.5,             # recommended default for CASM dipole antennas
    efficiency=0.7,           # recommended default
) -> dict
```

Return dict keys:

| Key | Description |
|---|---|
| `sefd_jy` | System Equivalent Flux Density per antenna, in Jy |
| `noise_jy` | Expected RMS noise, in Jy |
| `source_flux_jy` | Source flux from `SOURCE_FLUX_MODELS` at `freq_mhz` |
| `snr_theoretical` | `source_flux_jy / noise_jy` |
| `t_sys_k`, `a_eff_m2`, `efficiency` | Parameters echoed back |
| `bandwidth_mhz`, `integration_s`, `n_baselines` | Parameters echoed back |

### Radiometer equation

```
SEFD = 2 * k_B * T_sys / (A_eff * efficiency)
noise = SEFD / sqrt(2 * n_baselines * bandwidth_hz * integration_s)
SNR = S_source / noise
```

The factor of 2 inside the sqrt accounts for conjugate baseline pairs.

### Default parameter rationale

`t_sys_k=400.0`: measured `T_sys` for CASM dipoles in the 430-462 MHz band.
`a_eff_m2=1.5`: effective collecting area per CASM dipole antenna.
`efficiency=0.7`: aperture efficiency estimate.

These defaults are reasonable for the CASM 64-antenna array in the current
observing band. Do not transplant them to other arrays without verification.

## compare_snr

Convenience wrapper that computes the ratio of measured to theoretical SNR.

```python
from casm_imaging.imaging.snr import compare_snr

result = compare_snr(
    measured_snr=snr_info["snr"],
    theoretical_info=theo,          # dict from theoretical_snr()
)
# result["efficiency_ratio"]: measured / theoretical
# result["efficiency_percent"]: percentage form
```
