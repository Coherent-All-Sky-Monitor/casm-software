# Source catalog

## SOURCE_FLUX_MODELS

Defined in `casm_imaging.sources.catalog`.

```python
SOURCE_FLUX_MODELS = {
    "sun":  {"flux_jy": 100000, "freq_mhz": 400, "spectral_index": 2.0},
    "casa": {"flux_jy": 2720,   "freq_mhz": 400, "spectral_index": -0.77},
    "taua": {"flux_jy": 1040,   "freq_mhz": 400, "spectral_index": -0.27},
}
```

All models use a power-law anchored at 400 MHz:

```
S(f) = S_ref * (f / f_ref)^alpha
```

Use these approximate flux values for SNR estimates.

## Cyg A: not in the catalog

The catalog does not include Cyg A. Scripts that need Cyg A add a local entry
before calling any function that does flux lookup:

```python
from casm_imaging.sources.catalog import SOURCE_FLUX_MODELS

# Baars 1977: S_408 = 4995 Jy, alpha = -0.97
SOURCE_FLUX_MODELS["cyga"] = {
    "flux_jy": 4995,
    "freq_mhz": 408,
    "spectral_index": -0.97,
}
```

This mutates the module-level dict and affects all subsequent calls to
`get_source_flux` in the same interpreter session. If you call it in a script,
do it once near the top before any imaging calls.

At 446 MHz, `get_source_flux("cyga", 446)` returns approximately 4820 Jy
with the values above.

Note: `image_around_source` resolves source positions via
`casm_vis_analysis.sources.source_altaz`, which has its own source registry
and does accept `"cyg-a"` for position lookups. The flux lookup in
`theoretical_snr` is separate and goes through `SOURCE_FLUX_MODELS`. These
two registries are independent.

## Catalog functions

All functions live in `casm_imaging.sources.catalog`.

### get_source_altaz

```python
get_source_altaz(
    source_name,    # "sun", "casa", or "taua"
    times,          # astropy.time.Time array
    location=None,  # EarthLocation; defaults to OVRO
) -> tuple[ndarray, ndarray]   # (alt_rad, az_rad)
```

Returns altitude and azimuth in radians.

### get_source_enu

```python
get_source_enu(
    source_name,
    times,
    location=None,
) -> tuple[ndarray, ndarray, ndarray]   # (sE, sN, sU) unit vectors
```

### get_source_flux

```python
get_source_flux(
    source_name,    # must be a key in SOURCE_FLUX_MODELS
    freq_mhz,       # float
) -> float          # Jy
```

Raises `ValueError` for unknown source names.

### check_source_visibility

```python
check_source_visibility(
    source_name,
    times,
    min_altitude_deg=10.0,
    location=None,
) -> dict
```

Return dict keys: `visible` (bool array), `alt_deg`, `az_deg`,
`fraction_visible`, `max_altitude_deg`, `min_altitude_deg`.

## OVRO location

All position calculations default to OVRO:

```python
from casm_imaging.utils.constants import OVRO
```

This matches the constants in `casm_io` (`OVRO_LAT_DEG`, etc.).
