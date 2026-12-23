# CLI: casm-bf-image

Entry point defined in `pyproject.toml` as `casm-bf-image = "casm_imaging.cli:main"`.

The command calls `make_phased_sum_image`. Use the Python API for [calibrated imaging](imaging.md).

The current console launcher exits with status 1 after reporting the result
dictionary, even when the image files were written.

## Synopsis

```
casm-bf-image --source SOURCE --start TIME --end TIME [options]
```

## Required flags

| Flag | Description |
|---|---|
| `--source`, `-s` | Source to image: `sun`, `casa` (Cas A), or `taua` (Tau A / Crab) |
| `--start`, `-t0` | Start time in Pacific time, ISO format (e.g. `"2026-05-16 10:00"`) |
| `--end`, `-t1` | End time in Pacific time, ISO format |

## Optional flags

| Flag | Default | Description |
|---|---|---|
| `--output`, `-o` | `images` | Output directory for PNG and NPZ files |
| `--fov` | `15.0` | Field of view half-width in degrees (`ang_max_deg`) |
| `--npix` | `101` | Pixels per side |
| `--fast` / `--no-fast` | fast on | Time-averaged fast mode. Use `--no-fast` for windows longer than 30 min |
| `--no-snr` | off | Skip SNR computation |
| `--fs-sign` | `-1` | Fringe-stop sign: `-1`, `+1`, or `auto`. Do not change from `-1` for CASM |
| `--quiet`, `-q` | off | Suppress progress output |

## Examples

```bash
# Solar transit, fast mode (default)
casm-bf-image \
  --source sun \
  --start "2026-05-16 10:00" \
  --end   "2026-05-16 14:00" \
  --output ./images \
  --fov 15.0 \
  --npix 101

# Cas A overnight, per-time beamforming (correct for long windows)
casm-bf-image \
  --source casa \
  --start "2026-05-16 03:00" \
  --end   "2026-05-16 06:00" \
  --no-fast \
  --fov 10.0 \
  --npix 81 \
  --output ./casa_images

# Skip SNR, quiet
casm-bf-image \
  --source taua \
  --start "2026-05-16 08:00" \
  --end   "2026-05-16 09:00" \
  --no-snr \
  --quiet
```

## Output files

All files go to `--output`. For a source `sun` and time range
`2026-05-16 10:00` to `2026-05-16 14:00`:

```
images/
    beamformer_sun_2026-05-16 10-00_to_2026-05-16 14-00.png
    beamformer_sun_2026-05-16 10-00_to_2026-05-16 14-00_snr.png   (if --no-snr not set)
    beamformer_sun_2026-05-16 10-00_to_2026-05-16 14-00.npz
    source_track_sun_2026-05-16 10-00_to_2026-05-16 14-00.png
```

The NPZ contains: `image`, `daz_deg`, `dalt_deg`, `delays_ns`, `coherence_raw`,
`coherence_fs`, `coherence_delay`, `baseline_labels`, `baselines_enu`,
`times_unix`, `freq_mhz`, `source`, `time_start`, `time_end`.

## Data discovery

The CLI scans the directory given by `CASM_DATA_ROOT` or the `data_root` key in
`site.toml`. It stitches observations from `visibilities_*` subdirectories across
the requested time window. In Python, pass `data_root` to `make_phased_sum_image`
to override the scan root, or `data_dir` to read one directory.
