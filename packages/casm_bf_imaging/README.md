# casm_imaging

Make phased-sum images, calibrated dirty images and all-sky snapshots from CASM visibilities.

## Install

```bash
uv sync --package casm_imaging
source .venv/bin/activate
```

## Quick start

Use a visibility window around the source. The CLI interprets the times as
Pacific time.

```bash
casm-bf-image \
  --source sun \
  --start 2026-06-28T12:00 \
  --end 2026-06-28T12:20 \
  --output ./images
```

## Image with an existing calibration

Pass the HDF5 calibration and the UTC window to the Python API.

```python
from casm_imaging.imaging import image_around_source

result = image_around_source(
    source="sun",
    time_start="2026-06-28T19:00:00",
    time_end="2026-06-28T19:20:00",
    time_tz="UTC",
    cal_h5="/path/to/cal.h5",
)
print(result["image"].shape)
```

Use the [imaging examples](docs/imaging.md) to make a tangent-plane dirty image,
simulate its point spread function or render an all-sky time lapse.

## Configuration

Set `data_root = "/path/to/observations"`,
`imaging_layout = "/path/to/array.csv"` and `imaging_ref = 0` in `site.toml`. See
[site.example.toml](../../site.example.toml). The CLI uses the fitted imaging CSV and
its reference input index. The calibrated Python path uses the standard
antenna layout from `layout_dir` unless you pass an explicit layout. It reads the
visibility inputs named by the layout's `vis_index` column.

## Documentation

- [Imaging guide](../../docs/docs/guides/image-visibilities.md)
- [CLI reference](docs/cli.md), [source catalog](docs/sources.md), and [SNR](docs/snr.md)
