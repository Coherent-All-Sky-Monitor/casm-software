# casm_io

Read CASM visibility data, voltage dumps, filterbanks, candidate lists and event products.

## Install

```bash
uv sync --package casm_io
source .venv/bin/activate
```

## Quick start

Open a SIGPROC filterbank and read its metadata and samples.

```python
from casm_io import FilterbankFile

fb = FilterbankFile("/path/to/beam.fil")
print(fb.nchans, fb.nsamples)
print(fb.data.shape)
```

## Read visibilities

Read a frequency slice from a local correlator observation.

```python
from casm_io.correlator import VisibilityReader, load_format

reader = VisibilityReader(
    "/path/to/visibilities", "2026-06-28-19:00:00", load_format("layout_64ant")
)
result = reader.read(freq_range_mhz=(420, 430))
print(result.vis.shape)
```

## Compare voltage and correlator power

Use the dump directory, dump filename prefix and correlator data root.

```bash
casm-voltage-autocorr /path/to/voltage_dumps 2026-06-28-19:00:00 \
  --vis-root /path/to/observations --seconds 0.1 --out-dir ./autocorr
```

See [voltage dumps](docs/voltage.md) for selected-stream reads, chunked
correlation and examples with both dump layouts.

## Convert beam dumps

Quote the glob so the converter receives a single input pattern.

```bash
casm-beamdump-to-fil '/path/to/dumps/beam_*.dat.*' --out-dir ./filterbanks
```

## Clean a filterbank

Run the PulsarX RFI pass through Apptainer.

```bash
casm-fil-clean /path/to/beam.fil --out-base ./beam_clean
```

## Read an event

Load a T3 event folder to inspect its candidate tables and saved mask.

```python
from casm_io.candidates import load_event

event = load_event("/path/to/event")
print(event.complete, len(event.trials))
```

For standalone candidate lists, use [`CandidateReader`](docs/candidates.md).
To inspect recorded RFI flags outside an event folder, read a
[Hella mask window](docs/hella_masks.md#api).

## Configuration

Set `data_root = "/path/to/observations"` for visibility discovery and
`layout_dir = "/path/to/layouts"` for the default antenna CSV. Filterbank
cleaning also reads `pulsarx_sif = "/path/to/pulsarx.sif"` and
`pulsarx_binds = "/path/to/input,/path/to/output"`. See
[site.example.toml](../../site.example.toml).

## Documentation

- [Package guide](../../docs/docs/packages/io.md) and [data conventions](docs/CONVENTIONS.md)
- [Visibilities](docs/correlator.md), [antenna mapping](docs/antenna_mapping.md), and [voltage dumps](docs/voltage.md)
- [Filterbanks](docs/filterbank.md), [candidates](docs/candidates.md), [Hella masks](docs/hella_masks.md), and [T3 events](docs/t3_events.md)
