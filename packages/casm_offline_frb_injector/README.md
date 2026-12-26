# casm_offline_frb_injector

Create dispersed synthetic fast radio bursts in filterbanks and measure recovery with Hella.

## Install

```bash
uv sync --package casm_offline_frb_injector
source .venv/bin/activate
```

## Quick start

Create a synthetic filterbank. Width is in samples, and the quantized output's
measured signal-to-noise ratio can differ from the requested value.

```bash
inject-frb \
  --output burst.fil \
  --dm 50 \
  --fwhm 2 \
  --snr 20
```

## Inject into an existing filterbank

Use the de-digitized injector to target the requested S/N after requantization.

```bash
inject-frb-dedigitized --input /path/to/observation.fil \
  --output injected.fil --dm 100 --fwhm 5 --snr 20
```

## Inject at a fixed scale

`--fixed_scale` injects the pulse at one amplitude and skips the S/N
correction, so noisy data lowers the recovered S/N. Use it for RFI tests.
`--snr` is then only a label in the metadata. Get the scale for each S/N and
width from a clean reference file:

```bash
python -m casm_offline_frb_injector.reference_scales --input clean.fil \
  --snrs 10 20 --fwhms 2 5
inject-frb-dedigitized --input /path/to/rfi_chunk.fil \
  --output injected.fil --dm 100 --fwhm 5 --snr 20 --fixed_scale 47.5
```

## Generate a batch

Write synthetic filterbanks and a truth manifest for recovery tests. Batch
width bounds are in milliseconds. Set `--nworkers` to run injections in parallel.

```bash
batch-inject-frbs --outdir ./injections --ninj 10 --rng_seed 42 --nworkers 2 \
  --snr_min 8 --snr_max 50 --dm_min 20 --dm_max 100 \
  --wms_min 1.048576 --wms_max 16.777216 --nsamples 32768
```

## Run recovery

Search the injected files and match candidates against their truth metadata.

```bash
run-hella --input_dir ./injections --versions_to_run v1 --gpus 0
```

## Plot recovery

Plot detection rates and parameter recovery from the v1 Hella summary CSV.

```bash
python -m casm_offline_frb_injector.plot_recovery \
  --summary ./injections/hella_summaries/casm_hella_refactored_summary.csv \
  --outdir ./recovery-plots --plots all
```

## Configuration

Set `hella_v1_exe = "/path/to/hella-v1"` or
`hella_v2_exe = "/path/to/hella-v2"` for the selected version in `site.toml`. See
[site.example.toml](../../site.example.toml). The recovery example requires a Hella
executable on GPU 0. The injectors run without Hella.

## Documentation

- [Multi-beam, Python and recovery examples](../../docs/docs/guides/injection-recovery.md#generate-and-recover-an-offline-batch)
