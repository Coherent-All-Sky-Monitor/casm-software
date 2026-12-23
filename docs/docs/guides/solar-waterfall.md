# Plot a solar dynamic spectrum

This example plots 30 seconds from an archived solar observation: August 20,
2026, 01:12:15-01:12:45 UTC, or August 19, 18:12:15-18:12:45 PDT at OVRO.
It uses a single-beam filterbank, not visibilities. On a new day, make that
filterbank first: [convert a beam dump to a
filterbank](beamdump-to-filterbank.md).

## Plot a prepared array

Use `plot_dynamic_spectrum` with real, nonnegative samples in time by frequency
order, increasing Unix bin-centre times and monotonic MHz channel centres.
The figure shows the channel-mean-normalized waterfall, the original mean
spectrum and selected-channel light curves. NaNs and missing bins appear as
gaps. Supply the integration width in seconds and label the quantity you pass.

```python
import numpy as np
from casm_vis_analysis.solar_waterfall import plot_dynamic_spectrum

amplitude = np.array([[1.0, 2.0], [2.0, 3.0], [1.5, 2.5]])
times = 1782673200 + np.array([0.0, 1.0, 3.0])
plot_dynamic_spectrum(
    amplitude, times, [430.0, 420.0], out_path="dynamic-spectrum.png",
    integration_s=1.0, quantity="Correlated amplitude", tz="UTC",
)
```

For observations, replace the toy array and axes with a bounded selection from
the reader. Compute a nonnegative quantity such as the magnitude of one
baseline, and select its integrations before plotting. The selected interval
sets the normalization. Omitting `out_path` returns an open Matplotlib figure.

## Extract a short interval

Set `CASM_RECIPE_DIR` to the solar archive containing `solartrack_fil/`.
Run in the casm-software environment. The reader seeks to the selected samples,
reading about 352 MB from the 77 GB file. Compute sample numbers from the header. `tstart` is the MJD of
sample 0 and `tsamp` the sample interval in seconds.

```python
from casm_io.site import site_path
from astropy.time import Time
from casm_io.filterbank.header import read_sigproc_header

fil = site_path("recipe_dir") / "solartrack_fil/ib_IB.fil"
header, _ = read_sigproc_header(fil)
t_utc = Time("2026-08-20T01:12:15", format="isot", scale="utc")
start_sample = round((t_utc.mjd - header["tstart"]) * 86400.0 / header["tsamp"])
nsamples = round(30.0 / header["tsamp"])   # 30 s window
print(start_sample, nsamples)              # 2667427 28610
```

```python
from casm_io.filterbank.split import split_filterbank
from casm_vis_analysis.solar_waterfall import plot_waterfall

cutout = "solar_IB_20260820_011215.fil"
split_filterbank(fil, cutout, start_sample=start_sample, nsamples=nsamples)
```

This creates a new filterbank with its start time adjusted automatically. The
original file is unchanged. Do not RFI-clean solar filterbanks before plotting:
those filters can remove the broadband, time-variable signal being studied.

## Make the plot

```python
plot_waterfall(
    cutout, "solar-waterfall.png",
    beam="IB", tfac=48, tz="America/Los_Angeles", cmap="inferno",
)
```

`tfac=48` averages 48 input samples per time bin, about 50 ms here. The output
below was regenerated with these calls using the current installed modules.

The same plot from the shell, one filterbank per run:

```bash
casm-solar-waterfall solar_IB_20260820_011215.fil \
  --out-dir . --beam IB --tfac 48 --tz America/Los_Angeles --cmap inferno
```

`--chans I,J,K,L` picks the light-curve channels, `--role` appends a label such
as `Null` to the title, and `--out-name` sets the PNG basename.

```{figure} ../_static/tutorials/solar/solar-waterfall.webp
:alt: Incoherent-beam solar dynamic spectrum, mean bandpass and channel light curves around 18:12:30 PDT on August 19 2026.

Archived solar radio burst in the incoherent beam, August 19, 2026, local time
(August 20 UTC). Frequency increases upward. The figure is historical data
rendered with the current module, not a live observation.
```

[Full-resolution PNG](../_static/tutorials/solar/solar-waterfall.png).

Read the three panels together:

- **Top:** each frequency channel divided by its mean over this interval.
  Colour shows relative changes with time, not calibrated brightness.
- **Middle:** the original mean bandpass. Narrow peaks help locate persistent
  interference that normalization can hide.
- **Bottom:** selected channel light curves and the full-band mean.
  The broadband rise near 18:12:30 appears across several frequencies.

The burst contributes to the normalization mean, so the quiet intervals sit
below one. Changing the plotted interval changes that reference level. The
waterfall clips its colour scale at the fifth and ninety-fifth percentiles;
use the light curves to inspect peak amplitude.

Solar identification for this archived event also used independent observations.
A bright feature alone does not establish solar origin or an instrumental fault.

For another existing filterbank, `plot_waterfall` reads its entire duration.
Extract a short interval first for a quick look. For solar visibility phase,
continue to [the phase tutorial](solar-phase.md).

## Use the same style with prepared visibility amplitudes

The monitor uses `plot_dynamic_spectrum` from the same module for a bounded
array already loaded from its visibility cache. It accepts real nonnegative
`(time, frequency)` samples, Unix bin-centre timestamps and monotonic frequency
centres in MHz. It does not read data or identify the signal as solar.

```python
from casm_vis_analysis.solar_waterfall import plot_dynamic_spectrum

# amplitude and axes come from a selected, documented visibility baseline.
figure = plot_dynamic_spectrum(
    amplitude, time_unix, freq_mhz,
    title="CASM correlated amplitude: selected baseline",
    quantity="Correlated amplitude", integration_s=integration_seconds,
)
```

This is an API example with prepared-array placeholders, not the recipe for
the archived filterbank figure above. The renderer leaves missing integrations
and invalid channels as gaps. Its interval-dependent normalization is shared
with `plot_waterfall`; a zero channel mean is masked. With no output path it
returns a Figure, otherwise it saves and closes the figure and returns the path.

A visibility magnitude is correlated amplitude in instrumental units, not a
recorded beam-power stream or calibrated solar flux. At correlator cadence it
cannot resolve the short burst structure in the historical filterbank example.

## Provenance

Data: `<recipe_dir>/solartrack_fil/ib_IB.fil` (header `tstart=61272.01780093231`,
`tsamp=0.001048576` s, `nbeams=1`). `start_sample=2667427` selects
2026-08-20 01:12:15 UTC; `nsamples=28610` covers the 30-second window. Solar
identification for this event is independent of this plot: see casm-wiki
`solar-burst-2026-08-20.md`.
Figure rendered by the shared dynamic-spectrum renderer (`plot_waterfall`) from the
saved 30-second cutout; the colour bar is power divided by the channel mean and the
displayed frequency axis increases upward.
