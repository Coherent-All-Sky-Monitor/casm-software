# Read a voltage dump

A voltage dump saves short stretches of the antenna signals before they are
averaged into visibilities. You can inspect one input's power spectrum or
correlate a pair of inputs at a time resolution you choose.

This walkthrough reads a dump already on disk. Select the casm-software
environment in your notebook or activate it from the repository root.

```bash
source .venv/bin/activate
```

## Open an existing dump

For a newly requested manual capture, `casm-voltage-dump --next 20 --gather DIR`
waits for the selected streams and copies them into `DIR/stream_N/`. The current
casm_t2 command copies local files and rsyncs remote ones; older gathered folders
may still contain local symlinks. A six-stream 20-second archive needs about
248 GB. Use a separate destination outside live dump cleanup paths, verify the
copy, and retain a backup for long-term storage. This command triggers a new
capture; copy files directly for an existing dump.

Add `--dry-run` to inspect the window and disk-space plan without sending any
dump request or creating the destination. Selected streams are triggered
concurrently, with relative times finalized after preflight and confirmation.
For a 20-second future dump the default completion wait is about 105 seconds;
`--timeout` is the separate 5-second connection/send deadline, and
`--reply-timeout` overrides completion waiting.

The command reports request, recording and gather status separately. A missing
reply is uncertain until gathered files have matching window/stream headers,
contiguous byte offsets and complete recorded payload sizes. Successful file
verification can resolve that uncertainty. Daemon refusals and copy failures
remain errors, and the client never retries automatically. These checks do not
replace checksums or inspection of the voltage samples. Without `--gather`,
disk recording remains unverified even after a recorder OK reply.

T2 writes candidate voltages to `<voltage_dump_dir>/stream_N/` on the
node that served the stream. Set `voltage_dir` or `CASM_VOLTAGE_DIR` to the
directory you want to read, either the original dump root or a gathered copy.
Older dumps may be stored separately without automatic cleanup.
For beamformer output, see
[beam dump to filterbank](beamdump-to-filterbank.md).

The dump directory contains `stream_0`, `stream_1`, and other stream folders.
Each stream holds part of the frequency band. Copy the full filename prefix
before `.000000.dada`, including its byte offset when present, to identify one
dump. This avoids combining separate dumps from the same observation.

```python
from casm_io.site import site_path
from casm_io.voltage import VoltageReader
from casm_io.voltage.header import parse_dada_header

data_dir = site_path("voltage_dir")
prefix = "2026-08-02-14:32:06_0205375108055040"
dump = data_dir / "stream_1" / f"{prefix}.000000.dada"
header = parse_dada_header(str(dump))  # reads only the 4096-byte header
print({k: header[k] for k in ("DUMP_UTC_START", "NCHAN", "TSAMP", "RESOLUTION")})
assert header["NCHAN"] == "512" and header["RESOLUTION"] == "67584"
reader = VoltageReader(data_dir, prefix)
print("Streams found:", reader.subbands_found)
```

Start small. This reads 0.01 seconds from one available stream and SNAP 0:

```python
stream = 1
result = reader.read_full_band(
    subbands=[stream], snaps=[0], seconds=0.01,
)
v = result.voltages[0]
freq = result.freq_mhz
print(v.shape)                           # (time, frequency, ADC input)
print(freq[[0, -1]], "MHz")
print("Zero-filled streams:", result.filled_subbands)
```

The last axis contains 12 ADC inputs on the chosen SNAP. Each value is complex:
its real and imaginary parts come from the recorded 4-bit samples. For current
stream dumps, time samples are 32.768 microseconds apart and each stream has
512 frequency channels. `filled_subbands` lists the selected stream indices that
had no data on disk and were zero-filled, with a warning; a selection with no
data at all raises instead.

SNAP/ADC labels are hardware addresses, not antenna IDs.

## Bridge SNAP/ADC to antenna numbers

Set `CASM_LAYOUT_CSV` to the layout that matches this dump before using
`resolve_layout_path()`. Pass `antenna_csv=` for the wiring lookup. The voltages then
come back as one array indexed by antenna instead of a dict keyed by SNAP:

```{code-block} python
from casm_io.constants import resolve_layout_path

by_ant = reader.read_full_band(
    antenna_csv=resolve_layout_path(),
    subbands=[1], snaps=[0], seconds=0.01,
)
v_ant = by_ant.voltages                  # (time, frequency, antenna) complex64
print(v_ant.shape, by_ant.antenna_df["antenna_id"].tolist()[:5])
```

The antenna axis follows the CSV row order, returned as `by_ant.antenna_df`.
Antennas on a SNAP that was not loaded come back as zeros, so this `snaps=[0]`
read fills only the SNAP 0 antennas; drop `snaps=` to get all of them. Rows
outside the hardware layout (`snap_id` or `adc` out of range) raise before any
indexing.

## Make an autocorrelation spectrum

Square the voltage magnitude and average over time. This gives the mean power
at each frequency for each input:

```python
import numpy as np
import matplotlib.pyplot as plt

power = np.mean(np.abs(v) ** 2, axis=0)    # (frequency, ADC input)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(freq, power[:, 0])                # ADC input 0
ax.set(xlabel="Frequency (MHz)", ylabel="Mean |v|²",
       title="SNAP 0 · ADC 0")
plt.show()
```

```{figure} ../_static/tutorials/io/voltage-single-stream.png
:alt: Mean voltage power for SNAP 0 ADC 0 over stream 1.

Output of the code above: the first 305 samples (9.99424 ms) of the dump
starting 2026-08-03 18:11:41.810 UTC, stream 1, SNAP 0, ADC 0.
```

The caption's start time is the header's `DUMP_UTC_START`, the first sample of
this dump. It runs later than the observation's `UTC_START`, which the dump's
`OBS_OFFSET` bytes are counted from.

Inspect narrow spikes and broad changes across this single stream. Power is
in instrumental sample units. No calibration or interference mask is applied.
The returned voltage array is only 14,991,360 bytes.

## Choose a later interval or a frequency range

To read a later part of the dump, add `offset_seconds=0.1` to the read call.
`seconds` controls how much is read; it does not average samples. To read more
of the band, supply adjacent streams such as `subbands=[1, 2]` when present.

Once loaded, ordinary slices work as they did for visibilities:

```python
first_samples = v[:100, :, 0]             # first 100 times, ADC 0
band = (freq >= 440) & (freq <= 450)
narrow = v[:, band, 0]                   # may be empty for another stream
print(first_samples.shape, narrow.shape)
```

## Form a cross-correlation

Use the existing correlator rather than writing another one. The following
compares ADCs 0 and 2 on SNAP 0, averaging into approximately 1 ms bins:

```python
from casm_io.voltage import correlate

corr = correlate(result.voltages, inputs=[(0, 0), (0, 2)], tint_s=0.001)
auto0 = corr.vis[:, :, 0, 0].real
cross02 = corr.vis[:, :, 0, 1]
print(corr.vis.shape)                    # (time bin, channel, input, input)
print(corr.tint_samples, "samples per bin")
print(corr.time_s[:3], "seconds from this read's start")
```

The function multiplies the signals first, then averages the products. Averaging
voltages first would discard the changing signal you are trying to correlate.
Its time axis is relative seconds, not Unix time. For longer dumps, use
`reader.iter_full_band(...)` to read chunks instead of loading everything at once.

## Provenance

The autocorrelation figure reuses `casm_io/examples/voltage_quickstart.ipynb`,
section 5 (August 3, 11:06:52-11:06:54 PDT, stream 1, SNAP 0). Streams 0/3/4/5
are zero-filled in that dump; only streams 1-2 carry data, so `subbands=[1]`
above matches the populated stream. The notebook is not run sequentially end
to end here: it is reused only to show the plotted quantity and panel layout,
not as a live acquisition record.
