# Follow an injection through the search

An injection checks whether a known synthetic pulse makes it through the
search. Use the offline tools to generate a batch, or read the archived
ledger record and its saved plot to follow a real search test.

## Read the frozen example

From the casm-software repository root, open the archived record for the
shot shown in the figure.

```python
import json
from pathlib import Path


records = json.loads(Path("docs/docs/_static/tutorials/injections/frozen-records.json").read_text())
shot = records["inj_20260913_0023"]
print(shot["file_id"], shot["outcome"])
print(f"S/N: {shot['inject_snr']:.2f} injected, {shot['rec_snr']:.2f} recovered")
```

## Query the live ledger separately

The ledger belongs to casm-services. With its database path configured as
`t2_db` in your site file, open it read-only.

```python
import sqlite3
from casm_io.site import site_path

connection = sqlite3.connect(
    site_path("t2_db").resolve().as_uri() + "?mode=ro", uri=True,
)
connection.row_factory = sqlite3.Row
shot = connection.execute(
    "SELECT file_id, inject_utc, beam, dm, inject_snr, rec_snr, "
    "rec_dm, rec_beam, outcome, fail_reason, replay_png "
    "FROM injections WHERE file_id = ?",
    ("inj_20260913_0023",),
).fetchone()
if shot is None:
    connection.close()
    raise LookupError("This historical shot is no longer in the live ledger")
print(shot["file_id"], shot["outcome"])
print(f"S/N: {shot['inject_snr']:.2f} injected, {shot['rec_snr']:.2f} recovered")
connection.close()
```

For this archived shot, the output is:

```text
inj_20260913_0023 recovered
S/N: 21.93 injected, 25.13 recovered
```

| Quantity | Injected | Recovered |
|---|---:|---:|
| Beam | 141 | 141 |
| DM (pc cm⁻³) | 386.43 | 386.00 |
| S/N | 21.93 | 25.13 |

The search found a matching cluster. This does not mean every pipeline stage
measures S/N identically: the injected estimate, search statistic and offline
plot's boxcar statistic use different calculations.

## Inspect the saved plot

From the repository root, display the saved PNG in a notebook.

```python
import matplotlib.pyplot as plt

plt.imshow(plt.imread("docs/docs/_static/tutorials/injections/inj_20260913_0023.png"))
plt.axis("off")
plt.show()
```

```{figure} ../_static/tutorials/injections/inj_20260913_0023.png
:alt: Injection 0023 replay with a dedispersed pulse, frequency-time waterfall, DM search, candidate context and beam position.

Saved replay for inj_20260913_0023. The pulse is re-added to an upstream dump
for this diagnostic; this is not a recording of the live injected stream.
The matching search event is at 2026-09-13 22:27:02.351 UTC.
```

The dedispersed profile and waterfall put the pulse at zero time. The DM-time
panel shows how its significance changes with the trial dispersion measure.
The bottom panels show the nearby T1 candidates and the detection beam on sky.

The title's `width = 33.6 ms` labels the 32-sample search trial. This shot's injected FWHM was 23.3 ms; the matching hella kernel
has a FWHM of about 22.0 ms. Use `casm_t2.hella_kernel.kernel_fwhm_ms` when
comparing recovered widths.

Since 2026-09-22, `t3-replay-injection` always dedisperses and quotes the
title at the ledger DM (386.43 here, displayed at the trial value 386.00). The injected FWHM, amplitude and S/N, and hella's
recovered S/N and DM, are written as one line to the card JSON's
`injection.summary` field for the Slack thread; they never appear in the
figure title.

The ledger's `inject_utc`, 22:27:24.976 UTC, records when the injection was
sent. The event time in the plot describes the searched samples, which were
already buffered. Do not equate the two timestamps.

This replay is a single figure, drawn from the dump as recorded. The raw and masked
pair described under [Replay with hella's flags applied](#replay-with-hellas-flags-applied)
is not deployed, so no replay archived by the running system, this one included, has a
raw twin or a mask file.

## Read a miss before diagnosing it

Shot `inj_20260913_0021` was recorded as `missed_t1`. Its ledger reason says
no matching trial was found in beam 49 or its eight sky neighbours within the
matching time and DM window. Its requested DM was 886.65 pc cm⁻³ and injected
S/N was 20.61. There is no saved replay PNG in that row.

That locates the missing evidence at T1. It does not establish why the search
missed the pulse. Inspect the trial stream and observing conditions before
changing thresholds, beamforming or hardware.

The October 21 source correction requires the exact injected **global beam ID**
for both the recovery cluster's peak and raw T1 matches. T2 uses the same beam
rule when excluding injections from candidate triggers. A synthetic pulse is
added to one beam after beamforming; sky-neighbour matching belongs to real
on-sky events. Real-event clustering is unchanged. The correction went live on
October 21 at 19:05 UTC after approved restarts of `t2-inject` and `t2d`.
It does not rewrite old records
or the frozen examples above.

The subsequent arrival-window change went live on October 21 at 19:40:31 UTC
(12:40:31 PDT) with an approved injector-only restart. It snapshots candidate-file offsets and the cluster
primary key before submission. It checks only new reports every 5 s. Matching
requires the exact beam, peak DM within `max(2% of injected DM, 5)` pc cm^-3,
and kernel FWHM between `max(one sample, injected FWHM / 8)` and
`max(4 * injected FWHM, 16 ms)`. These tolerances are configurable.

A positive T1 match is recorded early. A matching cluster completes recovery.
No match becomes a T1 miss only after the configured deadline, initially 180 s
from submission. Dump and plot work runs during this wait. The hourly
cadence is independent of the deadline. Missing, incomplete or stalled output
produces `unconfirmed`. A same-stream output gap above
45 s invalidates a negative conclusion. No actual injection gulp is assumed.

This is an operational association. An unrelated new candidate can still match.
A saved width-veto label does not prove the injected pulse was broadened or
rejected. Historical rows and the worked examples above are unchanged.

The outcome categories have distinct meanings:

- `recovered`: a matching cluster exists, at any S/N.
- `missed_t1`: no matching raw search trial was found.
- `missed_t2`: matching T1 trials exist, but no matching cluster formed.
- `fire_failed`: the pulse was not sent; do not count it as a search miss.
- `unconfirmed`: output coverage cannot support a negative conclusion.

An unset outcome is unfinished or legacy bookkeeping, not automatically a
miss. `gate_trigger` records trigger eligibility separately; known injections
are excluded from ordinary candidate triggering by design.

For a recovery fraction, count only completed, fired shots. In the ledger
that is

```sql
SELECT outcome, COUNT(*) FROM injections
WHERE outcome IN ('recovered', 'missed_t1', 'missed_t2')
GROUP BY outcome;
```

`fire_failed` rows never reached the stream. NULL and `unconfirmed` outcomes
are also excluded from the denominator. Compare like DM,
width, S/N and observing conditions. A single recovery does not establish
full-array sensitivity.

## Saved miss evidence

The arrival watcher adds one nullable `match_evidence_json` field to each
existing injection row. It records tolerances, file offsets, progress gaps and
the first-match delay. It does not store raw T1 rows or create a database.
Reads are bounded and file handles close after each poll. The monitor can read
the existing outcome fields without a web or collector restart.

The October 21 update stores a reason category and evidence in four nullable
columns on the existing `injections` row: `miss_reason_code`,
`miss_evidence_json`, `miss_reason_version`, `miss_checked_utc`.
Storage grows with missed injections, not raw T1 traffic. The injector updates
these fields after reconciliation. A monitor page reads them without log scans.
Outcomes, gates and the original failure sentence stay unchanged.

Saved T1 categories distinguish nearby same-stream candidate-cap warnings, modelled
one-gulp overflow, both checks, missing candidate files and unclassified misses.
The log check covers 90 seconds after the FIFO write and retains at most three
warning lines. It does not identify the searched data-clock gulp. The current
one-gulp reference is not a measurement of a historical payload. Either check
can be a contributor; neither establishes the cause of a miss.
T2 categories use the saved width-veto, incomplete-gulp, storm-cap or other
reconciliation reason. T2 legacy or stale evidence is Not yet classified.
The monitor groups T1 into three bars: Candidate-cap warning, Pulse exceeds
one gulp and Unclassified. Cap warnings take priority when both checks apply.
Unavailable, legacy and stale evidence joins Unclassified. This display rule
preserves the saved categories, detailed evidence and recorded-evidence count.

In the casm-services environment, preview a backfill with the read-only default.

```bash
python -m casm_t2.inject_evidence --db "<t2_db>" --hours 720
```

It reads at most 16 MiB from the current HELLA log tail, once per batch, and
processes at most 1000 misses. Older cap evidence can be unavailable. `--apply`
requires approval and writes only the four evidence fields on existing rows.
It does not inject, replay or post to Slack. See the owning T2 operations manual.

## Fire a shot, or replay one

These commands belong to casm-services. Run them from its environment
under the approval that covers the operation.

The injection daemon fires scheduled shots. One forced shot, then exit:

```bash
t2-inject --once --beam 22 --dm 400 --fwhm-ms 10 --target-snr 30
```

`--inject-snr` sets the true matched-filter S/N instead; `--target-snr` sets
the S/N hella should report and is converted through the per-width
`rec_per_true` table. The amplitude in stream counts is solved numerically,
not analytically: the daemon reads the beam's live per-channel std from Redis,
divides it by the bandpass factor 1.4, and bisects for the smallest integer
amplitude whose uint8-truncated rendered pulse reaches the target S/N over the
searched channels. The live October 19 configuration lowered the amplitude
floor to 2 counts. The October 21 update raises the injected S/N draw floor
from 8 to 12, retaining the upper bound of 100 and power-law exponent 1.5. It then
applies width-dependent predicted-reported-S/N caps of 50, 40, or
`40*sqrt(12/FWHM_ms)`. DM spans 100-900 and FWHM spans 2.5-30 ms.
The amplitude floor and width-dependent caps are unchanged. These settings define the requested S/N distribution. In particular, injected
S/N 12 at FWHM 30 ms predicts reported S/N 9.24 under the current ratio table.
The higher draw floor does not guarantee detection or prevent candidate-cap losses.
The live HELLA threshold is 10 in its reported statistic. Recorded injected
S/N below 10 can recover above that threshold. Consult the current YAML before
choosing a forced shot; bright injections can fill the 10000-peak cap.

Rerender a shot from its retained dump:

```bash
t3-replay-injection --inject-id 675 \
  --dump "<cand_beam_dump_dir>/stream_0" \
  --out /tmp/inj_replay.png
```

`--inject-id` is the ledger row id, the database is opened read-only, and
`--no-pulse` renders the same dump untouched for comparison.

## Generate and recover an offline batch

From the casm-software environment, generate a batch and run Hella on it.
Use the local v1 executable and a GPU available on your machine.

```bash
batch-inject-frbs --outdir ./inj_test --ninj 10 --rng_seed 42
run-hella --input_dir ./inj_test --versions_to_run v1 --gpus 0 \
  --hella_v1_exe /path/to/hella-v1 --dm_min 20 --dm_max 2000
```

`run-hella` uses the batch's `injections_manifest.csv` to match candidates
against the injected pulses. Use `inject-frb` for a standalone filterbank.

The equivalent v2 options are `--versions_to_run v2` and `--hella_v2_exe`.
Set `hella_v1_exe` or `hella_v2_exe` in `site.toml` to use a configured
executable. Pass a comma-separated `--gpus` list to distribute the work.
Hella writes one summary CSV per version under `hella_summaries/` in the
input directory.

Plot selected recovery diagnostics from the v1 summary. Use `--plots all`
for the full set.

```bash
python -m casm_offline_frb_injector.plot_recovery \
  --summary ./inj_test/hella_summaries/casm_hella_refactored_summary.csv \
  --outdir ./recovery-plots --plots recall_snr,dm,frac_width
```

Plot names include `recall_snr`, `recall_dm`, `recall_width`, `snr`, `dm`,
`width`, `frac_dm`, `frac_width`, `frac_snr`, `dm_offset` and `dashboard`.

### Write and inspect a multi-beam injection

Set `--nbeams` for a beam-sequential filterbank and `--ibeam` for the
zero-based destination. Both injectors support these flags in synthetic mode.

```bash
inject-frb -o multibeam.fil --dm 50 --fwhm 2 --snr 20 \
  --nbeams 4 --ibeam 0 --nsamples 2048
inject-frb-dedigitized -o multibeam-dedigitized.fil --dm 50 --fwhm 2 --snr 20 \
  --nbeams 4 --ibeam 0 --nsamples 2048
```

Select the injected beam when making a dedispersed plot. For a single-beam
filterbank, leave out `beam=0`.

```python
from casm_io.filterbank import FilterbankFile
from casm_io.filterbank.plotting import plot_dedispersed_waterfall

fb = FilterbankFile("multibeam.fil", beam=0)
plot_dedispersed_waterfall(fb.data, fb.header, dm=50, output_path="beam0.png")
```

### Inject from Python

Use `FRBInjector` to write a synthetic filterbank. The de-digitized functions
return the samples, injection metadata and SIGPROC header for further analysis.

```python
from casm_offline_frb_injector import FRBInjector
from casm_offline_frb_injector.inject_frb_dedigitized import inject_into_file, inject_synthetic

FRBInjector(dm=50, fwhm_samples=2, target_snr=20, nsamples=2048).write("synthetic.fil")
data, metadata, header = inject_synthetic(dm=50, target_snr=20, fwhm_samples=2, nsamples=2048)
data, metadata, header = inject_into_file("synthetic.fil", dm=50, target_snr=20, fwhm_samples=2)
```

## Replay with hella's flags applied

Status: built on branch `hella-mask` (casm_t3 `240422f`, casm_t2 `c9d1d86`). Not
deployed; the deploy waits for operator approval. On the running system a replay is
one figure, drawn as recorded or, with `clean: hella`, through the offline replica of
hella's flagging stage.

With the branch, `t3-replay-injection` draws a pair when hella's flag records cover the
replay window for the injected global beam (illustrative command; the records exist only
after the deploy):

```bash
t3-replay-injection --inject-id 675 \
  --dump "<cand_beam_dump_dir>/stream_0" \
  --mask-records "<hella_masks>" \
  --out /tmp/inj_replay.png --raw-out /tmp/inj_replay_raw.png
```

- `--out` is drawn with hella's recorded flags applied, titled `synthetic replay; hella
  RFI flags applied`. The flags replace `--clean hella` for that figure.
- `--raw-out` is the same beam before flagging, titled `synthetic replay; before hella
  RFI flagging`.
- Both titles say "synthetic replay": the pulse is added by the tool to a recorded dump,
  and the records describe the live stream that carried the real injection. The flags
  were computed on that stream, without the replay's synthetic pulse.
- Without coverage, `--clean hella` keeps the offline replica (title `synthetic replay;
  offline replica of hella flagging`). With records requested and no `--clean`, the dump
  as recorded is labelled `hella RFI flags unavailable (<reason>)`. `--raw-out` without
  records writes only the raw figure.
- Both flags default to off. The card JSON written by `--card-json` gains `kind:
  "synthetic_replay"`, `hella_mask` and `replay.raw_plot`, and the mask is stored beside
  `--fil` as `<name>.mask.npz`.

In the injection daemon, casm_t2's `injection.replay.mask_records` (default `''`, off)
passes `--mask-records` to the replay command, and every replay command gets
`--raw-out <name>_raw.png`. Once the shot's own Slack message is up, the raw figure is
posted as a reply in its thread after the main figure. A failure to find or post it is
logged and changes nothing else; the ledger's `replay_posted` covers the main figure
only. The shot's archive directory gains `<name>_raw.png`, and `<name>.mask.npz` when
records covered the replay. Deploy `t3-replay-injection` before the scheduler restarts
on this casm_t2, because an older tool rejects `--raw-out`.

The masked figure is a diagnostic of the replay. The ledger's matched search cluster
still establishes recovery. The pair, the schema-2 event folder and the deploy order are
in [T2/T3 and event storage](../packages/t2-t3.md#hella-rfi-flags-and-the-schema-2-event-folder).

Continue to [T2/T3 and event storage](../packages/t2-t3.md).

## Provenance

Archive: `<events_root>/inj_20260913_0023/` (PNG and JSON copied
unmodified into `docs/_static/tutorials/injections/`). Ledger: `t2.sqlite`,
`injections` table, rows for `inj_20260913_0023` and `inj_20260913_0021`.
Selected fields for both shots are frozen in
`docs/docs/_static/tutorials/injections/frozen-records.json`; the live ledger can
change or reconcile after this page was written. The replay-pair section follows the
branch documentation of casm_t3 `240422f` and casm_t2 `c9d1d86`; it has not been run
against live hella records.
