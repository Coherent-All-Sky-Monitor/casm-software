# CLI Reference

The visibility, layout and solar waterfall commands are registered in `pyproject.toml`. Run a command with `--help` for its options.

## Common flags

All three primary commands (`casm-autocorr`, `casm-waterfall`, `casm-fringe-stop`) accept:

| Flag | Type | Default | Description |
|---|---|---|---|
| `--data-dir` | path | none | Directory containing one observation's binary files |
| `--obs` | str | none | Observation start timestamp `YYYY-MM-DD-HH:MM:SS`; omit to use time-range mode |
| `--data-root` | path | `<data_root>` | Root to scan for `visibilities_*` dirs when `--obs` is omitted |
| `--format` | str or path | required | Format name (`layout_64ant`, `layout_32ant`) or path to JSON |
| `--layout` | path | command-specific | `AntennaMapping`-compatible CSV. Fringe stopping uses the current layout when omitted. Autocorrelation and waterfall use the SNAP selection. |
| `--output-dir` | path | `./output` | Directory for saved figures and NPZ files |
| `--time-start` | str | none | Window start `"YYYY-MM-DD HH:MM:SS"` |
| `--time-end` | str | none | Window end `"YYYY-MM-DD HH:MM:SS"` |
| `--time-tz` | str | `UTC` | IANA timezone for `--time-start`/`--time-end` |
| `--freq-order` | str | `descending` | Frequency axis order: `descending` (native) or `ascending` |
| `--nfiles` | int | none | Limit the read to this many files |
| `--skip-nfiles` | int | 0 | Skip this many files before reading |
| `--show` | flag | off | Render plots inline (Jupyter); skip disk save |

## Data selection

Run `casm-viz-data-span` to find the observation IDs and time ranges on disk.
An ID is the UTC filename prefix. Give `--data-dir` with `--obs`. Add
`--time-start` and `--time-end` to trim the observation or use `--nfiles`
with `--skip-nfiles` to read a file subset.

```bash
casm-viz-data-span --data-dir /path/to/visibilities --format layout_64ant
casm-waterfall --data-dir /path/to/visibilities --obs 2026-06-28-19:00:00 \
  --format layout_64ant --snaps 0 --nfiles 2 --skip-nfiles 1 \
  --freq-range-mhz 420,430 --output-dir ./plots
```

For a time range across observations, omit `--obs` and give both time bounds.
Use `--data-dir` to search one directory or `--data-root` to discover
`visibilities_*` directories. The reader stitches the selected data and warns on gaps.
The commands below show this mode. File-count options apply to single observations.

## casm-autocorr

Per-SNAP autocorrelation power spectra. One panel per ADC, grouped by SNAP.

```bash
casm-autocorr \
  --format layout_64ant \
  --layout "<layout_csv>" \
  --time-start '2026-05-06 06:00:00' \
  --time-end   '2026-05-06 10:00:00' \
  --time-tz    America/Los_Angeles \
  --data-root  "<data_root>" \
  --output-dir ./output
```

Extra flags:

| Flag | Default | Description |
|---|---|---|
| `--scale` | `dB` | Y-axis scale: `dB` or `linear` |
| `--ncols` | `4` | Columns in the panel grid |

## casm-waterfall

Upper-triangle waterfall matrix. Diagonal shows autocorrelation power; upper triangle shows cross-correlation phase.

With `--layout`, the runner derives the input set from active antennas. Add
`--include-inactive` to include disabled rows. With `--snaps` and no layout,
it selects the inputs on those SNAPs. In either case it passes the selected
indices to `casm_io` as `inputs=` and memory-maps only their upper triangle,
including autocorrelations. In Python, `run_waterfall` returns the selected
input indices as `inputs` and their count as `nsig` alongside the reduced cube.

```bash
casm-waterfall \
  --format layout_64ant \
  --layout "<layout_csv>" \
  --time-start '2026-05-06 06:00:00' \
  --time-end   '2026-05-06 10:00:00' \
  --time-tz    America/Los_Angeles \
  --data-root  "<data_root>" \
  --output-dir ./output
```

Extra flags:

| Flag | Default | Description |
|---|---|---|
| `--split-max` | `16` | Maximum antennas per figure (splits into multiple figures) |
| `--diag-spectra` | off | Plot 1D power spectra on the diagonal |
| `--pub` | off | Save publication-quality PDF output |

## casm-fringe-stop

Fringe-stop toward a named source, optionally fit and correct delays, produce diagnostic plots.

```bash
casm-fringe-stop \
  --format layout_64ant \
  --layout "<layout_csv>" \
  --time-start '2026-05-06 06:00:00' \
  --time-end   '2026-05-06 10:00:00' \
  --time-tz    America/Los_Angeles \
  --data-root  "<data_root>" \
  --ref-ant 10 \
  --source sun \
  --sign -1 \
  --delay-model linear \
  --antenna-delays \
  --save-npz \
  --output-dir ./output
```

Extra flags:

| Flag | Default | Description |
|---|---|---|
| `--ref-ant` | required | Antenna ID to use as the phase reference |
| `--source` | `sun` | Source name: `sun`, `cas-a`, `cyg-a`, `tau-a`, `b0329-54` |
| `--sign` | `-1` | Fringe-stop sign convention; **always -1 for CASM data** |
| `--min-alt` | `10.0` | Minimum source altitude in degrees for the transit time mask |
| `--delay-model` | none | One or more model names: `linear` (recommended), `per_freq_phasor` |
| `--antenna-delays` | off | Decompose baseline delays into per-antenna contributions |
| `--save-npz` | off | Save fringe-stopped visibilities to NPZ |
| `--rfi-mask` | none | Path to an RFI mask file |

To use a single observation instead of a time range:

```bash
casm-fringe-stop \
  --obs 2026-05-06-06:00:00 \
  --data-dir "<vis_dir>" \
  --format layout_64ant --ref-ant 10
```

## casm-viz-data-span

Survey a directory and print observation start times, durations, and file counts.

```bash
casm-viz-data-span \
  --data-dir "<vis_dir>" \
  --format layout_64ant
```

An observation ID is its start timestamp. An observation may run many hours; check this before assuming a window is not on disk.

## casm-fit-positions

Fit antenna ENU positions by minimising circular variance of fringe-stop coherence vs position offset. Used to correct position entries in the layout CSV.

```bash
casm-fit-positions \
  --data-dir "<vis_dir>" \
  --obs 2026-03-20-05:55:45 \
  --format layout_64ant \
  --layout "<layout_csv>" \
  --ref-ant 10 \
  --source sun \
  --sign -1 \
  --metric circvar \
  --axis x \
  --x-range=-4,4 \
  --x-step 0.05 \
  --time-start '2026-03-21 10:00:00' \
  --time-end   '2026-03-21 15:00:00' \
  --time-tz    US/Pacific \
  --output-dir ./output \
  --output-layout corrected_layout.csv
```

Extra flags:

| Flag | Default | Description |
|---|---|---|
| `--metric` | `circvar` | Optimisation metric: `circvar` (circular variance) |
| `--axis` | `x` | Position axis to scan, `x` or `y` |
| `--x-range` | `-4,4` | Scan range in metres as `lo,hi` |
| `--x-step` | `0.05` | Scan step in metres |
| `--cross-plank` | off | Fit antennas across the plank (E-W) separately |
| `--output-layout` | none | Write corrected layout CSV to this path |

## casm-validate-bf-weights

Compare predicted source crossings with beam power in recorded visibilities. Use the calibration that generated the int8 weights.

```bash
casm-validate-bf-weights /tmp/weights_int8.h5 \
  --cal-h5 /tmp/cal_demo.h5 \
  --time-start "2026-05-08 11:30" \
  --time-end   "2026-05-08 14:30" \
  --time-tz    America/Los_Angeles \
  --data-root  "<data_root>" \
  --format     layout_64ant \
  --layout     "<layout_csv>" \
  --sources    sun cas-a cyg-a tau-a \
  --freq-band  405 433 \
  --output     /tmp/bf_validation.png
```

Extra flags:

| Flag | Default | Description |
|---|---|---|
| `--cal-h5` | required | HDF5 calibration used to generate the int8 file |
| `--sources` | `sun cas-a cyg-a tau-a` | Space-separated source names to test |
| `--freq-band` | `405 433` | Two values: `lo hi` MHz for the power freq-mean |
| `--output` | none | Save the validation figure to this path |

## casm-layout

The primary interface to the antenna-layout pipeline. It provides `status`, `diff`, `preview` and `apply`. By default it pulls the latest
CAsMan database snapshot from GitHub releases first (checksum-skip if
already current; falls back to the local copy with a loud warning if
offline). Geographic coordinates come from the surveyed positions CSV;
CAsMan decides which antenna occupies which grid cell and how it is wired,
except for inputs listed in `casm_measured_cells.csv` (see below).
The diff is reported per `(snap, adc)`.

```bash
casm-layout status   # pull CAsMan, print a one-line diff summary (read-only)
casm-layout diff     # pull CAsMan, print the full position + wiring-row diff (read-only)
casm-layout preview  # print the layout apply would write, marked against the current one (read-only)
casm-layout apply    # show the diff, confirm, then rewrite casm_wiring.csv + the dated layout CSV
```

`status` prints a one-line summary, e.g.:

```
8 antenna positions differ (4 removed, 4 enabled); 3 wiring-metadata changes
run 'casm-layout diff' for details
```

`diff` additionally lists, per `(snap, adc)`: `ADDED` / `REMOVED` / `MOVED` /
`ENABLED` / `DISABLED` / `CHANGED` position-level sections, then a
wiring-row detail section (added/removed/changed CAsMan rows).

`preview` prints the candidate layout `apply` would write as an aligned
table, one line per occupied `(snap, adc)` input in `(snap, adc)` order,
each row marked `+` (added/enabled), `~` (moved/metadata-changed, with a
`was:` line showing the old values), or a space (unchanged). Inputs present
in the current layout but gone from the candidate are listed afterwards with
`-`. Padding rows for unconnected inputs are omitted from the table.
`-o FILE` / `--output FILE` writes the full candidate CSV (padding rows
included, exactly what `apply` would write) to `FILE` instead of printing the
table. `preview` never touches the layout dir; only `-o` writes, and only to
the path given.

`apply` shows the diff, asks `Apply these changes? [y/N]` (skip with
`-y`/`--yes`), rewrites `casm_wiring.csv` (`.bak` backup; aborts if CAsMan
returns fewer than 5 chassis-1 P1 antennas unless `--force` is passed),
rebuilds the dated `casm_antenna_layout_YYYY-MM-DD.csv`, and atomically
repoints the `current` symlink at it. It writes nothing when a wired input has
no surveyed position, or when the current layout has a column that the new one
lacks (`pol` or `vis_index` of a two-polarization layout). `--force` writes
anyway.

| Flag | Description |
|---|---|
| `--offline` | Skip the GitHub pull; use the local CAsMan copy (may be stale, no freshness check). |
| `--positions` | Positions CSV (default: `antenna_layout_april_ovro.csv`) |
| `--overrides` | Wiring overrides CSV (default: `casm_wiring_overrides.csv`) |
| `--snap-map` | Trusted `(chassis, slot) -> (feng_id, snap_ip)` map (default: `casm_snap_map.csv`) |
| `--measured-cells` | Grid cells measured on the sky (default: `casm_measured_cells.csv`) |
| `--wiring` | Wiring CSV (default: `casm_wiring.csv`) |
| `--layout-dir` | Directory holding the layout CSVs + `current` symlink (default: `CASM_LAYOUT_DIR` or `layout_dir` in site.toml) |
| `-o`, `--output` | (`preview` only) Write the full candidate layout CSV to this file instead of printing the table. |
| `-y`, `--yes` | (`apply` only) Skip the interactive confirmation prompt. |
| `--force` | (`apply` only) Bypass the <5-antenna sanity guard and the check for lost inputs and columns. |

Conflict policy: **CAsMan wins**. Hand-edits to `casm_wiring.csv` do not
survive `apply`. Encode them as override rows in
`casm_wiring_overrides.csv` (`add`, `disable`, or `replace`, keyed by
`(chassis, slot, adc)`). Default overrides path:
`<layout_dir>/casm_wiring_overrides.csv`.

### Measured cells

When the sky shows an input at another grid cell than CAsMan gives, list it in
`<layout_dir>/casm_measured_cells.csv`. The commands only read CAsMan; this file
corrects what they derive from it.

| Column | Meaning |
|---|---|
| `chassis`, `slot`, `adc` | The SNAP input |
| `plank`, `element` | Grid cell measured on the sky |
| `casman_plank`, `casman_element` | Grid cell CAsMan gave when it was measured |

An input that CAsMan still gives at the old cell moves to the measured one. An
input that CAsMan now gives at the measured cell stays there. If CAsMan gives
any other cell, the input was rewired after the measurement: the command stops
and names it. Measure again after cabling work, because a changed cable does not
show in CAsMan until someone records it. Overrides apply after this file.

Python API: `layout.casman_pull.pull_casman`,
`layout.sync.build_wiring_candidate`, `layout.sync.apply_measured_cells`, `layout.build.build_layout_dataframe`,
`layout.diff.{resolve_current_layout, diff_layouts, summarize_diff}`. Also
runnable via the in-process dispatcher: `run("casm-layout diff")`.

## casm-sync-wiring (legacy)

Lower-level stage behind `casm-layout`: pull CAsMan and regenerate
`casm_wiring.csv` directly. Prints a tip pointing at `casm-layout` on every
run. Kept for scripted/advanced use.

```bash
casm-sync-wiring           # dry-run: show diff vs current wiring CSV
casm-sync-wiring --apply   # write new CSV (backs up .bak first)
casm-sync-wiring --pull    # force fresh GitHub pull of CAsMan DB before sync
casm-sync-wiring --force   # bypass the minimum-antenna sanity check
```

Abort condition: CAsMan returns fewer than 5 chassis-1 P1 antennas. Pass `--force` to proceed anyway.

Grid cells come from `casm_measured_cells.csv` beside the target where it lists the input, as in `casm-layout`.

Conflict policy: **CAsMan wins**. Hand-edits to `casm_wiring.csv` do not survive `--apply`. Encode them as override rows in `casm_wiring_overrides.csv` (`add`, `disable`, or `replace`, keyed by `(chassis, slot, adc)`). Default overrides path: `<layout_dir>/casm_wiring_overrides.csv`.

## casm-build-layout (legacy)

Lower-level stage behind `casm-layout`: build the `AntennaMapping`-compatible
consumer CSV from `casm_wiring.csv` plus hand-measured ENU positions
directly. Prints a tip pointing at `casm-layout` on every run. Kept for
scripted/advanced use.

```bash
casm-build-layout                  # rebuild using current wiring CSV
casm-build-layout --check-casman   # rebuild + show diff against CAsMan DB
```

The output CSV is the file you pass as `--layout` to the three primary CLIs.
