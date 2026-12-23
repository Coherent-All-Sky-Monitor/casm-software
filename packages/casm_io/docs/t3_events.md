# T3 event folders

T3 writes each candidate to `<events_dir>/<candname>/` on the recording node.
`t3-collect` mirrors remote folders to the collection node. This page
specifies the folder layout and `casm_io.candidates.load_event`, which reads both
layouts. Design: casm-wiki `decisions/2026-10-13-hella-mask-figures-and-event-folder.md`.

## Schema 2 (from the 2026-10-13 deploy)

| file | content |
|---|---|
| `<candname>.png` | figure with hella's RFI mask applied; posted to #candidates |
| `<candname>_raw.png` | same figure before hella flagging; posted as a thread reply |
| `<candname>.json` | summary, below |
| `<candname>.fil` | detection beam, single-beam float32 SIGPROC (unchanged from schema 1) |
| `<candname>.mask.npz` | hella's mask aligned to the fil, see `hella_masks.md`; absent when no hella record covered the dump |
| `<candname>.t1.csv` | T1 trials around the event |
| `<candname>.clusters.csv` | T2 clusters of the trigger gulp |
| `<candname>.beams.csv` | beam pointings of the weights in force |
| `<candname>.manifest.json` | written last: every product with size and sha256 |
| `.slack` | posting marker written by `t3-collect` on the collection node |

### Summary JSON

Top-level candidate fields keep the trigger card's names: `candname`,
`event_utc`, `snr`, `dm`, `width` (log2 boxcar index), `beam`, `local_beam`,
`stream`, `samp`, `n_beams`, `n_members`, `sky_extent_deg`, `trigger_reason`,
`source`, `sky`, `data_available`. `t3-collect`'s Slack caption and casm_monitor
read these names, so they do not move. Then:

| key | content |
|---|---|
| `schema` | 2 |
| `width_ms` | boxcar width in ms |
| `trigger` | `gulp`, `n_trials_total`, `n_clusters_total`, `n_gulp_dup` (other eligible clusters in the gulp, not dumped), truncation flags; also the card's `n_raw`, `n_width_dropped`, `n_shed`, `samp_lo`, `samp_hi` and the context window `context_window_s`. None for a card without a `gulp` block |
| `rules` | thresholds t2d applied (the card's `gulp.rules`) |
| `storm` | the card's `gulp.storm` |
| `dump` | `utc_start`, `utc_stop`, `sample0`, `nsamp`, `host` |
| `products` | file names of the files above |
| `provenance` | `obs_utc_start`, `weights_id`, `beam_fwhm_x_deg`, `beam_fwhm_y_deg`, `t2d_commit`, `t3_commit`, `hella_binary_md5`, `hella_cfg_sha256`, `hella_flag` (flag1, flag2, SumThreshold parameters), `sub_incoh`, `utc_clock` |
| `hella_mask` | `file`, `coverage`, `searched`, `flagged_fraction`, `channels_fully_flagged`, `gulps`; or `{"file": null, "reason": ...}` |
| `kind` | `candidate`, or `synthetic_replay` for injection replays |

`hella_mask.searched` is the fraction of the dump window's samples whose gulp record
has `n_beams_searched` above this beam's index in its stream: whether hella's search
step that ran right after flagging that gulp reached the beam. It is not per-sample
search coverage. hella searches a gulp's samples over several consecutive steps (its
rewind buffer is longer than a gulp) and skips the first steps of an observation, so
an event hella reported can sit in a gulp with `searched` 0 (docs/hella_masks.md,
"Reading rules").

The Slack figure's title carries `(partial coverage)` when `coverage` is below 1 over
the whole dump window. The normalisation statistics use
the whole window, so the suffix can appear when the plotted span itself is covered.

Not carried: the card's `gulp.trials`, `gulp.clusters`, `context.members`,
`pointings` arrays (now CSVs) and `dump_dir`, `dump_files` (the dump is deleted
after plotting). Slack timestamps stay in `.slack`: the JSON is mirrored from
the recording node by `rsync -a` and must stay unchanged on the collection node.

### Manifest

`<candname>.manifest.json` is written after every other product:
`{"schema": 2, "files": {name: {"bytes": n, "sha256": hex}}}`. A folder without
a manifest is incomplete; `t3-collect` does not post it, and readers report it
as incomplete rather than guessing.

### `.slack` marker

One line per post, `posted <iso> ts=<ts> channel=<id> kind=<main|raw|raw_unthreaded>`,
or `skipped stale <iso>`. The main post and the raw thread reply are tracked
separately, so a failed thread reply is retried without reposting the main
figure. `kind=raw_unthreaded` is the raw figure posted as its own message, with
the candidate link in its caption, when the main post's `ts` is unknown and no
thread can be made. Schema-1 markers have a single `posted ... ts=...` line.

### CSV files

Header row, comma separated, one row per item.

`<candname>.t1.csv`, one deduplicated table of the card's `gulp.trials` and
`context.members`, sorted by `dt_s`. A row present in both arrays appears once
(origin `both`). Identical rows repeated inside one array stay repeated, because they
are separate candidates and the clusters' `n_trials` count them:

| column | unit | content |
|---|---|---|
| `dt_s` | s | trial time relative to the event |
| `beam` | | global beam |
| `dm` | pc cm^-3 | |
| `snr` | | hella-reported S/N |
| `width_idx` | | log2 boxcar index |
| `cluster_id` | | T2 cluster in the trigger gulp, -1 if not in it |
| `in_trigger_gulp` | 0/1 | the trial was in the gulp T2 clustered |
| `origin` | | `gulp`, `context` or `both`: which card array it came from |

`<candname>.clusters.csv`: `id`, `peak_dt_s`, `peak_beam`, `peak_dm`,
`peak_snr`, `peak_width_idx`, `n_trials`, `n_beams`, `beams` (`beam:snr`
pairs joined by `;`), `sky_extent_deg`, `dm_lo`, `dm_hi`, `outcome`, `detail`.

`<candname>.beams.csv`: `beam`, `alt_deg`, `az_deg` for all 512 beams.

The candidate tree `<candidates_dir>/<candname>/` on the collection node,
which `t3-collect` posts from, receives the same summary JSON, both PNGs and the
manifest.

## Schema 1 (2026-09-09 to deploy)

`<candname>.png`, `<candname>.fil`, `.slack`, and `<candname>.json` holding the
whole trigger card plus `host`, `dump_files`, `n_samples`, `plot`, `fil`,
`data_available`. No `schema` key. Folders are never rewritten.

## API

```python
from casm_io.candidates import load_event

ev = load_event("<events_dir>/261013nnuclj")
ev.schema            # 1 or 2
ev.summary           # dict, schema-2 summary keys (built from the card for schema 1)
ev.trials            # pandas DataFrame, t1.csv columns
ev.clusters          # pandas DataFrame, clusters.csv columns
ev.beams             # pandas DataFrame, beams.csv columns
ev.mask              # hella_mask.MaskWindow or None
ev.slack             # list of dicts parsed from .slack
ev.fil, ev.png, ev.raw_png   # paths or None
ev.complete          # manifest present and every file in it checks out (not: every optional product exists)
ev.problems          # why not, one string per finding
```

`load_event(event_dir, *, verify=False, load_mask=True)` returns a `T3Event`; the
folder name is the candidate name. It raises `FileNotFoundError` when
`<candname>.json` is absent and `ValueError` for a `schema` above 2. A missing CSV
reads as an empty table with the right columns and a line in `problems`.

- **Schema detection**: a `schema` key of 2 in the JSON, otherwise schema 1.
- **Schema 1**: `summary` is `summary_from_card` applied to the card, with
  `dump` taken from `dump_utc_start`, `dump_utc_stop`, `n_samples`, `host` (`sample0`
  is None), `hella_mask` `{"file": null, "reason": "schema 1 event, ..."}`, and `schema`
  set to 1. The tables come from the card's arrays by the same functions the writer
  uses. `complete` is True when the PNG exists; the old layout had no manifest.
- **Schema 2**: `summary` is the JSON as written; the tables read the CSVs with
  round-trip float parsing, so values equal the card's. `ev.mask` is loaded from the
  file named in `hella_mask.file` unless `load_mask=False`.
- **Manifest**: `complete` is False without `<candname>.manifest.json`, when a listed
  file is missing or has another size, when the manifest lacks the summary JSON or a
  product the summary names, or when it cannot be read. `verify=True` also re-hashes
  every listed file (the .fil is tens of MB) and reports a sha256 mismatch.
  `complete` means the manifest exists and the files it lists are intact. It does not
  mean every optional product exists: an event whose .fil failed to write is complete
  with `ev.fil` None, and `ev.mask` is None when no mask was stored.
- **`.slack`**: `parse_slack(text)` returns one dict per line with `status`
  (`posted`, `skipped` or `unknown`), `time`, `ts` (a string, kept exact), `channel`,
  `kind` (`main`, `raw` or `raw_unthreaded`) and `reason` (`stale` for skipped lines), plus the raw
  `line`. A posted line without `kind=` is a schema-1 marker and reads `kind` `main`.

### Writer helpers

casm_t3 builds a schema-2 folder with these, so the schema lives in one module. All
files are written to a temporary name and renamed.

| function | does |
|---|---|
| `product_names(candname, *, mask=True)` | the file name of each product by role (`png`, `raw_png`, `json`, `fil`, `mask`, `t1`, `clusters`, `beams`, `manifest`); `mask` None when `mask=False` |
| `summary_from_card(card, *, products, dump, provenance, hella_mask, kind="candidate")` | the summary dict. Candidate fields keep the card's names and values (`data_available` is copied, None when the card has none). `dump` has `utc_start`, `utc_stop`, `sample0`, `nsamp`, `host`; `provenance` has any of the keys above, with `obs_utc_start`, `weights_id` and the beam FWHMs defaulting to the card's; a caller value of None never replaces a card value. `kind` is `candidate` or `synthetic_replay`. |
| `hella_mask_block(win, file=None, reason=...)` | the `hella_mask` entry: `{"file": file, **hella_mask.summarize(win)}`, or `{"file": null, "reason": ...}` when `win` is None or covers no sample |
| `write_sidecars(event_dir, candname, card)` | `t1.csv`, `clusters.csv`, `beams.csv`; returns the three paths |
| `write_summary(event_dir, candname, summary)` | `<candname>.json`, indent 2 |
| `write_manifest(event_dir, candname)` | `<candname>.manifest.json` over every `<candname>*` file in the folder except the manifest and `.tmp` files; call it last |
| `trials_table(card)`, `clusters_table(card)`, `beams_table(card)` | the three DataFrames, column order in `T1_COLUMNS`, `CLUSTER_COLUMNS`, `BEAM_COLUMNS` |
| `cluster_beams(cell)` | parse a `beams` cell, `"285:14.0;327:13.19"`, into `[(285, 14.0), (327, 13.19)]` |

Table rules. `trials_table` sorts by `dt_s` (stable). A row only in
`context.members` gets `cluster_id` -1, `in_trigger_gulp` 0 and origin `context`; a row from
`gulp.trials` gets `in_trigger_gulp` 1, so with `trials_truncated` an unlisted trial of the
gulp reads 0. `clusters_table` writes `beams` as `beam:snr` pairs joined by `;` and
`n_beams` as their count. A card without a `gulp` block gives only context rows and no
clusters. `summary["trigger"]["n_gulp_dup"]` counts clusters with outcome
`also_triggerable` among those the card lists. `width_ms` is `2 ** width * tsamp * 1e3`, rounded to 6 decimals; this holds for hella's `WIDTH_RATIO` of 2.0.
