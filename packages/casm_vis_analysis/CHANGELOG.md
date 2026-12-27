# Changelog

All notable changes to `casm_vis_analysis` are recorded here, newest first. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `casm-layout` and `casm-sync-wiring` take the grid cell of an input from
  `casm_measured_cells.csv` when the sky shows it at another cell than CAsMan
  gives. An input that CAsMan has corrected is not moved again, and one that was
  rewired after the measurement stops the command.

### Fixed

- `casm-layout apply` no longer replaces the current layout with one that leaves
  out wired inputs without a surveyed position or lacks columns of the current
  layout.

## [1.1.0] - 2026-12-26

### Changed

- The end-to-end notebook marks a weak antenna with plain text.
- Require Python 3.11 or newer, as `casm_io` does.
- Declare the GPL-3.0 license in the package metadata.
- Remove em dashes from comments, docstrings and messages.
- Stage CB DADA files locally in the end-to-end notebooks and point upload instructions to casm-services.
- Document analysis and layout commands and update the notebook walkthroughs.
- Layout files and visibility discovery use the configured `layout_dir` and `data_root` from `casm_io.site`.
- Every reader of the visibility triangle (fringe stop, runners, autocorrelations)
  takes the row from the mapping's `vis_index` instead of `packet_index`.
- `pyproject.toml` declares `bf_weights_generator`, which `beam_validation`
  and `casm-validate-bf-weights` import.
- Reword the `offsource` docstrings and the `.gitignore` comments.

## [1.0.0] - 2026-12-22

### Changed

- Moved into the casm-software repository as `packages/casm_vis_analysis`. The code is the
  same as in the standalone repository.
- The sections below this one are the standalone repository's changelog,
  kept as written.

## Standalone repository, after 2026-05-16

### Added
- `casm-layout` CLI (`layout/cli.py`): friendlier front door over the two-stage layout pipeline, with four verbs: `status` (one-line diff summary), `diff` (full position-level + wiring-row diff), `preview` (print the layout `apply` would write, per-row marked against the current one), `apply` (confirm, then regenerate `casm_wiring.csv` and the dated consumer layout CSV). Every invocation pulls the latest CAsMan DB snapshot from GitHub first (checksum-skip if unchanged; `--offline` to skip). Registered as a `_COMMANDS` entry so `run("casm-layout ...")` works from notebooks, and as a `[project.scripts]` entry point in `pyproject.toml`.
- `casm-layout preview`: renders the candidate layout as an aligned fixed-width table (one line per occupied `(snap, adc)` input, marked `+`/`~`/`-` against the current layout, with a `was:` line for changed rows), or with `-o FILE` writes the full candidate CSV (identical to what `apply` would write) without otherwise touching the layout dir. Backed by `render_preview_table` / `occupied_count` in `layout/diff.py`.
- `layout/diff.py`: position-level diff between the current layout CSV and a freshly built CAsMan candidate, keyed by `(snap, adc)`. `resolve_current_layout` locates the current layout file (`current` symlink, else newest dated CSV, else legacy filename); `diff_layouts` categorizes changes as added/removed/moved/enabled/disabled/changed; `summarize_diff` renders the one-line summary; `print_diff` renders the full section listing.
- `layout/casman_pull.py`: `pull_casman(offline=False, force=False)`: explicit, controllable CAsMan GitHub-releases pull (replaces relying on CAsMan's inert import-time auto-sync check), with an offline/local-copy fallback and a loud stderr warning when the network pull fails.

### Changed
- `layout/sync.py`: extracted `build_wiring_candidate(snap_map, overrides)` out of `run_sync_wiring` as a standalone, file-I/O-free function (takes/returns DataFrames) so `casm-layout` can build a candidate without writing to disk; `run_sync_wiring` now calls it internally. `main()` now prints a one-line tip pointing at `casm-layout` before running.
- `layout/build.py`: extracted `build_layout_dataframe(wiring_df, positions_df)` out of `run_build_layout` as a standalone, file-I/O-free transform (merge on plank/element, ENU projection, CAsMan annotation, padding, column selection); `run_build_layout` now calls it internally. `main()` now prints a one-line tip pointing at `casm-layout` before running.
- `casm-sync-wiring` and `casm-build-layout` remain available unchanged for scripted/advanced use, now documented as legacy in favor of `casm-layout`.

## Standalone repository, 2026-05-16

### Added
- `beam_power.py`: applies calibration weights and fringe-stop, returns beam-power vs time per source
- `beam_validation.py`: offline validation of int8 beamforming weights via beam-grid analysis; public API is `validate_source`, `find_source_beam_transits`, `load_beams_from_int8`
- `offsource.py`: quiet-window finder, static-visibility builder, and static-visibility subtractor
- `plotting/delay_diag.py`: delay diagnostic plots
- `casm-fit-positions` CLI entry point (`cli:fit_positions_main`)
- `casm-validate-bf-weights` CLI entry point (`cli:validate_bf_weights_main`)
- `casm-viz-data-span` CLI entry point (`cli:data_span_main`)
- Two walkthrough notebooks: `casm_calibration_beamforming_walkthrough.ipynb`, `casm_pulsar_search_walkthrough.ipynb` (saved to canonical notebook dir with outputs)
- `tests/test_offsource.py`, `tests/test_beam_validation.py`

### Fixed
- `casm-fit-positions --rfi-mask`: `NameError` on `freq_mhz` used before assignment; check now runs inside the per-obs loop after `freq_mhz` is assigned
- `plot_phase_vs_freq` return-type contract: now consistently returns `list[Figure]`; `runners.py` callers updated to `.extend` rather than `.append`
- `beam_power_vs_time` cal-frequency alignment: was length-only; now checks values so a mismatched frequency grid raises immediately
- `np.load(allow_pickle=False)` enforced on all user-provided RFI mask paths in `cli.py` and `runners.py`
- `load_beams_from_int8`: added schema, version, and required-key guards on HDF5 open; malformed files raise `ValueError` naming the missing field

### Changed
- `.gitignore` extended with scratch patterns: `notebooks/images/`, `svd_*.png`, `*.jpg`, `pdmp.*`, `delay_diagnostics_example.py`
- `notebooks/end_to_end.ipynb`: outputs stripped (36 MB -> 61 KB)
- `notebooks/end_to_end_verify.ipynb`: outputs stripped (12 MB -> 48 KB); canonical walkthroughs retain outputs
