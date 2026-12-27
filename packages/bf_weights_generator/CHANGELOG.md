# Changelog

All notable changes to `bf_weights_generator` are recorded here, newest first. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Fixed cells take `pols` (`[0]`, `[1]` or `[0, 1]`, default both pols). A one-pol cell keeps that
  pol's weights and sets the other pol to 0, so one weights file can carry one-pol and both-pol beams
  at the same position. The beam manifest, report and notebook list the pols of each cell. Cells
  without the key give byte-identical weights.
- `ib_from_cb` builds the incoherent-beam mask from the inputs that the coherent-beam file marks
  active, including inputs above 63.

### Fixed

- Fixed cells work on dual-pol layouts. Before, they raised in `AntennaMapping.active_antennas()`.
- Fixed cells refuse unknown keys, so a misspelt `pols` can no longer build a both-pol beam.
- The pointing check works on a fixed cell that leaves out antennas. Before, it reported NaN.
- Titles and footers of the transit plots no longer cover other labels.
- `h5py` is a dependency. Before, `uv sync --package bf_weights_generator` installed a package
  that could not be imported.

## [2.0.0] - 2026-12-26

### Added

- Tracking weights can be placed by polarization and CB antenna with `to_cb(layout)`.
- `python -m bf_weights_generator.deploy_bf_weights` names its replacement, `casm-deploy-weights` in casm-services, and the module still exports the DADA helpers.

### Changed

- The recipe docs name `primary_host` and `secondary_host`, the site keys `casm-deploy-weights`
  reads in casm-services.
- Require Python 3.11 or newer, as `casm_io` does.
- License changed from MIT to GPL-3.0, the license of `casm_io` and the other packages.
- Remove em dashes from comments, docstrings and messages.
- Document the DADA helpers and CB/IB output divisors, and point deployment examples to `casm-deploy-weights` in casm-services.
- Document the calibration recipe and give examples for all six weights commands.
- `pyproject.toml` declares the sibling packages it imports: `casm_io`,
  `casm_calibrator` and `casm_vis_analysis`.
- Dual-pol layouts (a `pol` column, one row per ADC input; the rebuilt array). `Array64Config` carries per-slot `cb_idx` (layout `cb_ant`) and `pol`; int8 packing places each SNAP slot at `[pol][cb_ant]` instead of duplicating one pol. `generate_combined_weights` and `compute_int8_weights` take `{pol: CalibrationWeights}` and reject a single cal when both pols are active. Layouts without a pol column produce byte-identical weights to before.
- `make_cal_and_weights`: the cal is solved per pol (`cal_<tag>_pol<p>.h5`), cal paths given back to the driver use a `{pol}` placeholder, and the subband check, pointing fit and diagnostics run per pol. Weights files are named by antenna count, not input count.
- Weights HDF5 stores per-slot `packet_idx`, `cb_idx` and `pol` under `array_config`; `recipe_verify.fit_beam` reads each pol at its CB slots.
- `recipe_diagnostics`: autocorrelations and the beamformed source check index visibilities by `vis_index`; the source check orders each pair and conjugates swapped pairs (vis_index need not rise with antenna_id).
- `make_cal_and_weights` reads visibilities from one directory: `vis_dir`, else the site value `vis_dir`. It no longer searches every `visibilities_*` directory under a root, which took minutes and read an observation once for each directory that linked to it.
- Site paths and correlator hosts come from `casm_io.site`. Recipes use the shared layout resolver.
- The Sun transit diagnostic title uses a colon in place of a dash. Reword the
  `.gitignore` comments.

### Breaking changes

- DADA helpers now live in `bf_weights_generator.weights_dada`. For uploads and restart defaults, use `casm-deploy-weights` from `casm_t2`.
- The upload helpers left the package: `write_to_pipe_path`, `PIPE_PATH_FMT` and `IB_PIPE_PATH_FMT` (exported from `bf_weights_generator`) and `deploy_bf_weights.save_defaults` are now in `casm_t2.weights_deploy` in casm-services, which `casm-deploy-weights` runs.
- `ArrayConfig` needs `positions_enu` and `GeometricBeamformer` needs an `ArrayConfig`; there is no default array. `DEFAULT_ANTENNA_POSITIONS`, `DEFAULT_N_ANTENNAS` and `STREAM_HOST` are no longer exported. Pass your own positions, `ArrayConfig(positions_enu=positions)`, or build the array from a layout with `Array64Config.from_csv(path)`; see `docs/api_reference.md`.

## [1.0.0] - 2026-12-22

### Changed

- Moved into the casm-software repository as `packages/bf_weights_generator`. The code is the
  same as in the standalone repository.
- The sections below this one are the standalone repository's changelog,
  kept as written.

## Standalone repository, 2026-09-18

### Added

- **`sawtooth_compare.py` / `casm-bf-sawtooth`**: cross-day baseline-phase sawtooth check with several calibrations overlaid on one day's fringe-stopped Sun data. One baseline per column, full-band phase vs frequency on top with each cal's prediction, residual after each cal below; CSV of full-band residual rms per (baseline, cal); prints the `imgcat` command. It replaces per-session sawtooth scripts.

## Standalone repository, 2026-05-17

### Fixed

- **`Array64Config` 72-slot mismatch**: allocations in `compute_int8_weights`, `generate_combined_weights`, and the legacy v1 HDF5 reader in `io.py` used the literal 64 instead of `len(array_config.positions_enu)`. Any antenna wired at SNAP 5, ADC 4-11 (slot index >= 64) would have produced a silent `IndexError`. All three sites now derive the slot count from the layout object.
- **`FrequencyConfig.freq_end_voltage_mhz` default reverted to 468.75 MHz**: the default had been silently advanced to 484.39 MHz (the `layout_64ant` upper edge), shifting all channel center frequencies by ~15.6 MHz for any caller using `FrequencyConfig()` without arguments. This broke bit-exact reproducibility of previously deployed int8 weights. The default is restored to 468.75 (the `layout_32ant` upper edge). Callers that need the current band must now call `FrequencyConfig.layout_64ant()` or `FrequencyConfig.from_format("layout_64ant")` explicitly.
- **`load_calibration_weights` NPZ fallback now uses `allow_pickle=False`**: the legacy NPZ path previously defaulted to `allow_pickle=True`. Every key consumed (weights, flags, ant_ids, freqs_hz / freqs_mhz, ref_ant_id, source) is a plain ndarray or scalar, so pickle is not needed.

### Changed

- **Docstrings updated to reflect 72-slot reality**: references to `snap_to_ant64 mapping` replaced with `antenna_ids mapping` throughout `snap_weights.py` and `io.py`. The `Array64Config` class docstring now explicitly calls out the legacy name and states that no separate "ant64" slot space exists.
- **Legacy examples moved to `examples/legacy/`**: scripts that referenced the removed `snap_to_ant64` / `ant64_to_snap` attributes and the old 64-slot allocation are now under `examples/legacy/` with a `README.md` explaining that they will not run against the current API.

### Added

- **`FrequencyConfig.layout_64ant()` classmethod**: returns a `FrequencyConfig` pinned to the post-Jan-27-2026 band (channel-0 center at 484.375 MHz). Use this instead of passing a raw `freq_end_voltage_mhz` value.
