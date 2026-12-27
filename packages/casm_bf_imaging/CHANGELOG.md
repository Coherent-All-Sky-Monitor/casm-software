# Changelog

All notable changes to `casm_bf_imaging` are recorded here, newest first. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- `BaselineSet` and `image_around_source` read each antenna's `vis_index` input.
  They read `packet_index`, which is another antenna on a layout with gaps.

## [1.1.0] - 2026-12-26

### Changed

- Drop the internal TODO list from the package.
- Require Python 3.11 or newer, as `casm_io` does.
- License changed from MIT to GPL-3.0, the license of `casm_io` and the other packages.
- Remove em dashes from comments, docstrings and messages.
- Document how to install the package and run phased-sum and calibrated imaging.
- Read imaging paths and antenna selections from the site configuration. The fitted layout now lives outside the package.
- `pyproject.toml` declares the sibling packages it imports: `casm_io`,
  `casm_vis_analysis` and `bf_weights_generator`.
- Reword the `.gitignore` comments; the ignore rules are unchanged.

## [1.0.0] - 2026-12-22

### Changed

- Moved into the casm-software repository as `packages/casm_bf_imaging`. The code is the
  same as in the standalone repository.
- The sections below this one are the standalone repository's changelog,
  kept as written.

## Standalone repository, 2026-05-16

### Changed

- `README.md` rewritten: removed stale `VOLTAGE_ANALYSIS/casm_io` references,
  documented current API surfaces (`make_altaz_image*`, `image_around_source`,
  `theoretical_snr`, `compute_image_snr`), added coordinate-convention diagram,
  and cross-linked sibling CASM repos (`casm_io`, `casm_vis_analysis`,
  `casm_calibrator`, `bf_weights_generator`).

### Note

No code changes to `casm_imaging/` modules in this session. All changes are
documentation only. The changelog entry exists to mark alignment between the
rewritten README and the current state of the codebase.
