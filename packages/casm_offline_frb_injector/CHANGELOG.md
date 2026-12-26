# Changelog

All notable changes to `casm_offline_frb_injector` are recorded here, newest first. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-26

### Added

- `--fixed_scale` (`fixed_scale=` in `inject_frb`, `inject_synthetic` and `inject_into_file`) injects the pulse at one scale with no S/N correction, for RFI tests. The metadata records `scale_factor` and `fixed_scale_mode`.
- `python -m casm_offline_frb_injector.reference_scales` prints the scale for each S/N and width on a reference filterbank.

### Changed

- Require Python 3.11 or newer, as `casm_io` does.
- Declare the GPL-3.0 license in the package metadata.
- Remove em dashes from comments, docstrings and messages.
- Document synthetic and de-digitized injection, batch generation and Hella recovery.
- Read executable paths from the site configuration for the selected Hella versions.
- Reword the `.gitignore` comments; the ignore rules are unchanged.

### Fixed

- `inject_into_file` returns the input file's SIGPROC header unchanged, without the keys sigpyproc adds when it reads a file, so the written file reads back.
- Tests follow `CandidateMatcher.effective_dm_window` and the expected boxcar index with the kernel narrowing.
- The old-versus-new S/N comparison uses a fixed seed and passes when the de-digitized injector is at least as accurate. Both injectors draw the same noise, so they recover the same S/N (20.8, 50.4 and 99.8 for targets 20, 50 and 100), and the strict "closer to target" check failed at random.

## [0.1.0] - 2026-12-22

### Changed

- Moved into the casm-software repository as `packages/casm_offline_frb_injector`. The code is the
  same as in the standalone repository.
