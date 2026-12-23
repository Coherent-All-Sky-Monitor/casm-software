# Changelog

All notable changes to `casm_offline_frb_injector` are recorded here, newest first. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Require Python 3.11 or newer, as `casm_io` does.
- Declare the GPL-3.0 license in the package metadata.
- Remove em dashes from comments, docstrings and messages.
- Document synthetic and de-digitized injection, batch generation and Hella recovery.
- Read executable paths from the site configuration for the selected Hella versions.
- Reword the `.gitignore` comments; the ignore rules are unchanged.

### Fixed

- Tests follow `CandidateMatcher.effective_dm_window` and the expected boxcar index with the kernel narrowing.
- The old-versus-new S/N comparison uses a fixed seed and passes when the de-digitized injector is at least as accurate. Both injectors draw the same noise, so they recover the same S/N (20.8, 50.4 and 99.8 for targets 20, 50 and 100), and the strict "closer to target" check failed at random.

## [0.1.0] - 2026-12-22

### Changed

- Moved into the casm-software repository as `packages/casm_offline_frb_injector`. The code is the
  same as in the standalone repository.
