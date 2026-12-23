# casm-software

casm-software contains the offline analysis packages for the Coherent All-Sky
Monitor (CASM). Use them to read observing data, analyze visibilities, solve
calibrations, generate beamformer weights, make images and inject synthetic fast
radio bursts. The real-time software lives in casm-services. Until
casm-software makes its first release, casm-services installs these packages in
editable mode from a casm-software checkout next to its own; after that it pins
their versions.

| Directory | Python import | Purpose |
|---|---|---|
| [packages/casm_io](packages/casm_io/) | `casm_io` | Read and write visibilities, voltage dumps, filterbanks and candidate products. |
| [packages/casm_vis_analysis](packages/casm_vis_analysis/) | `casm_vis_analysis` | Fringe-stop visibilities, fit delays and check beamformer weights. |
| [packages/casm_calibrator](packages/casm_calibrator/) | `casm_calibrator` | Solve for antenna gains with singular value decomposition (SVD). |
| [packages/bf_weights_generator](packages/bf_weights_generator/) | `bf_weights_generator` | Generate beamformer weights from array geometry and calibration. |
| [packages/casm_bf_imaging](packages/casm_bf_imaging/) | `casm_imaging` | Make phased-sum and dirty images from visibilities. |
| [packages/casm_offline_frb_injector](packages/casm_offline_frb_injector/) | `casm_offline_frb_injector` | Inject synthetic bursts into filterbanks and measure detection recovery. |

## Install and verify

Install [uv](https://docs.astral.sh/uv/), then run these commands from the
repository root. The workspace uses Python 3.13 by default and supports
Python 3.11 and later.

```bash
uv sync --all-packages
make check
make docs
```

`make check` runs Ruff and the package tests. `make docs` builds the Sphinx
site in `docs/_build/html`. Open `docs/_build/html/index.html` to read it.

## Site configuration

For workflows that discover data or layouts, copy
[site.example.toml](site.example.toml) and fill in the keys your workflow uses.

```bash
mkdir -p "$HOME/.config/casm"
cp -n site.example.toml "$HOME/.config/casm/site.toml"
```

To use a configuration file at another location, set its path before running
a command.

```bash
export CASM_SITE_CONFIG=/path/to/site.toml
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development and release workflow.

## License

GPL-3.0. See [LICENSE](LICENSE).
