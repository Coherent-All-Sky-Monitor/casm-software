# Keeping code and documentation together

The documentation lives under `docs/` in casm-software. Update package
READMEs and the affected guides when changing an API, option, data format or
default. See the root `CONTRIBUTING.md` for the documentation style and
README template.

## Local workflow

1. Update the package code and its examples together. Check shapes, units,
   defaults, and input requirements against the implementation.
2. Update the related site guides and API reference. Link to the package pages
   under `docs/docs/packages/` from the guides.
3. Build the site and run the package checks from the repository root.

   ```bash
   make docs
   make check
   ```

4. Open the generated pages in `docs/_build/html` and check the figures,
   examples and navigation.

`make docs` first checks the API pages against the code under `packages/`:
command tables, module and name headings, signatures and docstrings. After a
code change, refresh the signatures and docstrings and review the diff:

```bash
python3 docs/scripts/check_api_pages.py --fix
git diff docs/docs/packages
```

Sphinx reads the Markdown pages without importing the scientific packages or
running the examples.

## Where to update the central docs

| Package | Review these pages |
| --- | --- |
| `casm_io` | Visibility/voltage tutorials, array shapes and I/O reference |
| `casm_vis_analysis` | Solar plots, phase, imaging and analysis reference |
| `casm_calibrator` | Calibration walkthrough, rank-1 and calibrator reference |
| `bf_weights_generator` | Calibration walkthrough, deployment and weights notes |
| `casm-bf-imaging` | Sky imaging tutorial and imaging notes |
| `casm_t2` | T2/T3 guide, injection recovery and event-storage paths |
| `casm_t3` | T2/T3 guide, event plots, labels and saved products |

## Scientific figures

Reuse an existing result with its observation date, input selection, generating
script or notebook, software provenance and limitations. Keep a copy of the
figure in the documentation so a scratch-directory cleanup cannot break it.
A historical figure illustrates the recorded experiment; it does not establish
the present array state or prove that a newer code version reproduces it.

Re-run a tutorial only as an explicit analysis task with an agreed data and
resource budget. Review changed outputs before updating the published result.
After rendering the solar PNG, run `python docs/scripts/prepare_web_figures.py`
from the repository root to refresh the WebP preview. This command uses
Pillow from the analysis environment; a normal site build needs neither Pillow
nor the source observation.
