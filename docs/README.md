# CASM software documentation

The Sphinx site contains analysis tutorials, figures and API references.

## Build

From the casm-software repository root:

```bash
make docs
```

Open `docs/_build/html/index.html`. The build also writes Markdown versions
of the pages and an `llms.txt` index.

## Edit

- `docs/packages/` contains package guides and API references.
- `docs/guides/` contains worked examples and task guides.
- `docs/_static/tutorials/` contains the tutorial figures and saved examples.
- `scripts/` contains site checks and tutorial tools.
- [`../packages/`](../packages/) contains the package READMEs and licences.

See the [documentation workflow](docs/maintaining-docs.md) for source
provenance and what to update alongside a code change.
