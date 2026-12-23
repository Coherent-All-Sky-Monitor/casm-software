# Developer documentation

Use this section to understand package interfaces, maintain the tutorials,
or investigate how a saved example was produced. Start with the
[tutorials](../tutorials.md) to learn the analysis workflow.

## Working on the software

`casm_io` owns data reading; `casm_vis_analysis` owns visibility diagnostics;
`casm_calibrator` owns gain solving. Reuse those modules when adding a workflow.
Find package guides and signatures in the [API reference](../reference.md).
Follow the repository's contributor instructions when changing the code.

A change to an input shape, unit, default or output needs corresponding tests
and documentation. Small synthetic fixtures belong in unit tests; expensive
recorded-data comparisons run separately with an explicit resource budget.
The docs build must never acquire observations or deploy a product.

## Maintaining the documentation

Tutorials follow one task through short steps, with visible results early.
Reference pages carry signatures and exhaustive options. Implementation notes
hold hashes, historical limitations and reproducibility details. This separation
follows [Diátaxis](https://diataxis.fr/tutorials/): the beginner should be able
to finish the lesson without reading a source audit.

The scientific meaning of a figure stays in its caption. Its source paths and
hashes stay in the linked notes. Do not remove an important warning from the
step where it affects a user's result or could cause a destructive operation.

```{toctree}
:maxdepth: 1

../maintaining-docs
../sources
../machine-readable
bounded-examples
transit-example-notes
calibration-transfer-notes
imaging-notes
svd-notes
calibration-figures
weights-notes
calibration-walkthrough-notes
folding-design
folding-notes
```
