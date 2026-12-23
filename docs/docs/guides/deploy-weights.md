# Review and deploy a weights product

## Review the HDF5 pair

Start with the [generation report and notebook](generate-weights.md). Check the
calibration, grid, frequency order, and antenna membership. Use the matched
incoherent-beam (IB) mask that shares the coherent-beam (CB) product's antenna
set and frequency grid. Check [independent phase and source measurements](check-calibration.md)
before deploying.

Use the cal-division fit in `bf_weights_generator.recipe_verify` to compare
the steering phase with the saved pointings. Near-horizon fits are degenerate.
For known reference products, `packages/bf_weights_generator/tests/validate_recipe.py`
rebuilds the HDF5 files and compares their datasets byte for byte using hashes.

The HDF5 quantization factor for CB weights is 127. In the DADA header, `SCALE`
is the divisor bfcorr applies to the detected output power. For
`BFCORR_BF_SCALE_FACTOR=8`, use 8064 for CB and 32 for IB. With phase-only CB
weights of magnitude 127 and IB mask weights of 1, the rule
`S_cb = S_ib * (127 / bf)**2` matches the ideal CB and IB noise levels for subtraction.
It gives 8064.5 at `bf=8`, and the live CB header uses the integer 8064.

## Preview deployment

Use `casm-deploy-weights` in casm-services (`packages/casm_t2/docs/deploy-weights.md`) for staging, upload, restart defaults, and registry records.
Configure `primary_host` and `secondary_host` in `site.toml` before previewing the upload.

```bash
casm-deploy-weights /path/to/weights_cb.h5 \
  --ib-weights /path/to/weights_ib.h5 --scale 8064 --ib-scale 32 --upload --dry-run
```
