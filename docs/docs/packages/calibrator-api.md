# casm_calibrator: API and commands

Selected interfaces from the standalone package.

See the [casm_calibrator guide](calibrator.md) for current usage.

## Command entry points

| Command | Entry point |
|---|---|
| `casm-svd-calibrate` | `casm_calibrator.cli:main` |

Some commands write products or configuration. Consult the workflow before execution.


## casm_calibrator

```{py:currentmodule} casm_calibrator
```


### svd_calibrate

```{py:function} svd_calibrate(fs, ant, *, data, config: SVDConfig | None=None, time_mask=None) -> CalibrationResult
```

````text
Compose-friendly SVD calibration.

Must be called as ``svd_calibrate(fs, ant, data=..., ...)``. ``data``
is keyword-only and required. SVD needs the full N x N Hermitian
matrix, which can only be built from the full-triangle visibilities,
not the ref+target subset carried on ``fs``.

Parameters
----------
fs : :class:`casm_vis_analysis.fringe_stop.FringeStoppedData`
    Output of :func:`casm_vis_analysis.fringe_stop`. Provides
    ``freq_mhz``, ``ref_ant``, ``source`` (provenance).
ant : :class:`casm_io.AntennaMapping`
    Active set for the matrix (respects ``with_inactive`` overrides).
data : VisibilityResult or dict-like, keyword-only, required
    The full-triangle visibilities from
    :func:`casm_io.read_visibilities`. Required: SVD needs the full
    N x N Hermitian matrix, which can only be built from all
    baselines (ref+target subset is not enough).
config : :class:`SVDConfig`, optional
    Defaults to ``SVDConfig()`` (per-channel, threshold=4.0,
    ref_ant_idx=0, phase-only).
time_mask : ndarray of bool, optional
    Per-time-sample mask (True = include in the time average).
    Defaults to ``fs['time_mask']`` if present, otherwise all samples.
    This is what makes the difference between "λ₁/λ₂ is great" and
    "λ₁/λ₂ is mush": the source has to be **up** during the averaged
    samples or its signal gets diluted by off-source noise.

Returns
-------
cal : :class:`CalibrationResult`
````


### CalibrationResult

```{py:class} CalibrationResult(TypedDict)
```

````text
Compose-friendly calibration output.

Same content as :class:`SVDResult` plus provenance fields. Returned
by :func:`svd_calibrate`. ``layout_version`` is stamped when
available so downstream beam-weight generation can record which
antenna positions the cal was built against.
````


### save_calibration

```{py:function} save_calibration(cal, path, *, n_time_averaged=0, rfi_mask=None, overwrite=False)
```

````text
Save a :class:`CalibrationResult` dict.

Output format is chosen by the file extension:

* ``.h5`` / ``.hdf5`` (preferred): HDF5 with top-level datasets
  ``weights``, ``gains``, ``flags``, ``freqs_hz``, ``freqs_mhz``,
  ``ant_ids``, ``rank1_ratios``, plus attrs ``ref_ant_id``,
  ``source``, ``n_time_averaged``. Consumed by
  ``bf_weights_generator.load_calibration_weights``.
* ``.npz`` (legacy): same field set, NPZ-archived.

Reusable from notebooks; mirrors what
:class:`CalibrationWeightsWriter` does for the legacy ``SVDResult``
dataclass.

Parameters
----------
cal : :class:`CalibrationResult`
    From :func:`svd_calibrate`.
path : str or Path
    Output path. Extension picks the format.
n_time_averaged : int, optional
    Integration count that went into the time average. Recorded as
    provenance.
rfi_mask : ndarray of bool, optional
    Per-channel mask (True=good). Combined (AND) with ``cal['flags']``
    before writing. Channels where the combined mask is False have
    their weights and gains zeroed.
overwrite : bool, optional
    If False (default), raise ``FileExistsError`` when ``path``
    already exists. Pass ``overwrite=True`` to replace the existing
    file. The parent directory is created automatically.
````


### plot_calibration

```{py:function} plot_calibration(cal, *, threshold=None, rfi_ranges=None, output_path=None, ant=None)
```

````text
Notebook-friendly diagnostic plots: σ₁/σ₂, gain phase, gain amplitude.

Returns a list of three matplotlib Figures (rank1, phase, amplitude).
When ``output_path`` is provided, also saves PNGs alongside it
(``{base}_rank1.png``, ``{base}_phase.png``, ``{base}_amp.png``).

Parameters
----------
cal : :class:`CalibrationResult`
threshold : float, optional
    Drawn as a horizontal line on the σ₁/σ₂ plot. If None, infers
    from the smallest passing ratio.
rfi_ranges : list of (lo_mhz, hi_mhz), optional
    Shaded as gray bands on each subplot.
output_path : str or Path, optional
    If given, save PNGs and don't display.
ant : :class:`AntennaMapping`, optional
    Used for richer per-antenna labels (e.g. "Ant 9 N21E1"). Falls
    back to "Ant N" if not given.
````


## casm_calibrator.svd

```{py:currentmodule} casm_calibrator.svd
```


### SVDMode

```{py:class} SVDMode(Enum)
```

````text
SVD input matrix preparation mode.

``COMPLEX`` is amplitude+phase: gains are taken as
``U[:, 0] * sqrt(sigma[0])`` and then phase-referenced to
``ref_ant_idx`` while leaving |g_i| free. The other three modes
(CROSS_ONLY/PHASE_ONLY/RAW) force unit-amplitude phase-only gains.
````


### SVDConfig

```{py:class} SVDConfig
```

````text
Configuration for SVD calibration.

Attributes
----------
threshold : float
    Minimum sigma_1/sigma_2 ratio for a channel/block to pass.
ref_ant_idx : int
    0-indexed reference antenna (gain phase set to zero).
svd_mode : SVDMode
    How to prepare the input matrix for SVD.
block_size : int
    Number of channels per block. 1 = per-channel SVD.
fill_mode : str
    How to handle failed blocks: 'interpolate', 'zero', or 'nearest'.
min_baseline_wavelengths : float, optional
    If set, baselines whose ENU separation is shorter than this
    many wavelengths at the highest in-band frequency are excluded
    from the SVD (zeroed in the input matrix). Standard
    radio-interferometry self-cal practice: short baselines see
    large-scale extended emission (e.g. 410 MHz solar corona,
    Galactic background) that doesn't satisfy the rank-1 source
    assumption and so contaminates lambda_2. ``None`` (default) =
    no cut, current behaviour. ``1.5`` is a common starting point.
    Requires ``svd_calibrate`` to be called with the antenna
    mapping (it pulls positions from there).
````


### SVDResult

```{py:class} SVDResult
```

````text
Results from SVD calibration.

Attributes
----------
gains : ndarray, shape (n_ant, n_chan)
    Per-antenna complex gains (phase-only, unit amplitude).
weights : ndarray, shape (n_ant, n_chan)
    Beamformer weights = conj(gains).
flags : ndarray, shape (n_chan,)
    True = good channel.
rank1_ratios : ndarray, shape (n_chan,)
    sigma_1 / sigma_2 per channel.
singular_values : ndarray, shape (n_chan, n_ant)
    Full singular value spectrum per channel.
block_metadata : dict
    Additional metadata for block SVD (block_flags, block_ratios, etc.).
````


### SVDCalibrator

```{py:class} SVDCalibrator
```

````text
SVD-based per-antenna gain calibrator.

Parameters
----------
config : SVDConfig
    Calibration configuration.
````

```{py:method} SVDCalibrator.__init__(self, config: SVDConfig, baseline_mask: np.ndarray | None=None)
```

```{py:method} SVDCalibrator.calibrate(self, vis_avg: np.ndarray) -> SVDResult
```

````text
Run SVD calibration on time-averaged visibilities.

Parameters
----------
vis_avg : ndarray, shape (n_chan, n_ant, n_ant)
    Time-averaged visibility matrix.

Returns
-------
SVDResult
````


## casm_calibrator.output

```{py:currentmodule} casm_calibrator.output
```


### CalibrationWeightsWriter

```{py:class} CalibrationWeightsWriter
```

````text
Write SVD calibration results to NPZ format.

The output is compatible with
``bf_weights_generator.load_calibration_weights()``.
````

```{py:method} CalibrationWeightsWriter.write(self, path: str, svd_result: SVDResult, freqs_mhz: np.ndarray, ant_ids: np.ndarray, ref_ant_id: int, source: str, n_time_averaged: int=0, rfi_mask: np.ndarray | None=None)
```

````text
Write calibration weights to NPZ.

Parameters
----------
path : str
    Output .npz file path.
svd_result : SVDResult
    SVD calibration results.
freqs_mhz : ndarray, shape (n_chan,)
    Frequencies in MHz (ascending).
ant_ids : ndarray, shape (n_ant,)
    1-indexed antenna IDs.
ref_ant_id : int
    Reference antenna ID.
source : str
    Calibrator source name.
n_time_averaged : int
    Number of time integrations averaged.
rfi_mask : ndarray, shape (n_chan,), optional
    Boolean RFI mask (True=good). Combined with SVD flags.
````
