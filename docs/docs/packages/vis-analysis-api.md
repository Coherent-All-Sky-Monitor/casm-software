# casm_vis_analysis: API and commands

Selected interfaces from the standalone package.

See the [casm_vis_analysis guide](vis-analysis.md) for current usage.

## Command entry points

| Command | Entry point |
|---|---|
| `casm-viz-data-span` | `casm_vis_analysis.cli:data_span_main` |
| `casm-autocorr` | `casm_vis_analysis.cli:autocorr_main` |
| `casm-waterfall` | `casm_vis_analysis.cli:waterfall_main` |
| `casm-fringe-stop` | `casm_vis_analysis.cli:fringe_stop_main` |
| `casm-fit-positions` | `casm_vis_analysis.cli:fit_positions_main` |
| `casm-validate-bf-weights` | `casm_vis_analysis.cli:validate_bf_weights_main` |
| `casm-build-layout` | `casm_vis_analysis.layout.build:main` |
| `casm-sync-wiring` | `casm_vis_analysis.layout.sync:main` |
| `casm-layout` | `casm_vis_analysis.layout.cli:main` |
| `casm-solar-waterfall` | `casm_vis_analysis.solar_waterfall:main` |

Some commands write products or configuration. Consult the workflow before execution.


## casm_vis_analysis.runners

```{py:currentmodule} casm_vis_analysis.runners
```


### run_autocorr

```{py:function} run_autocorr(*, data_dir=None, obs=None, format, layout=None, snaps=(0, 2, 4), output_dir='./output', freq_order='descending', time_start=None, time_end=None, time_tz='UTC', nfiles=None, skip_nfiles=0, data_root=None, freq_range_mhz=None, show=False, ncols=4, scale='dB', include_inactive=False)
```

````text
Autocorrelation power spectra per SNAP. Mirrors `casm-autocorr`.

Returns
-------
dict
    Keys: ``vis``, ``freq_mhz``, ``time_unix``, ``figures``
    (list of matplotlib Figures, one per SNAP).
````


### run_waterfall

```{py:function} run_waterfall(*, data_dir=None, obs=None, format, layout=None, snaps=(0, 2, 4), output_dir='./output', freq_order='descending', time_start=None, time_end=None, time_tz='UTC', nfiles=None, skip_nfiles=0, data_root=None, freq_range_mhz=None, show=False, split_max=16, diag_spectra=False, pub=False, include_inactive=False)
```

````text
Upper-triangle waterfall matrix. Mirrors `casm-waterfall`.

Only the baselines among the plotted inputs are read: the input set is
derived from the layout (or from ``snaps``) first and handed to casm_io as
``inputs=``, so the reader memmaps that sub-triangle instead of loading
every baseline. ``vis`` in the returned dict is therefore the sub-triangle
of ``inputs``, indexable with ``triu_flat_index(len(inputs), rank_i,
rank_j)``; ``nsig`` and ``inputs`` in the returned dict describe it.

Returns
-------
dict
    Keys: ``vis``, ``freq_mhz``, ``time_unix``, ``figures``, ``inputs``,
    ``nsig``.
````


### run_fringe_stop

```{py:function} run_fringe_stop(*, data_dir=None, obs=None, format, layout, ref_ant, source='sun', sign=-1, min_alt=10.0, output_dir='./output', freq_order='descending', time_start=None, time_end=None, time_tz='UTC', nfiles=None, skip_nfiles=0, data_root=None, freq_range_mhz=None, show=False, rfi_mask=None, delay_model=None, antenna_delays=False, save_npz=False)
```

````text
Fringe-stop + optional delay correction + diagnostics.

Mirrors `casm-fringe-stop`.

Parameters
----------
delay_model : list[str] or None
    E.g. ``["linear"]`` or ``["linear", "per_freq_phasor"]``.

Returns
-------
dict
    Keys: ``vis``, ``vis_stopped``, ``vis_for_calibration``,
    ``geometric_phase``, ``tau_s``, ``freq_mhz``, ``time_unix``,
    ``time_mask``, ``target_aids``, ``target_labels``,
    ``delay_fits`` (per-model), ``figures``.
````


## casm_vis_analysis.sources

```{py:currentmodule} casm_vis_analysis.sources
```


### source_position

```{py:function} source_position(name, time_unix)
```

````text
Get source SkyCoord at given times.

Parameters
----------
name : str
    Source name: 'sun', 'cas_a', 'tau_a', 'cyg_a'.
time_unix : float or array-like
    Unix timestamps.

Returns
-------
SkyCoord
    ICRS position(s). For Sun, this is time-dependent.
````


### source_altaz

```{py:function} source_altaz(name, time_unix)
```

````text
Compute source altitude and azimuth at OVRO.

Parameters
----------
name : str
    Source name.
time_unix : array-like
    Unix timestamps.

Returns
-------
alt_deg : ndarray
    Altitude in degrees.
az_deg : ndarray
    Azimuth in degrees (N=0, E=90).
````


### source_enu

```{py:function} source_enu(name, time_unix)
```

````text
Compute ENU unit direction vector toward source.

Parameters
----------
name : str
    Source name.
time_unix : array-like
    Unix timestamps.

Returns
-------
enu : ndarray, shape (T, 3)
    East, North, Up unit vectors.
````


### source_flux

```{py:function} source_flux(name, freqs_mhz, sun_flux_400=SUN_FLUX_400_DEFAULT)
```

````text
Source flux density at each frequency.

Parameters
----------
name : str
    Source name (case-insensitive). 'sun' or any of SOURCE_CATALOG.
freqs_mhz : array-like
    Frequencies in MHz.
sun_flux_400 : float
    Sun flux at 400 MHz in Jy. Adjustable; the spectral index is
    fixed at SUN_SPECTRAL_INDEX (-0.1).

Returns
-------
flux : ndarray
    Flux density in Jy.
````


### find_transit_window

```{py:function} find_transit_window(name, time_unix, min_alt_deg=10.0)
```

````text
Find time indices where source is above minimum altitude.

Parameters
----------
name : str
    Source name.
time_unix : array-like
    Unix timestamps.
min_alt_deg : float
    Minimum altitude threshold in degrees.

Returns
-------
i_start, i_end : int
    Start and end indices (inclusive) of the transit window.
    Returns (0, len-1) if source is always above threshold.

Raises
------
ValueError
    If source never rises above min_alt_deg.
````


## casm_vis_analysis.fringe_stop

```{py:currentmodule} casm_vis_analysis.fringe_stop
```


### FringeStoppedData

```{py:class} FringeStoppedData(TypedDict)
```

````text
Fringe-stop output. Consumed by SVD calibration and imaging.
````


### compute_baselines_enu

```{py:function} compute_baselines_enu(positions_enu, ref_idx, target_idxs)
```

````text
Compute baseline vectors from reference to target antennas.

Parameters
----------
positions_enu : ndarray, shape (n_ant, 3)
ref_idx : int
target_idxs : array-like of int

Returns
-------
baselines : ndarray, shape (n_targets, 3)
    target - ref in ENU meters.
````


### geometric_delay

```{py:function} geometric_delay(source_enu, baseline_enu)
```

````text
Compute geometric delay tau = (b . s) / c.

Parameters
----------
source_enu : ndarray, shape (T, 3)
baseline_enu : ndarray, shape (3,) or (n_bl, 3)

Returns
-------
tau_s : ndarray, shape (T,) or (T, n_bl)
````


### fringe_stop_array

```{py:function} fringe_stop_array(vis, freq_mhz, tau_s, sign=-1)
```

````text
Apply fringe-stopping to visibilities (array-level).

Parameters
----------
vis : ndarray, shape (T, F, n_bl)
freq_mhz : ndarray, shape (F,)
tau_s : ndarray, shape (T,) or (T, n_bl)
sign : int

Returns
-------
dict with vis_raw, vis_stopped, vis_for_calibration, geometric_phase,
tau_s, sign, freq_mhz.
````


### fringe_stop_single_baseline

```{py:function} fringe_stop_single_baseline(vis, freq_hz, tau_s, sign=-1)
```

````text
Fringe-stop a single baseline.

Parameters
----------
vis : ndarray, shape (T, F)
freq_hz : ndarray, shape (F,)
tau_s : ndarray, shape (T,)
    Geometric delay per time sample.
sign : int

Returns
-------
vis_fs : ndarray, shape (T, F)
````


### coherence_metric

```{py:function} coherence_metric(vis, freq_mask=None)
```

````text
Coherence over frequency: |mean(exp(i*phase))|.

High when phases are aligned across frequency (i.e. fringe-stopped well).

Parameters
----------
vis : ndarray, shape (T, F) or (T, F, n_bl)
freq_mask : ndarray of bool, optional
    True for frequencies to include.

Returns
-------
coh : ndarray, shape (T,) or (T, n_bl)
````


### auto_detect_sign

```{py:function} auto_detect_sign(vis, freq_mhz, tau_s, freq_mask=None)
```

````text
Pick the fringe-stop sign that maximises post-stop coherence.

Parameters
----------
vis : ndarray, shape (T, F)
freq_mhz : ndarray, shape (F,)
tau_s : ndarray, shape (T,)
freq_mask : ndarray of bool, optional

Returns
-------
sign : int
    +1 or -1.
````


### fringe_stop

```{py:function} fringe_stop(data, ant, *, ref_ant, source, sign=-1, min_alt_deg=10.0, rfi_mask=None) -> FringeStoppedData
```

````text
Compose-friendly fringe-stop.

Accepts the dict (or :class:`VisibilityResult`) returned by
``casm_io.read_visibilities`` / ``VisibilityReader.read``, the
:class:`AntennaMapping`, the reference antenna ID, and the source
name. Returns a :class:`FringeStoppedData` ready for SVD calibration
and imaging.

Reuses both inputs in place:
  * The in-memory visibility data is sliced to ref<->target baselines;
    no re-read from disk.
  * The active set comes from ``ant.active_antennas()`` and so honours
    ``ant.with_inactive([...])`` overrides set after looking at
    autocorr panels.

Accepts ``data['vis']`` in either shape:
  * full upper-triangle ``(T, F, n_inputs*(n_inputs+1)/2)``, sliced
    internally via ``triu_flat_index``;
  * pre-filtered ``(T, F, n_targets)``, used as-is when the baseline
    count exactly matches ``len(active_antennas) - 1``.

The lower-level array primitives (``compute_baselines_enu``,
``geometric_delay``, ``fringe_stop_array``) remain available for
callers that need them.
````


## casm_vis_analysis.delay

```{py:currentmodule} casm_vis_analysis.delay
```


### linear_fit

```{py:function} linear_fit(vis_fs, freq_mhz, time_mask=None, freq_mask=None, tau_max_ns=1000.0, tau_step_ns=0.5, r_squared_threshold=0.7, peak_ratio_threshold=2.0, peak_exclusion_bins=None, return_coherence=False)
```

````text
Fit linear delay via delay-domain coherent-sum search.

Maximises ``|sum_f vis_avg(f) * exp(-i * 2*pi*tau*f)|`` over a tau
grid. The fit skips unwrapping so missing channels (RFI gaps) cannot bias
the slope by a multiple of 2*pi, even when the true phase wraps
several times inside a gap. This matters for long-delay (cross-SNAP)
baselines where each ~10 MHz RFI band can hide multiple wraps.

Validity / unambiguous range
----------------------------
For a uniform frequency grid with spacing ``dnu`` (Hz), the delay
domain has Nyquist limit::

    tau_nyquist_ns = 1 / (2 * dnu_Hz) * 1e9

Delays beyond this alias to ``tau +/- k/dnu`` for integer k. For
CASM (~30.5 kHz channels) this is ~16 us, four orders of magnitude
larger than any cable delay, so aliasing is not a concern in
practice. The search range is further capped by ``tau_max_ns``
(default 1 us). Fits at the edge of the search range are flagged
as low quality via ``peak_to_secondary_ratio``.

Robust to RFI mask gaps and low-SNR channels by construction: gaps
just lower the SNR of the coherent sum, they cannot create
spurious peaks at wrong delays the way unwrap-based methods do.

Parameters
----------
vis_fs : ndarray, shape (T, F, n_bl)
    Fringe-stopped visibilities.
freq_mhz : ndarray, shape (F,)
    Frequency axis in MHz.
time_mask : ndarray of bool, shape (T,), optional
    Mask selecting time samples to average over.
freq_mask : ndarray of bool, shape (F,), optional
    ``True`` = good channel. Search uses only good channels.
tau_max_ns : float
    Half-width of the delay search range in ns. Capped at the
    Nyquist delay implied by the channel spacing.
tau_step_ns : float
    Coarse delay grid resolution in ns. The peak is then refined
    with a quadratic interpolation, so sub-step precision is fine.
r_squared_threshold : float
    Below this, the fit is flagged ``low_quality=True``. Catches
    baselines whose phase isn't well described by a single linear
    delay (heavy reflections, severe non-linear instrumental
    phase, etc.).
peak_ratio_threshold : float
    Below this, ``low_quality=True``. Catches ambiguous fits where
    the chosen peak is not clearly the best candidate.
peak_exclusion_bins : int, optional
    Half-width (in grid bins) of the window around the chosen peak
    that is excluded when finding the secondary peak. This prevents
    the peak's own main lobe and first sidelobe ring from being
    picked as a separate candidate. Defaults to twice the first-
    null width of the delay-space sinc response,
    ``ceil(2 * 1e3 / B_dominant_MHz / tau_step_ns)``, where
    ``B_dominant_MHz`` is the longest contiguous good-channel
    segment. Using the dominant segment (not the total span) is
    important when heavy RFI gaps produce a tall structured
    sidelobe ring around the main peak.
return_coherence : bool
    If ``True``, the per-baseline coherence curves and tau grid
    are included in the result for plotting. ``coherence_curves``
    has shape ``(n_grid, n_bl)``; ``tau_grid_ns`` has shape
    ``(n_grid,)``. Default ``False`` to keep the result small.

Returns
-------
params : dict
    slope : rad/MHz
    intercept : rad
    delay_ns : float
    r_squared : float
        Coherence ratio (post-fit)^2 / (sum |v|)^2. 1.0 means all
        samples align perfectly after de-rotation.
    peak_to_secondary_ratio : float
        ``coherence[peak] / max(coherence[far from peak])``. >>1
        means the chosen delay is unambiguous; ~1 means the
        algorithm essentially flipped a coin between two
        candidates (low SNR, multiple delay components, or peak
        at search-range edge).
    low_quality : bool
        True if ``r_squared < r_squared_threshold`` or
        ``peak_to_secondary_ratio < peak_ratio_threshold``.
    tau_nyquist_ns : float
        Nyquist delay implied by the channel spacing. Reported
        once (scalar), same for all baselines.
    model : str
        ``"linear"``.

    For multi-baseline input, the per-baseline values are arrays
    over baselines.
````


### linear_apply

```{py:function} linear_apply(vis, freq_mhz, fit_params)
```

````text
Apply linear delay correction.

Parameters
----------
vis : ndarray, shape (T, F, n_bl)
    Visibilities to correct.
freq_mhz : ndarray, shape (F,)
    Frequency axis in MHz.
fit_params : dict
    From linear_fit: slope, intercept.

Returns
-------
vis_corrected : ndarray, same shape as vis
````


### phasor_fit

```{py:function} phasor_fit(vis_fs, freq_mhz, time_mask=None, freq_mask=None, **_kwargs)
```

````text
Fit per-frequency phasor from time-averaged visibility.

Parameters
----------
vis_fs : ndarray, shape (T, F, n_bl)
    Fringe-stopped visibilities.
freq_mhz : ndarray, shape (F,)
    Frequency axis (unused but kept for API consistency).
time_mask : ndarray of bool, shape (T,), optional
    Mask selecting time samples to average over.

Returns
-------
params : dict
    phasor_phase: phase per frequency channel, shape (F,) or (F, n_bl).
````


### phasor_apply

```{py:function} phasor_apply(vis, freq_mhz, fit_params)
```

````text
Apply per-frequency phasor correction.

Parameters
----------
vis : ndarray, shape (T, F, n_bl)
    Visibilities to correct.
freq_mhz : ndarray, shape (F,)
    Frequency axis (unused but kept for API consistency).
fit_params : dict
    From phasor_fit: phasor_phase.

Returns
-------
vis_corrected : ndarray, same shape as vis
````


### compute_per_freq_phasor

```{py:function} compute_per_freq_phasor(vis_fs, time_mask=None, freq_mask=None)
```

````text
Bare per-frequency phasor angle.

Returns ``angle(mean_t(vis_fs))`` directly. Equivalent to
``phasor_fit(...)['phasor_phase']`` but skips the dict wrapper.

Parameters
----------
vis_fs : ndarray, shape (T, F) or (T, F, n_bl)
time_mask : ndarray of bool, shape (T,), optional
freq_mask : ndarray of bool, shape (F,), optional
    Currently unused (kept for API symmetry with the bf-imaging form).

Returns
-------
phasor_phase : ndarray, shape (F,) or (F, n_bl)
````


### apply_per_freq_phasor

```{py:function} apply_per_freq_phasor(vis, phasor_phase)
```

````text
Apply a bare per-frequency phasor (angle array).

Counterpart to :func:`compute_per_freq_phasor`. Equivalent to
``phasor_apply(vis, freq_mhz, {'phasor_phase': phasor_phase})``.
````


### fit_delay

```{py:function} fit_delay(vis_fs, freq_mhz, time_mask=None, freq_mask=None, model='linear', **kwargs)
```

````text
Fit delay using registered model.

Parameters
----------
vis_fs : ndarray
    Fringe-stopped visibilities.
freq_mhz : ndarray
    Frequency axis in MHz.
time_mask : ndarray of bool, optional
    Time sample mask.
freq_mask : ndarray of bool, optional
    Frequency channel mask (True = good). For linear model, fitting is
    restricted to good channels. Phasor model ignores this.
model : str
    Model name (default 'linear').
**kwargs
    Forwarded to the model's fit function (e.g. ``tau_max_ns``,
    ``return_coherence`` for ``model='linear'``).

Returns
-------
params : dict
    Model-specific fit parameters.
````


### apply_delay

```{py:function} apply_delay(vis, freq_mhz, fit_params, model='linear')
```

````text
Apply delay correction using registered model.

Parameters
----------
vis : ndarray
    Visibilities to correct.
freq_mhz : ndarray
    Frequency axis in MHz.
fit_params : dict
    From fit_delay.
model : str
    Model name (default 'linear').

Returns
-------
vis_corrected : ndarray
````


### build_delay_design_matrix

```{py:function} build_delay_design_matrix(n_ant, baseline_pairs)
```

````text
Build design matrix A where tau_ij = tau_j - tau_i.

Parameters
----------
n_ant : int
    Number of antennas.
baseline_pairs : list of (int, int)
    List of (i, j) antenna index pairs.

Returns
-------
A : ndarray, shape (n_baselines, n_ant)
    Design matrix.
````


### solve_antenna_delays

```{py:function} solve_antenna_delays(baseline_delays, design_matrix, weights=None, ref_ant_idx=0)
```

````text
Solve for per-antenna delays from baseline delays.

Uses least-squares with a reference antenna constraint (delay=0).

Parameters
----------
baseline_delays : ndarray, shape (n_baselines,)
    Measured delay per baseline.
design_matrix : ndarray, shape (n_baselines, n_ant)
    From build_delay_design_matrix.
weights : ndarray, shape (n_baselines,), optional
    Per-baseline weights (e.g., 1/variance).
ref_ant_idx : int
    Reference antenna index (delay set to 0).

Returns
-------
ant_delays : ndarray, shape (n_ant,)
    Per-antenna delays.
````


## casm_vis_analysis.solar_waterfall

```{py:currentmodule} casm_vis_analysis.solar_waterfall
```


### read_filterbank_header

```{py:function} read_filterbank_header(path)
```

````text
Parse a SIGPROC header inline. Returns dict plus '_header_size'.
````


### open_fil

```{py:function} open_fil(path)
```

````text
Return (memmap[nsamp, nchans], header) with the true sample count.
````


### freq_axis

```{py:function} freq_axis(header)
```

````text
Channel centre frequencies in MHz.
````


### downsample

```{py:function} downsample(path, tfac)
```

````text
Block-average in time. Returns (spec[nt, nchans], tsec, freqs, header).
````


### local_times

```{py:function} local_times(header, tsec, tz)
```

````text
Sample times as timezone-aware datetimes in `tz`.
````


### infer_beam

```{py:function} infer_beam(path)
```

````text
Beam name from the filename: 'IB', or the number in _bNNN / _nNNN.
````


### beam_description

```{py:function} beam_description(beam, role=None)
```

````text
'Incoherent Beam' / 'Coherent Beam 336', with ', role' appended.
````


### plot_waterfall

```{py:function} plot_waterfall(path, out_path, beam, role=None, tfac=DEFAULT_TFAC, chans=DEFAULT_CHANS, tz=DEFAULT_TZ, cmap=DEFAULT_CMAP)
```

````text
Write the 3-panel waterfall PNG for one filterbank. Returns out_path.
````


### main

```{py:function} main(argv=None)
```


## casm_vis_analysis.beam_power

```{py:currentmodule} casm_vis_analysis.beam_power
```


### beam_power_vs_time

```{py:function} beam_power_vs_time(data, ant, sources: Iterable, *, cal_weights=None, freq_band_mhz: tuple | None=None, sign: int=-1, return_spectrum: bool=False) -> dict
```

````text
Coherent beam power per time sample for each source-tracking pointing.

Parameters
----------
data : VisibilityResult or dict-like
    Output of :func:`casm_io.correlator.read_visibilities`. Must
    carry ``vis`` (T, F, n_bl), ``freq_mhz`` (F,), ``time_unix`` (T,),
    and optionally ``freq_mask`` (F,) which is honoured if present.
ant : :class:`casm_io.AntennaMapping`
    Active set determines which antennas participate. ``with_inactive``
    overrides apply.
sources : iterable
    Each entry is either:

    * a string source name resolved via :func:`source_altaz`
      (``"sun"``, ``"cas_a"``, ``"tau_a"``, ``"cyg_a"``, ``"cas-a"``...)
    * a tuple ``(label, alt_deg, az_deg)`` for a stationary
      control beam at a fixed pointing.

    Mixing the two forms is allowed.
cal_weights : :class:`bf_weights_generator.CalibrationWeights`, optional
    Per-antenna gains. If given, they're applied to the visibilities
    as ``V_ij' = cal_i(f) * conj(cal_j(f)) * V_ij(f)``. Cal frequencies
    are assumed to align with ``data['freq_mhz']`` (descending), the usual order after the SVD pipeline. The reader
    reverses calibration values supplied in ascending order.
freq_band_mhz : tuple, optional
    ``(lo, hi)`` MHz inclusive. Restricts the freq-mean to channels
    in this band. Default uses every unflagged channel.
sign : int, default -1
    Sign of the per-baseline geometric phase. ``-1`` cancels the
    natural baseline phase ``exp(+2*pi*i * f * (b_ij . s_hat)/c)``
    so the cross-baseline sum adds coherently for the source
    direction. Matches :func:`fringe_stop`'s default. Use ``+1`` to
    explicitly look for the source's anti-phase image.
return_spectrum : bool, default False
    Also return ``spectrum`` (source -> time by selected frequency) and
    ``freq_mhz``. Uses exactly the same cross-only sum as ``power``.

Returns
-------
dict with keys:
    ``time_unix`` : (T,) float64
    ``power`` : dict[str, ndarray(T,)], per-source coherent beam
        power (cross-only, freq-averaged in band), real-valued.
    ``alt_deg`` : dict[str, ndarray(T,)], pointing altitude per
        time sample. For named sources this tracks the source;
        for fixed pointings it's constant.
    ``az_deg``  : dict[str, ndarray(T,)], pointing azimuth per time sample.
    ``freq_band_used_mhz`` : tuple, ``(min, max)`` of channels
        actually averaged after applying RFI mask + freq_band cut.
    ``n_chan_used`` : int

Notes
-----
* Cross-only power is direction-dependent; auto-power isn't, so
  the returned series contains only the direction-dependent part of
  the tied-array power.
* Memory: builds a per-baseline cal'd vis array of shape
  ``(T, F_band, n_baselines_active)`` complex64. For a 21-antenna
  active set, 6 h at 1093 channels, that's ~70 MB.
````


### plot_beam_power

```{py:function} plot_beam_power(result: Mapping, *, ax=None, show_alt: bool=True, output_path=None, time_tz: str='America/Los_Angeles', xlim_unix: tuple | None=None)
```

````text
Plot the per-source power time series from :func:`beam_power_vs_time`.

Adds vertical markers at each named source's transit (peak alt) when
``show_alt`` is True, and a twin-axis altitude trace.

Parameters
----------
time_tz : str
    IANA timezone for the x-axis. Defaults to OVRO local
    ("America/Los_Angeles"). Pass "UTC" to plot in UTC.
xlim_unix : (float, float), optional
    Zoom the x-axis to this Unix-time window. ``None`` = show
    whatever ``result['time_unix']`` covers.

Returns the Matplotlib Figure.
````


## casm_vis_analysis.plotting.phase_freq

```{py:currentmodule} casm_vis_analysis.plotting.phase_freq
```


### plot_phase_vs_freq

```{py:function} plot_phase_vs_freq(panels, freq_mhz, baseline_labels=None, unwrap=True, output_path=None, time_unix=None, time_mask=None, freq_mask=None, split_max=8, time_tz='UTC')
```

````text
Plot phase vs frequency for multiple processing stages.

Parameters
----------
panels : list of (str, ndarray)
    Each entry is ``(label, vis_array)`` where ``vis_array`` has shape
    ``(T, F)`` or ``(T, F, n_bl)``. Complex visibilities are
    time-averaged then phase is extracted.
freq_mhz : ndarray, shape (F,)
    Frequency axis in MHz.
baseline_labels : list of str, optional
    Labels for each baseline subplot row.
unwrap : bool
    Unwrap phase along the frequency axis.
output_path : str or Path, optional
    Save figure(s) to this path. When the input splits into multiple
    figures, ``_partN`` is appended before the suffix.
time_unix : ndarray, optional
    Time axis for header annotation.
time_mask : ndarray of bool, shape (T,), optional
    Mask selecting time samples to average over (e.g. transit window).
    When provided, only these time samples are averaged. Default: all.
freq_mask : ndarray of bool, shape (F,), optional
    ``True`` = good. When provided, RFI-flagged channels are removed
    before unwrapping (so the unwrap doesn't accumulate junk wraps from
    noisy bands) and not plotted. Plot points are still on the full
    ``freq_mhz`` axis. Flagged channels appear as gaps.
split_max : int
    Maximum baselines per figure. Larger inputs are split into
    multiple figures. Defaults to 8 (jupyter inline handles ~17 inches
    cleanly; at 2.2 in/row that caps each figure to ~18 inches tall).

Returns
-------
figs : list of matplotlib Figure
    One figure per chunk of ``split_max`` baselines. Always a list,
    even when only one figure is produced.
````
