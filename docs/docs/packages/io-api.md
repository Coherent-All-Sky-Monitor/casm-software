# casm_io: API and commands

Selected interfaces from the standalone package.

See the [casm_io guide](io.md) for current usage.

## Command entry points

| Command | Entry point |
|---|---|
| `casm-voltage-autocorr` | `casm_io.autocorr:main` |
| `casm-beamdump-to-fil` | `casm_io.filterbank.beam_dump:main` |
| `casm-fil-clean` | `casm_io.filterbank.clean:main` |

Some commands write products or configuration. Consult the workflow before execution.


## casm_io.correlator.reader

```{py:currentmodule} casm_io.correlator.reader
```


### extract_file_index

```{py:function} extract_file_index(path: str) -> int
```

````text
Extract numeric index from file path (e.g., 'file.123' -> 123).
````


### discover_files

```{py:function} discover_files(data_dir: str, base_str: str) -> dict[int, str]
```

````text
Find all .{index} files for an observation.

Parameters
----------
data_dir : str
    Directory containing visibility files.
base_str : str
    Observation identifier (UTC timestamp like '2026-01-27-20:38:33').

Returns
-------
dict
    Mapping of file index to full path.
````


### discover_observations

```{py:function} discover_observations(data_dir: str, fmt: VisibilityFormat | None=None, verbose: bool=False) -> list[dict]
```

````text
Scan a data directory and return metadata for each observation.

Parameters
----------
data_dir : str
    Directory containing visibility .dat files.
fmt : VisibilityFormat, optional
    Format for headerless files. If None, format is auto-detected
    from file headers. Observations without headers and no fmt
    are skipped with a warning.

Returns
-------
list of dict
    Each dict has keys: 'base_str', 'n_files', 'time_start',
    'time_end', 'fmt', 'data_dir'. Sorted by time_start.
````


### read_visibilities

```{py:function} read_visibilities(time_start: str | datetime, time_end: str | datetime, time_tz: str='UTC', data_root: str | None=None, data_dir: str | None=None, fmt: VisibilityFormat | None=None, ref: int | None=None, targets: list[int] | None=None, inputs: list[int] | None=None, freq_order: str='descending', channels: tuple[int, int] | None=None, freq_range_mhz: tuple[float, float] | None=None, workers: int | None=None, verbose: bool=True) -> VisibilityResult
```

````text
Read visibility data by time range with automatic data discovery.

Scans data directories to find observations overlapping the requested
time range, reads and stitches them together. Warns about gaps.

Parameters
----------
time_start : str or datetime
    Start of desired time range (ISO format or datetime).
time_end : str or datetime
    End of desired time range.
time_tz : str
    Timezone for time_start/time_end (default 'UTC').
    Supports any timezone (e.g. 'America/Los_Angeles').
data_root : str
    Base path to scan for visibilities_* subdirectories (site key data_root).
    Ignored if data_dir is provided.
data_dir : str, optional
    Explicit data directory. If given, bypasses auto-scan of data_root.
fmt : VisibilityFormat, optional
    Format for headerless files. If None, auto-detected from headers.
ref : int, optional
    Reference input index for baseline extraction.
targets : list of int, optional
    Target input indices.
inputs : list of int, optional
    Keep every baseline among these correlator inputs (see
    VisibilityReader.read). Mutually exclusive with ref/targets.
freq_order : str
    'descending' (default, native) or 'ascending'.
channels : tuple of (int, int), optional
    (ch_start, ch_end) channel range in native descending order.
    Exclusive end. Mutually exclusive with freq_range_mhz.
freq_range_mhz : tuple of (float, float), optional
    (freq_lo, freq_hi) frequency range in MHz.
    Mutually exclusive with channels.
workers : int, optional
    Number of files read in parallel per observation. Default
    min(8, n_files); CASM_IO_WORKERS overrides. The result does not
    depend on the worker count.
verbose : bool
    Print progress and diagnostic messages.

Returns
-------
VisibilityResult
    Concatenated result. metadata['observations'] lists base_strs used.
    metadata['gaps'] lists any data gaps within the requested range.
````


### VisibilityReader

```{py:class} VisibilityReader
```

````text
Correlator visibility reader with file discovery on init.

Parameters
----------
data_dir : str
    Directory containing visibility .dat files.
base_str : str
    Observation identifier (UTC timestamp).
fmt : VisibilityFormat, optional
    Format configuration (from load_format). If None, auto-detected
    from file header (new files with 4096-byte header). Required for
    old files without headers.
````

```{py:method} VisibilityReader.__init__(self, data_dir: str, base_str: str, fmt: VisibilityFormat | None=None)
```

```{py:method} VisibilityReader.n_files(self) -> int
```

````text
Number of available .dat files.
````

```{py:method} VisibilityReader.available_indices(self) -> list[int]
```

````text
Sorted list of available file indices.
````

```{py:method} VisibilityReader.missing_indices(self) -> list[int]
```

````text
Indices missing from the contiguous range [0, max_idx].
````

```{py:method} VisibilityReader.time_span(self) -> tuple[float, float]
```

````text
(start_unix, end_unix) of available data.
````

```{py:method} VisibilityReader.time_span_str(self, tz: str='UTC') -> str
```

````text
Human-readable time span in the given timezone.

Parameters
----------
tz : str
    Timezone name (e.g. 'UTC', 'America/Los_Angeles').

Returns
-------
str
    Formatted string like '2026-01-28 12:00:00 UTC -> 2026-01-28 22:00:00 UTC'.
````

```{py:method} VisibilityReader.read(self, time_start: str | datetime | None=None, time_end: str | datetime | None=None, time_tz: str='UTC', nfiles: int | None=None, skip_nfiles: int=0, ref: int | None=None, targets: list[int] | None=None, inputs: list[int] | None=None, freq_order: str='descending', channels: tuple[int, int] | None=None, freq_range_mhz: tuple[float, float] | None=None, workers: int | None=None, verbose: bool=True) -> VisibilityResult
```

````text
Read visibility data from .dat files.

Files whose channels or baselines are subset are read through
`np.memmap`, so only the requested channels and baselines are pulled
off disk and converted. Files are read in parallel by default.

Parameters
----------
time_start : str or datetime, optional
    Start time for slicing. None = from beginning.
time_end : str or datetime, optional
    End time for slicing. None = to end.
time_tz : str
    Timezone for time_start/end (default 'UTC').
nfiles : int, optional
    Number of files to read from the start. Mutually exclusive
    with time_end.
skip_nfiles : int
    Number of files to skip before reading. Requires nfiles.
ref : int, optional
    Reference input index for baseline extraction.
targets : list of int, optional
    Target input indices.
inputs : list of int, optional
    Keep every baseline among these correlator inputs, including
    autocorrelations, ordered as the upper triangle of the sorted
    selection. Mutually exclusive with ref/targets. The output can be
    indexed with `triu_flat_index(len(inputs), rank_i, rank_j)` where
    rank is the position of an input in the sorted selection.
freq_order : str
    'descending' (default) or 'ascending', independent of native order.
channels : tuple of (int, int), optional
    (ch_start, ch_end) channel range in native storage order.
    Exclusive end. Mutually exclusive with freq_range_mhz.
freq_range_mhz : tuple of (float, float), optional
    (freq_lo, freq_hi) frequency range in MHz.
    Mutually exclusive with channels.
workers : int, optional
    Number of files to read in parallel. Default min(8, n_files),
    overridden by the CASM_IO_WORKERS environment variable. Results
    are assembled in file order, so the output is independent of
    the worker count.
verbose : bool
    Print progress messages.

Returns
-------
VisibilityResult with keys:
    vis : np.ndarray
        (T, F, n_baselines) or (T, F, n_targets) complex64.
    freq_mhz : np.ndarray
        Frequency axis in MHz.
    time_unix : np.ndarray
        Unix timestamps per integration.
    metadata : dict
        Format info, files used, missing_files, valid_integrations
        (row availability), and short_files (omitted local intervals).
````


## casm_io.correlator.formats

```{py:currentmodule} casm_io.correlator.formats
```


### VisibilityFormat

```{py:class} VisibilityFormat
```

````text
Configuration for a correlator visibility data format.
````

```{py:method} VisibilityFormat.n_baselines(self) -> int
```

````text
Number of baselines including autos: nsig*(nsig+1)/2.
````

```{py:method} VisibilityFormat.file_duration_s(self) -> float
```

````text
Duration of one .dat file in seconds.
````

```{py:method} VisibilityFormat.get_frequency_axis(self, order: str='descending') -> np.ndarray
```

````text
Build frequency axis.

Parameters
----------
order : str
    'descending' (highest freq first) or 'ascending' (lowest first).

Returns
-------
np.ndarray
    Frequency axis in MHz with shape (nchan,).
````

```{py:method} VisibilityFormat.freq_to_channel(self, freq_mhz: float) -> int
```

````text
Convert frequency in MHz to native storage channel index.

Channel 0 is the highest center for descending-native formats and
the lowest center for ascending-native formats.

Parameters
----------
freq_mhz : float
    Frequency in MHz.

Returns
-------
int
    Channel index in native order.

Raises
------
ValueError
    If frequency is outside the band.
````

```{py:method} VisibilityFormat.freq_range_to_channels(self, freq_lo: float, freq_hi: float) -> tuple[int, int]
```

````text
Convert frequency range to native storage channel indices.

Parameters
----------
freq_lo : float
    Lower frequency bound in MHz.
freq_hi : float
    Upper frequency bound in MHz.

Returns
-------
tuple of (int, int)
    (ch_start, ch_end) where ch_end is exclusive. In native
    descending order, ch_start corresponds to freq_hi (higher
    frequency = lower channel index).

Raises
------
ValueError
    If freq_lo >= freq_hi or range is outside the band.
````


### load_format

```{py:function} load_format(name_or_path: str) -> VisibilityFormat
```

````text
Load a visibility format configuration.

Parameters
----------
name_or_path : str
    Built-in name ("layout_32ant", "layout_64ant") or path to a JSON file.

Returns
-------
VisibilityFormat
````


## casm_io.correlator.mapping

```{py:currentmodule} casm_io.correlator.mapping
```


### AntennaMapping

```{py:class} AntennaMapping
```

````text
Antenna hardware mapping loaded from CSV.

Examples
--------
>>> ant = AntennaMapping.load("antenna_layout_current.csv")
>>> ant.packet_index(antenna_id=5)
30
>>> ant.snap_adc(antenna_id=5)
(2, 6)
>>> ant.antenna_for_input(30)
5
>>> ant.format_antenna(5)
'Ant 5 | S2A6 → input 30'

Default-path loading (canonical CAsMan-derived layout):

>>> ant = AntennaMapping.load()      # reads $CASM_LAYOUT_CSV / current symlink
````

```{py:method} AntennaMapping.__init__(self, df: pd.DataFrame)
```

```{py:method} AntennaMapping.load(cls, csv_path=None) -> 'AntennaMapping'
```

````text
Load antenna mapping from CSV file.

If ``csv_path`` is None, resolves via
``$CASM_LAYOUT_CSV`` then ``$CASM_LAYOUT_DIR/current`` symlink
(see :func:`casm_io.constants.resolve_layout_path`).

Two CSV schemas are accepted:

1. **Canonical** (what ``casm-build-layout`` writes): columns
   ``antenna_id``/``snap_id``/``adc``/``packet_index`` plus
   optional ``x_m``/``y_m``/``z_m``/``functional``. Legacy column
   name aliases (``antenna``→``antenna_id``, ``snap``→``snap_id``,
   ``packet_idx``→``packet_index``, ``feng_id``→``snap_id``,
   ``feng_idx``→``packet_index``, ``x``/``y``/``z`` →
   ``x_m``/``y_m``/``z_m``) are auto-renamed.

2. **Legacy bf_weights_generator** (test fixtures and old hand-
   edited layouts): columns ``pos_id``/``snap_A``/``adc_A``/
   ``ant64`` plus ``x_east_m``/``y_north_m``/``z_up_m``/
   ``include_in_beamforming``/``pos_type``. Detected when all
   four key columns are present simultaneously and translated
   in place: ``antenna_id = ant64 + 1`` (the convention every
   v1 fixture and test used), ``snap_id = snap_A``,
   ``adc = adc_A``, ``packet_index = snap_A*12 + adc_A``,
   positions renamed.
````

```{py:method} AntennaMapping.dataframe(self) -> pd.DataFrame
```

````text
Raw DataFrame.
````

```{py:method} AntennaMapping.n_antennas(self) -> int
```

````text
Total number of antennas in the mapping.
````

```{py:method} AntennaMapping.packet_index(self, antenna_id: int) -> int
```

````text
Correlator input index for a given antenna.
````

```{py:method} AntennaMapping.snap_adc(self, antenna_id: int) -> tuple[int, int]
```

````text
(snap_id, adc) for a given antenna.
````

```{py:method} AntennaMapping.antenna_for_input(self, packet_idx: int) -> int
```

````text
Antenna ID for a given correlator input index.
````

```{py:method} AntennaMapping.active_antennas(self) -> list[int]
```

````text
List of antenna IDs that are functional (or all if no 'functional' column).
````

```{py:method} AntennaMapping.get_positions(self) -> np.ndarray
```

````text
ENU positions as (n_ant, 3) array [x_m, y_m, z_m].
Raises ValueError if coordinate columns are missing.
````

```{py:method} AntennaMapping.get_packet_indices(self) -> np.ndarray
```

````text
All packet_index values as array, ordered by antenna_id.
````

```{py:method} AntennaMapping.format_antenna(self, antenna_id: int) -> str
```

````text
Human-readable label: 'Ant 5 | S2A6 to input 30'.
````

```{py:method} AntennaMapping.is_in_beamforming(self, antenna_id: int) -> bool
```

````text
Whether this antenna participates in beamforming.

Reads the optional ``include_in_beamforming`` column. If absent,
falls back to ``functional == 1`` (the natural definition for
legacy CSVs).
````

```{py:method} AntennaMapping.slot_table(self, n_snaps: int=6, n_adc: int=12) -> pd.DataFrame
```

````text
Dense (snap_id, adc) -> antenna table covering every slot.

Returns a DataFrame indexed by ``snap_input_idx = snap_id * n_adc + adc``
(0..n_snaps*n_adc-1). For wired slots the row carries
``antenna_id``, ``snap_id``, ``adc``, ``packet_index``, plus
positions/functional flags if present in the source CSV. For
unwired slots the row is filled with ``antenna_id = -1`` and
zeros / NaN.

The default dense layout (n_snaps × n_adc = 72 slots by default)
covers the full CAsMan hardware reality (6 SNAPs × 12 ADCs) and
supersedes what ``Array64Config`` provided in
``bf_weights_generator``.
````

```{py:method} AntennaMapping.positions_64(self, n_snaps: int=6, n_adc: int=12) -> np.ndarray
```

````text
ENU positions indexed by ``snap_input_idx`` (= snap_id*n_adc + adc).

Returns an ``(n_snaps*n_adc, 3)`` float64 array. Unwired slots are
``[0, 0, 0]``. Source columns ``x_m``, ``y_m``, ``z_m`` are read
through ``slot_table()``; if any are missing the corresponding
coordinate is filled with zero.
````

```{py:method} AntennaMapping.active_mask_64(self, n_snaps: int=6, n_adc: int=12) -> np.ndarray
```

````text
Per-slot active mask (shape ``(n_snaps*n_adc,)`` bool).

True iff the slot is wired AND included in beamforming AND
functional. Both flags act as gates, either one set to 0
deactivates the slot. Missing columns default to "no
restriction" (True), so a CSV without flags treats every wired
slot as active.

``functional`` is the runtime override from
:meth:`with_inactive`; ``include_in_beamforming`` is the
layout-time intent set by CAsMan. Both must agree for the slot
to be active.
````

```{py:method} AntennaMapping.antenna_ids_64(self, n_snaps: int=6, n_adc: int=12) -> np.ndarray
```

````text
Per-slot antenna IDs (shape ``(n_snaps*n_adc,)`` int).

Wired slots carry the real antenna_id. Unwired slots are ``-1``.
Note this returns the antenna_id of every wired slot regardless
of active/inactive status; combine with :meth:`active_mask_64`
to select only the active antennas.
````

```{py:method} AntennaMapping.with_inactive(self, antenna_ids) -> 'AntennaMapping'
```

````text
Return a new mapping with the given antennas marked inactive.

Use after inspecting an autocorr plot to drop bad antennas from
every downstream stage without editing the CSV.

>>> ant = AntennaMapping.load(...)
>>> ant = ant.with_inactive([3, 7])    # ants 3 and 7 are now functional=0

The original mapping is unchanged. Antenna IDs not in the
mapping are silently ignored.
````

```{py:method} AntennaMapping.with_only(self, antenna_ids) -> 'AntennaMapping'
```

````text
Return a new mapping where ONLY the given antennas are active.

Inverse of :meth:`with_inactive`: every antenna NOT in the list
is marked inactive. Useful for "I only want these N antennas in
my fringe-stop" workflows.

>>> ant_subset = ant.with_only([1, 2, 5, 8, 12])
````

```{py:method} AntennaMapping.with_snap_output(self, output_mapping: 'AntennaMapping') -> 'DualLayout'
```

````text
Pair this mapping (compute side) with a SNAP-output mapping.

Used by ``bf_weights_generator`` when the F-engine receives data on
a different SNAP wiring than the correlator computes against. Both
mappings must share the same ``antenna_id`` keys.
````


### DualLayout

```{py:class} DualLayout
```

````text
Pair of AntennaMappings: one for compute (correlator), one for SNAP output.

Both mappings share the same ``antenna_id`` keys. Use
:meth:`AntennaMapping.with_snap_output` to construct one.
````

```{py:method} DualLayout.__init__(self, compute: AntennaMapping, output: AntennaMapping)
```

```{py:method} DualLayout.compute_snap_adc(self, antenna_id: int) -> tuple[int, int]
```

````text
SNAP/ADC the correlator sees for this antenna.
````

```{py:method} DualLayout.output_snap_adc(self, antenna_id: int) -> tuple[int, int]
```

````text
SNAP/ADC the F-engine receives this antenna on.
````


## casm_io.correlator.baselines

```{py:currentmodule} casm_io.correlator.baselines
```


### triu_flat_index

```{py:function} triu_flat_index(n: int, i: int, j: int) -> int
```

````text
Index into flattened upper-triangular (including diagonal).

Ordering matches np.triu_indices(n): row 0 cols 0..n-1,
row 1 cols 1..n-1, etc.

Parameters
----------
n : int
    Matrix dimension (number of inputs).
i : int
    Row index (must be <= j).
j : int
    Column index (must be >= i).

Returns
-------
int
    Flat index into the triangular vector.
````


### triu_to_ij

```{py:function} triu_to_ij(n: int, flat_idx: int) -> tuple[int, int]
```

````text
Convert flat index back to (i, j) pair where i <= j.
````


### n_baselines

```{py:function} n_baselines(nsig: int) -> int
```

````text
Number of baselines including autos: nsig*(nsig+1)/2.
````


### build_baseline_plan

```{py:function} build_baseline_plan(ref: int, targets: list[int], nsig: int) -> tuple[np.ndarray, np.ndarray]
```

````text
Build extraction plan for ref->target baselines.

Parameters
----------
ref : int
    Reference input index.
targets : list of int
    Target input indices.
nsig : int
    Number of signal inputs.

Returns
-------
bl_indices : np.ndarray
    Flat indices into triangular vector.
conjugate : np.ndarray
    Boolean array, True where conjugation needed to get V(ref, target).
````


### build_input_subset_plan

```{py:function} build_input_subset_plan(inputs, nsig: int) -> tuple[np.ndarray, np.ndarray, list[int]]
```

````text
Build an extraction plan for the full upper triangle of an input subset.

Selects every pair (i, j), i <= j, among the requested correlator inputs,
ordered exactly like the upper triangle of a matrix whose inputs are the
sorted selection. A caller can therefore treat the result as a complete
visibility set with ``nsig = len(sel)`` and re-use
:func:`triu_flat_index` on the ranks of the selected inputs.

Parameters
----------
inputs : sequence of int
    Correlator input indices to keep. Duplicates are collapsed.
nsig : int
    Number of correlator inputs in the stored data.

Returns
-------
bl_indices : np.ndarray
    Flat indices into the stored triangular vector.
conjugate : np.ndarray
    All False: pairs are taken as stored with i <= j.
sel : list of int
    The sorted, de-duplicated input indices, in output order.
````


### extract_baselines

```{py:function} extract_baselines(data: np.ndarray, bl_indices: np.ndarray, conjugate: np.ndarray) -> np.ndarray
```

````text
Extract and orient baselines as V(ref->target).

Parameters
----------
data : np.ndarray
    Visibility data, shape (T, F, nbaseline, 2) for real/imag
    or (T, F, nbaseline) if already complex.
bl_indices : np.ndarray
    Baseline indices from build_baseline_plan.
conjugate : np.ndarray
    Conjugation flags from build_baseline_plan.

Returns
-------
np.ndarray
    Complex visibility array (T, F, len(bl_indices)).
````


## casm_io.filterbank.reader

```{py:currentmodule} casm_io.filterbank.reader
```


### FilterbankFile

```{py:class} FilterbankFile
```

````text
Lazy-loading filterbank file reader.

Header is parsed on init. Data is loaded lazily on first access
to the `data` property.

Parameters
----------
filepath : str
    Path to .fil file.
beam : int | None
    Beam index to load from a multibeam file. For single-beam files
    this is ignored. For multibeam files, defaults to 0 if not specified.
verbose : bool
    Print info messages during loading.

Attributes
----------
header : dict
    Filterbank header parameters.
backend_used : str
    'sigpyproc' or 'standalone'.
nbeams : int
    Number of beams in the file.
````

```{py:method} FilterbankFile.__init__(self, filepath: str, beam: int | None=None, verbose: bool=True)
```

```{py:method} FilterbankFile.header(self) -> dict
```

```{py:method} FilterbankFile.backend_used(self) -> str
```

```{py:method} FilterbankFile.nchans(self) -> int
```

```{py:method} FilterbankFile.nbeams(self) -> int
```

```{py:method} FilterbankFile.nsamples(self) -> int
```

```{py:method} FilterbankFile.freq_mhz(self) -> np.ndarray
```

```{py:method} FilterbankFile.time_s(self) -> np.ndarray
```

```{py:method} FilterbankFile.data(self) -> np.ndarray
```

````text
Load data on first access (lazy loading).
````


## casm_io.voltage.reader

```{py:currentmodule} casm_io.voltage.reader
```


### mem_available_bytes

```{py:function} mem_available_bytes() -> int | None
```

````text
MemAvailable from /proc/meminfo, or None where that doesn't exist.
````


### default_gulp_samples

```{py:function} default_gulp_samples(n_chan: int, n_inputs: int, mem_fraction: float=0.2) -> int
```

````text
Samples per gulp sized from the RAM free right now.

Unpacking costs 8 bytes of complex64 per sample-channel-input, and the
read path holds roughly two further working copies of a gulp, so a gulp
is budgeted at mem_fraction of MemAvailable / (24 bytes x channels x
inputs). The budget counts available memory only. If MemAvailable is
unreadable, the reader falls back to a 1 s gulp.
````


### VoltageReader

```{py:class} VoltageReader
```

````text
Voltage dump DADA reader with config and subband discovery on init.

Parameters
----------
data_dir : str
    Base directory containing subband subdirectories, either
    chan0_1023/, chan1024_2047/, chan2048_3071/ (legacy) or
    stream_0/ ... stream_5/ (triggered dumps).
timestamp : str
    UTC timestamp string (e.g. '2026-02-17-21:10:43'). Matched as a
    filename prefix, so it can be extended with the OBS_OFFSET field
    ('2026-03-16-00:30:11_0000044756219904') to pick one dump when a
    stream directory holds several dumps with the same UTC_START.
config : str or dict, optional
    Format config to use, as a path to a JSON file or an already
    loaded dict. Default: chosen from the subdirectories in data_dir.
````

```{py:method} VoltageReader.__init__(self, data_dir: str, timestamp: str, config: str | dict | None=None)
```

```{py:method} VoltageReader.subbands_found(self) -> list[int]
```

````text
List of discovered subband indices.
````

```{py:method} VoltageReader.read_subband(self, index: int, n_time: int | None=None, snaps: list[int] | None=None, freq_order: str='descending', trust_header: bool=False, verbose: bool=True, allow_gaps: bool=False, time_offset: int=0) -> dict
```

````text
Read a single DADA subband file.

Parameters
----------
index : int
    Subband index (0-2 legacy, 0-5 stream layout).
n_time : int, optional
    Number of time samples to read, counted after time_offset.
    None = all. For the stream layout this counts across the files
    the dump is split into.
snaps : list of int, optional
    SNAP slot indices to extract. Default: active_snaps from config.
freq_order : str
    'descending' (default, native) or 'ascending'.
trust_header : bool
    If True, trust all header fields.
verbose : bool
    Print progress.
allow_gaps : bool
    Stream layout only. If the files matched by the timestamp prefix
    do not run end to end in OBS_OFFSET, the read raises by default.
    they are usually separate dumps. Set True to stitch across the
    gap (or overlap) with a warning instead.
time_offset : int
    Time samples to skip from the start of the dump before reading.
    Reads clip at the end of the dump, possibly to 0 samples. Lets a
    long dump be read in gulps so it never sits in memory whole.

Returns
-------
dict with keys:
    voltages : dict
        {snap_id: (n_time, n_chan_per_sub, n_adc) complex64}
    header : dict
        Parsed DADA header.
    freq_mhz : np.ndarray
        Frequency axis for this subband.
````

```{py:method} VoltageReader.read_full_band(self, antenna_csv: str | None=None, n_time: int | None=None, snaps: list[int] | None=None, freq_order: str='descending', trust_header: bool=False, verbose: bool=True, allow_gaps: bool=False, subbands: list[int] | None=None, time_offset: int=0, seconds: float | None=None, offset_seconds: float=0.0) -> dict
```

````text
Read all subbands (or a contiguous selection) and stitch them.

The legacy layout needs all selected subbands on disk. A stream dump
can be missing streams (only the streams around the trigger are
written), and those sub-bands are zero-filled with a warning (their
indices come back in `filled_subbands`); only a selection with no
data at all raises. The streams that are present must start at the
same OBS_OFFSET, otherwise they are not the same dump and the read
raises, streams outside the selection are not checked.

Parameters
----------
antenna_csv : str, optional
    Path to antenna mapping CSV. If provided, extracts per-antenna
    voltages as (n_time, n_chan, n_ant).
n_time : int, optional
    Time samples to read per subband, counted after time_offset.
    None = all.
snaps : list of int, optional
    SNAP indices to extract. Default: active_snaps from config.
freq_order : str
    'descending' (default, native) or 'ascending'.
trust_header : bool
    Trust all DADA header fields.
verbose : bool
    Print progress.
allow_gaps : bool
    Stitch across a discontinuity in OBS_OFFSET within a stream
    instead of raising. See read_subband().
subbands : list of int, optional
    Sub-band (stream) indices to read, e.g. [0, 1]. Must be
    contiguous and ascending so the stitched frequency axis has no
    holes. Default: all of them.
time_offset : int
    Time samples to skip from the start of the dump before reading.
    Reads clip at the end of the dump. Lets a long dump be read in
    gulps so it never sits in memory whole.
seconds : float, optional
    The same as n_time, in seconds (one sample is 32.768 us).
    Give one or the other.
offset_seconds : float
    The same as time_offset, in seconds. Give one or the other.

Returns
-------
dict with keys:
    voltages : np.ndarray or dict
        If antenna_csv: (n_time, n_chan, n_ant) complex64.
        If not: {snap_id: (n_time, n_chan, n_adc) complex64}.
        n_chan is 3072 for the full band, 512 per selected sub-band
        otherwise.
    header : dict
        Header from first subband file.
    freq_mhz : np.ndarray
        Frequency axis for the selected sub-bands.
    utc_start : str
        UTC_START from header.
    antenna_df : pd.DataFrame or None
        Antenna mapping if csv was provided.
    filled_subbands : list of int
        Sub-band indices (within the selection) that were
        zero-filled because no data was found for them.
````

```{py:method} VoltageReader.iter_full_band(self, seconds: float | None=None, offset_seconds: float=0.0, gulp_seconds: float | None=None, n_time: int | None=None, time_offset: int=0, gulp_samples: int | None=None, **read_kwargs)
```

````text
Yield read_full_band() results in gulps, so a long dump can be
processed without ever holding it whole.

seconds/n_time bound the total read (None = the whole dump);
offset_seconds/time_offset set where it starts. The gulp defaults to
a size the RAM currently free can hold (default_gulp_samples).
Remaining keyword arguments (snaps, subbands, antenna_csv,
freq_order, ...) pass through to read_full_band; verbose defaults to
False here since a progress print per gulp rarely helps a loop.

>>> for chunk in reader.iter_full_band(seconds=10, snaps=[0]):
...     process(chunk.voltages)
````
