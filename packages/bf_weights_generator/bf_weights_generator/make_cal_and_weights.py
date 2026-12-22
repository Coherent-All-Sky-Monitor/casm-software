#!/usr/bin/env python
"""Canonical CASM calibration + beamforming-weights recipe, in one driver.

The driver solves calibrations, builds solar-track and all-sky grids,
and verifies pointing by dividing out the calibration.

Every diagnostic figure lives in ``bf_weights_generator/recipe_diagnostics.py``.
Diagnostics are read-only:
no figure code can change a product byte.

Bit-exact reproduction of the three reference products through this driver is
checked by ``tests/validate_recipe.py`` (see docs/canonical-recipe.md).

FIXED policy (deliberately not knobs):
  FrequencyConfig.layout_64ant(); full-band per-channel solve with
  SVDConfig(threshold=1.0, PHASE_ONLY, block_size=1, masked_band_strategy=
  "zero"); fringe_stop sign=-1; scale_factor=127.0; ``[..., :64]`` slice;
  freq_order="descending"; cal saved through casm_calibrator.save_calibration.

DUAL-POL layouts (a ``pol`` column, one row per ADC input): the cal is
solved once per pol on that pol's inputs and saved as
``cal_<tag>_pol<p>.h5``; the weights file carries each pol's own cal on its
pol axis. Cal paths given for reuse (``cal_path``, fixed-cell ``cal_path``,
``prev_cal_path``) then name both files with a ``{pol}`` placeholder.

TUNABLE: the calibrator source, the time windows, the antenna set, the
reference antenna, the layout, the grid bounds and spacing search, the
verification thresholds, and the output naming.

Nothing here ever uploads. The deploy command is printed for the operator.

Run with python -m bf_weights_generator.make_cal_and_weights --help.

Usage from Python:

    from bf_weights_generator.make_cal_and_weights import RecipeParams, run
    run(RecipeParams(tag="20260820", out_dir="<out_dir>", ...))
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import gc
import json
import os
import shlex
import sys
import traceback
from pathlib import Path
from dataclasses import dataclass, field, asdict, fields
from typing import List, Optional, Sequence, Tuple

import numpy as np

from casm_io.constants import resolve_layout_path
from casm_io.site import site_path
from bf_weights_generator import recipe_diagnostics as rd
from bf_weights_generator import recipe_verify as rv

# ---------------------------------------------------------------------------
# FIXED policy constants (see module docstring)
# ---------------------------------------------------------------------------

FMT_NAME = "layout_64ant"
FRINGE_SIGN = -1
SVD_THRESHOLD = 1.0
SVD_BLOCK_SIZE = 1
SVD_MASKED_BAND_STRATEGY = "zero"
SCALE_FACTOR = 127.0
FREQ_ORDER = "descending"
N_CB_SLOTS = 64
FWHM_FREQ_HZ = 450e6

# Diagnostic band conventions live with the diagnostics (svd_census/cal_diff).
SUNBAND = rd.SUNBAND
RFI_LINES = rd.RFI_LINES
FITBAND = rd.FITBAND
TAUS_NS = rd.TAUS_NS
band_mask = rd.band_mask
LOCAL_TZ = rd.LOCAL_TZ

TRANSIT_BIN = Path(sys.executable).with_name("casm-bf-source-transit")


def layout_pols(mapping) -> list:
    """Pols to solve: ``[0, 1]`` for a dual-pol layout, ``[None]`` without a
    pol column."""
    pols = list(getattr(mapping, "pols", None) or [])
    return pols if pols else [None]


def pol_view(mapping, pol):
    """Single-pol view of ``mapping`` (itself when ``pol`` is None)."""
    return mapping if pol is None else mapping.for_pol(pol)


def pol_path(path, pol):
    """The file of ``pol`` named by a ``{pol}`` cal path template."""
    if pol is None or path is None:
        return path
    if "{pol}" not in path:
        raise ValueError(
            f"dual-pol layout: {path} names one cal file, but each pol needs "
            f"its own. Write the path with a {{pol}} placeholder, e.g. "
            f"cal_<tag>_pol{{pol}}.h5")
    return path.replace("{pol}", str(pol))


def pol_suffix(pol) -> str:
    return "" if pol is None else f"_pol{pol}"


def load_cals(path, pols):
    """CalibrationWeights for :func:`generate_combined_weights`: one cal for a
    single-pol layout, ``{pol: cal}`` for a dual-pol one."""
    from bf_weights_generator.snap_weights import load_calibration_weights
    if pols == [None]:
        return load_calibration_weights(path)
    return {p: load_calibration_weights(pol_path(path, p)) for p in pols}


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class RecipeParams:
    """Every knob of the recipe. Anything not here is fixed policy."""

    # ---- outputs -----------------------------------------------------------
    out_dir: str = "."
    tag: str = "run"

    # ---- cal solve ---------------------------------------------------------
    cal_source: str = "sun"
    """Source name understood by casm_vis_analysis.sources: sun, cyg-a,
    cas-a, tau-a, vir-a, b0329+54 (dashes/plus/space are normalised to
    underscores by the catalog). For anything not in the catalog set
    ``cal_ra``/``cal_dec`` as well and this name becomes the label."""

    cal_ra: Optional[str] = None
    """ICRS RA for a source NOT already in the catalog, e.g. "19h59m28.36s"
    or "299.868deg". Requires ``cal_dec``. Registered into the catalog under
    ``cal_source`` for the duration of the solve and removed afterwards
    (fringe_stop only accepts catalog names). Rejected for ``cal_source="sun"``
    (the sun is special-cased ahead of the catalog, so coordinates would be
    silently ignored) and for any name already in the catalog."""

    cal_dec: Optional[str] = None

    source_window: Optional[Tuple[str, str]] = None
    """(UTC start, UTC end) of the on-source data to solve on."""

    vis_dir: Optional[str] = None
    """Visibility directory to read from. None reads the site value vis_dir."""

    static_window: Optional[Tuple[str, str]] = None
    """(UTC start, UTC end) of an off-source window to average into a static
    visibility and subtract before solving."""

    static_path: Optional[str] = None
    """Where the static npz lives. If it exists it is loaded (and its recorded
    window checked against ``static_window`` when that is set), else built from
    ``static_window``. Default when only ``static_window`` is given:
    <out_dir>/static_<tag>.npz. Setting either one turns static subtraction
    ON."""

    static_window_tol_s: float = 300.0
    """How far the window recorded inside an existing static npz may sit from
    ``static_window`` before the run aborts. Not zero because the realised
    window is the first/last integration inside the request, which observation
    boundaries can push minutes away from it."""

    static_notes: str = ""

    antennas: Optional[Sequence[int]] = None
    """Antenna IDs to solve/beamform with. None = every antenna active in the
    layout CSV."""

    ref_ant: int = 9
    layout_csv: Optional[str] = None
    min_alt_deg: float = 10.0

    min_time_on_source_frac: float = 0.5
    """Minimum fraction of the solve window during which the source must be
    above ``min_alt_deg``. fringe_stop silently falls back to an all-ones time
    mask when the source never rises, which would otherwise solve on noise."""

    cal_path: Optional[str] = None
    """Reuse an existing cal h5 instead of solving. On a dual-pol layout name
    both files with a ``{pol}`` placeholder (``cal_<tag>_pol{pol}.h5``). Skips the whole read/solve
    step, so grid-only rebuilds cost seconds. Mutually exclusive with
    source_window / static_window / static_path / cal_ra."""

    # ---- grid --------------------------------------------------------------
    make_weights: bool = True
    grid_mode: str = "bounds"          # "bounds" | "track" | "exact"
    """"exact" places n_beams by greedy max-coverage of the exact
    array-factor response of the ACTIVE antenna set
    (generate_beam_grid_exact): full azimuth, alt_min_deg..90 including
    zenith, so it adapts to any antenna set and has no zenith cap.
    Recommended for the next all-sky build (it beats the deployed Aug-20
    lattice grid on rate efficiency, worst point and zenith coverage,
    tests/test_exact_grid.py), but NOT the default: a default change
    requires an operator-validated on-sky product. Uses alt_min_deg,
    n_beams, exact_criterion; ignores alt_max/az bounds and the mult
    spacing search."""
    alt_min_deg: float = 20.0
    alt_max_deg: float = 90.0
    az_min_deg: float = 0.0
    az_max_deg: float = 360.0
    n_beams: int = 512
    mult_min: float = 0.05
    mult_max: float = 0.60
    mult_n: int = 56
    """Spacing multiplier search: spacing = mult * FWHM per axis, over
    np.linspace(mult_min, mult_max, mult_n). The grid kept is the one with the
    FEWEST beams that still reaches n_beams."""

    mult_break_below_target: bool = False
    """run_drill_aug15.py stopped the search at the first multiplier that
    undershot n_beams. The Aug-19/Aug-20 builds did not. Only affects results
    if the beam count is non-monotonic in mult."""

    trim: str = "lowest"               # "lowest" | "highest" altitudes kept
    exact_criterion: str = "rate"      # grid_mode="exact": "rate" | "min"
    exact_floor_weight: float = 0.0
    """grid_mode="exact": weight of the saturating tail term (see
    generate_beam_grid_exact). 0.0 is the pure rate criterion."""
    fixed_cells: Sequence[dict] = ()
    """Per-beam single-pointing overrides applied AFTER the normal grid build.
    Each entry is a dict with keys beam, alt_deg, az_deg, cal_path, antennas,
    label: beam ``beam`` is rebuilt as one beam at (alt_deg, az_deg) from
    ``cal_path`` using only ``antennas`` (every other CB slot is exactly zero),
    with the same frequency config, freq order, int8 scale and slot truncation
    as the grid. Used for factorial beam sets that hold the pointing fixed and
    vary the calibration or the antenna set (casm-wiki
    b0329-factorial-2026-09-04.md). The remaining grid beams are untouched.
    Optional key ``pols``: [0], [1] or [0, 1] (default). A one-pol cell keeps
    that pol's weights and sets every weight of the other pol to 0; it needs
    a layout with a pol column."""

    track_sources: Sequence[str] = field(default_factory=list)
    track_date: Optional[str] = None
    track_min_alt_deg: float = 0.0
    track_pad_deg: float = 0.0
    """grid_mode="track": alt/az bounds are the bounding box of the named
    source tracks on track_date (sampled each minute, above track_min_alt_deg),
    padded by track_pad_deg. Beams are then laid on that box by the same
    bounds-mode search. Placing beams ALONG a track (rather than on its
    bounding box) has no helper in bf_weights_generator today: TODO."""

    # ---- verification ------------------------------------------------------
    verify_pointing: bool = True
    """Run the cal-division pointing fit. A failure aborts the run: a weights
    file that does not point where its table says is not deployable."""

    verify_beams: Sequence[int] = (0, 256, 511)
    """Beams put through the cal-division pointing fit. Out-of-range entries
    are clipped to the grid."""

    min_subband_good_frac: float = 0.9
    """Per-subband (512 channels) fraction of solved, non-zero cal channels
    below which the run aborts. A dead subband means the F-engine delivered no
    data there and the beamformer would run on a fraction of the band."""

    nearest_targets: Sequence[Tuple[str, float, float]] = ()
    """(name, alt_deg, az_deg) rows for the nearest-beam table."""

    nearest_sources: Sequence[str] = ()
    """Named sources; their transit alt/az on ``nearest_date`` are appended to
    the nearest-beam table."""

    nearest_date: Optional[str] = None

    # ---- diagnostics -------------------------------------------------------
    prev_cal_path: Optional[str] = None
    """Previous cal h5 for the per-antenna phase/delay diff figure and as the
    comparison case in the beamformed-source check."""

    diagnostics: bool = True
    notebook: bool = True
    execute_notebook: bool = True
    fringe_plot_max_baselines: int = 20
    phase_baselines_per_class: int = 3
    """How many short / medium / long reference-antenna baselines go into the
    phase-vs-frequency figures."""

    beam_check: bool = True
    beam_check_source: str = "cyg-a"
    beam_check_fallback: str = "cas-a"
    """Tried when ``beam_check_source`` is not up, or its data is not on disk."""

    beam_check_date: Optional[str] = None
    beam_check_window: Optional[Tuple[str, str]] = None
    """Explicit (UTC start, UTC end). Default: centred on the source's transit
    on ``beam_check_date`` (or nearest_date / track_date / the solve date)."""

    beam_check_minutes: float = 60.0
    beam_check_off_alt_deg: float = -25.0
    """Altitude offset of the off-source null beam."""

    transit_sources: Sequence[str] = ("sun", "cyg-a", "cas-a", "b0329+54")
    transit_date: Optional[str] = None

    def resolved(self) -> "RecipeParams":
        """Fill in derived defaults."""
        self.layout_csv = str(resolve_layout_path(self.layout_csv))
        if self.static_path is None and self.static_window is not None:
            self.static_path = os.path.join(self.out_dir,
                                            f"static_{self.tag}.npz")
        return self


def validate_params(params: RecipeParams, active_antennas,
                    pols=(None,)) -> None:
    """Reject parameter sets that state two intents at once."""
    pols = list(pols)
    for name in ("cal_path", "prev_cal_path"):
        path = getattr(params, name)
        if path and pols != [None]:
            pol_path(path, pols[0])            # raises without {pol}
    if params.cal_path:
        clashes = [n for n in ("source_window", "static_window", "static_path",
                               "cal_ra", "cal_dec")
                   if getattr(params, n) is not None]
        if clashes:
            raise ValueError(
                f"cal_path reuses an existing cal, so {', '.join(clashes)} "
                f"would be ignored. Drop cal_path to solve, or drop "
                f"{', '.join(clashes)} to reuse.")
    elif params.source_window is None:
        raise ValueError("source_window is required unless cal_path is set")
    if params.ref_ant not in active_antennas:
        raise ValueError(
            f"ref_ant {params.ref_ant} is not in the antenna set "
            f"{list(active_antennas)}")
    if params.trim not in ("lowest", "highest"):
        raise ValueError(f"trim must be 'lowest' or 'highest', "
                         f"got {params.trim!r}")
    if params.grid_mode not in ("bounds", "track", "exact"):
        raise ValueError(f"grid_mode must be 'bounds', 'track' or 'exact', "
                         f"got {params.grid_mode!r}")
    for c in normalise_fixed_cells(params.fixed_cells):
        if not 0 <= c["beam"] < params.n_beams:
            raise ValueError(f"fixed cell {c['label']!r} targets beam "
                             f"{c['beam']}, outside [0, {params.n_beams})")
        if c["pols"] != [0, 1] and pols == [None]:
            raise ValueError(f"fixed cell {c['label']!r} asks for pols "
                             f"{c['pols']}, but layout {params.layout_csv} "
                             f"has no pol column")
        for p in pols:
            path = pol_path(c["cal_path"], p)
            if not os.path.exists(path):
                raise ValueError(f"fixed cell {c['label']!r} cal file not "
                                 f"found: {path}")
        extra = sorted(set(c["antennas"]) - set(active_antennas))
        if extra:
            raise ValueError(f"fixed cell {c['label']!r} lists antennas "
                             f"{extra} that are not in the run's antenna set "
                             f"{list(active_antennas)}")


# ---------------------------------------------------------------------------
# Source handling
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def registered_source(params: RecipeParams):
    """Yield the source key for fringe_stop, registering ad-hoc coordinates.

    fringe_stop resolves names through casm_vis_analysis.sources.CATALOG
    (plus the special-cased "sun"), normalising '-', '+' and ' ' to '_'.
    An explicit RA/Dec is registered into that catalog under the requested
    name FOR THE DURATION OF THE SOLVE ONLY: the key is removed again on the
    way out, success or failure, so nothing leaks into the next run in the
    same process.
    """
    from casm_vis_analysis import sources as _src

    name = params.cal_source
    key = name.lower().replace("-", "_").replace(" ", "_").replace("+", "_")

    if params.cal_ra is None and params.cal_dec is None:
        if key != "sun" and key not in _src.CATALOG:
            raise ValueError(
                f"Unknown source {name!r}. Catalog: sun, "
                f"{', '.join(sorted(_src.CATALOG))}. For anything else "
                f"pass cal_ra and cal_dec.")
        yield name
        return

    if params.cal_ra is None or params.cal_dec is None:
        raise ValueError("cal_ra and cal_dec must be given together.")
    if key == "sun":
        raise ValueError(
            "cal_source='sun' ignores cal_ra/cal_dec: the sun is computed "
            "from ephemeris ahead of the catalog lookup. Use a different "
            "cal_source name for a fixed-coordinate source.")
    if key in _src.CATALOG:
        raise ValueError(
            f"{name!r} is already in the source catalog; passing cal_ra/"
            f"cal_dec would overwrite the built-in J2000 position for every "
            f"consumer in this process. Drop cal_ra/cal_dec to use the "
            f"catalog position, or pick a new name.")

    from astropy.coordinates import SkyCoord
    _src.CATALOG[key] = SkyCoord(params.cal_ra, params.cal_dec, frame="icrs")
    print(f"  registered {name} -> {key} at RA {params.cal_ra} "
          f"Dec {params.cal_dec}", flush=True)
    try:
        yield name
    finally:
        _src.CATALOG.pop(key, None)


def source_transit_altaz(name: str, date_utc: str,
                         step_minutes: float = 1.0) -> Tuple[float, float]:
    """Alt/az of a source at its highest point on a UTC date."""
    alt, az, _ = source_transit(name, date_utc, step_minutes)
    return alt, az


def source_transit(name: str, date_utc: str,
                   step_minutes: float = 1.0) -> Tuple[float, float, float]:
    """(alt_deg, az_deg, unix_time) of a source's highest point on a UTC date."""
    from astropy.time import Time
    from casm_vis_analysis.sources import source_altaz
    t0 = Time(f"{date_utc} 00:00:00", scale="utc").unix
    grid = t0 + np.arange(0.0, 86400.0, step_minutes * 60.0)
    alt, az = source_altaz(name, grid)
    k = int(np.argmax(alt))
    return float(alt[k]), float(az[k]), float(grid[k])


def _utc_string(unix_time: float) -> str:
    from astropy.time import Time
    return Time(float(unix_time), format="unix", scale="utc").iso[:19]


# ---------------------------------------------------------------------------
# Step 1: calibration
# ---------------------------------------------------------------------------

def _read_visibilities(t0, t1, fmt, what, vis_dir=None):
    """read_visibilities with the window in the error message.

    A truncated/stub .dat on disk raises a nameless "negative dimensions"
    ValueError from deep inside the reader; without this the operator has no
    idea which window to go and look at.
    """
    from casm_io.correlator import read_visibilities
    vis_dir = vis_dir or str(site_path("vis_dir"))
    try:
        return read_visibilities(t0, t1, time_tz="UTC", data_dir=vis_dir,
                                 fmt=fmt, verbose=False)
    except Exception as exc:
        raise RuntimeError(
            f"reading {what} visibilities {t0} -> {t1} UTC failed "
            f"(vis_dir={vis_dir}, fmt={FMT_NAME}): {type(exc).__name__}: {exc}"
        ) from exc


def build_manual_static(path, window, note, fmt, tol_s=300.0, vis_dir=None):
    """Load or build the off-source static visibility.

    Numerics verbatim from run_drill_aug15.py::build_manual_static (UTC
    times, ``average_visibility(apply_freq_mask=True)``). An existing file is
    reused only if the window it records matches ``window``; otherwise the run
    stops rather than silently subtracting the wrong sky.
    """
    from casm_vis_analysis.offsource import (average_visibility,
                                             save_static_visibility,
                                             load_static_visibility)
    if os.path.exists(path):
        st = load_static_visibility(path)
        stored = st.get("window_unix")
        if window is not None and stored is not None:
            from astropy.time import Time
            want = [Time(w, scale="utc").unix for w in window]
            off = np.abs(np.asarray(stored) - np.asarray(want))
            if np.any(off > tol_s):
                raise ValueError(
                    f"existing static {path} covers "
                    f"{_utc_string(stored[0])} -> {_utc_string(stored[1])} UTC, "
                    f"but static_window asks for {window[0]} -> {window[1]} "
                    f"({off.max():.0f} s away, tolerance {tol_s:.0f} s). "
                    f"Delete the file to rebuild it, point static_path at the "
                    f"right one, or raise static_window_tol_s.")
            print(f"  reusing existing static {path} "
                  f"(window offset {off.max():.0f} s)", flush=True)
        else:
            print(f"  reusing existing static {path}", flush=True)
        return st
    if window is None:
        raise ValueError(
            f"static_path {path} does not exist and static_window is not set, "
            f"so there is nothing to build the static from.")
    dn = _read_visibilities(window[0], window[1], fmt, "static", vis_dir)
    t = np.asarray(dn["time_unix"])
    sv = average_visibility(dn, time_range_unix=(float(t[0]), float(t[-1])),
                            apply_freq_mask=True).astype(np.complex64)
    save_static_visibility(path, sv, freq_mhz=np.asarray(dn["freq_mhz"]),
                           window_unix=(float(t[0]), float(t[-1])),
                           altitudes=None, notes=note)
    print(f"  built {path} ({(t[-1]-t[0])/60:.0f} min, {len(t)} integrations)",
          flush=True)
    del dn
    gc.collect()
    return load_static_visibility(path)


def solve_calibration(params: RecipeParams, mapping, ant, source,
                      static_vis=None, label="cal", collect_diag=False):
    """One solve: read -> (optional static subtract) -> fringe_stop -> SVD.

    Code path identical to make_cal0819_weights.py step 1 and to
    run_static_night_aug20.py::run_case. ``collect_diag`` additionally copies
    the per-antenna autocorrelations out of the cube before it is freed; that
    is a pure read and cannot affect the solution.
    """
    from casm_io.correlator import load_format
    from casm_vis_analysis.fringe_stop import fringe_stop
    from casm_vis_analysis.offsource import subtract_static_visibility
    from casm_calibrator import svd_calibrate, SVDConfig
    from casm_calibrator.svd import SVDMode

    cfg = SVDConfig(threshold=SVD_THRESHOLD, svd_mode=SVDMode.PHASE_ONLY,
                    block_size=SVD_BLOCK_SIZE,
                    masked_band_strategy=SVD_MASKED_BAND_STRATEGY)
    t0, t1 = params.source_window
    print(f"[cal:{label}] solving {t0} -> {t1} UTC, "
          f"static={'yes' if static_vis is not None else 'no'}", flush=True)
    d = _read_visibilities(t0, t1, load_format(FMT_NAME), "solve-window",
                           params.vis_dir)
    nt = np.asarray(d["vis"]).shape[0]
    dd = d if static_vis is None else subtract_static_visibility(d, static_vis)
    fs = fringe_stop(dd, ant, ref_ant=params.ref_ant, source=source,
                     sign=FRINGE_SIGN, min_alt_deg=params.min_alt_deg)

    # fringe_stop returns an all-True time mask when the source never rises;
    # solving on that is solving on noise, so check it explicitly.
    tmask = np.asarray(fs["time_mask"], dtype=bool)
    frac = float(tmask.mean())
    print(f"  {source} above {params.min_alt_deg} deg for "
          f"{tmask.sum()}/{len(tmask)} integrations ({frac:.0%})", flush=True)
    if frac < params.min_time_on_source_frac:
        raise ValueError(
            f"{source} is above min_alt_deg={params.min_alt_deg} for only "
            f"{frac:.0%} of {t0} -> {t1} UTC (need "
            f"{params.min_time_on_source_frac:.0%}). Pick a window centred on "
            f"the transit, or lower min_time_on_source_frac deliberately.")

    diag = dict(time_mask_frac=frac)
    if collect_diag:
        # RAW autocorrelations: dead/railed feeds are what this panel is for,
        # and subtracting the static would hide a railed level.
        autos, labels = rd.collect_autocorrelations(d, ant)
        diag.update(autos=autos, auto_labels=labels,
                    freq_mhz=np.asarray(d["freq_mhz"]),
                    time_unix=np.asarray(d["time_unix"]))

    cal = svd_calibrate(fs, ant, data=dd, config=cfg)
    r1 = np.asarray(cal["rank1_ratios"])
    print(f"  nt={nt} solved {int(np.asarray(cal['flags']).sum())}/"
          f"{len(np.asarray(cal['freqs_mhz']))} rank1 median "
          f"{np.nanmedian(r1):.2f}", flush=True)
    del d, dd
    gc.collect()
    return cal, nt, fs, diag


# ---------------------------------------------------------------------------
# Step 2: beam grid + weights
# ---------------------------------------------------------------------------

def track_bounds(params: RecipeParams):
    """Alt/az bounding box of the named source tracks on ``track_date``."""
    from astropy.time import Time
    from casm_vis_analysis.sources import source_altaz
    if not params.track_sources or params.track_date is None:
        raise ValueError("grid_mode='track' needs track_sources and track_date")
    t0 = Time(f"{params.track_date} 00:00:00", scale="utc").unix
    grid = t0 + np.arange(0.0, 86400.0, 60.0)
    alts, azs = [], []
    for name in params.track_sources:
        a, z = source_altaz(name, grid)
        keep = a >= params.track_min_alt_deg
        if not keep.any():
            print(f"  WARNING: {name} never rises above "
                  f"{params.track_min_alt_deg} deg on {params.track_date}",
                  flush=True)
            continue
        alts.append(np.asarray(a)[keep])
        azs.append(np.asarray(z)[keep])
    if not alts:
        raise ValueError("no track samples above track_min_alt_deg")
    alt = np.concatenate(alts)
    az = np.concatenate(azs)
    # Unwrap azimuth about the circular mean so a track crossing 0 deg does
    # not produce a 0-360 box.
    ctr = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(az)).mean())) % 360.0
    azu = ctr + (((az - ctr) + 180.0) % 360.0 - 180.0)
    p = params.track_pad_deg
    lo, hi = float(alt.min()) - p, float(alt.max()) + p
    az_lo, az_hi = float(azu.min()) - p, float(azu.max()) + p
    if az_hi - az_lo > 350.0:
        # A box that wide is the whole sky; use the full-azimuth branch of
        # generate_beam_grid_altaz rather than a 359-deg linspace.
        az_lo, az_hi = 0.0, 360.0
    bounds = (max(0.0, lo), min(90.0, hi), az_lo, az_hi)
    print(f"  track box from {list(params.track_sources)} on "
          f"{params.track_date}: alt {bounds[0]:.2f}-{bounds[1]:.2f}, "
          f"az {bounds[2]:.2f}-{bounds[3]:.2f}", flush=True)
    return bounds


def build_grid(params: RecipeParams, arr):
    """Spacing search + trim to exactly n_beams.

    Verbatim from make_cal0819_weights.py step 2 / make_aug20_grid2090_
    weights.py: densest grid (fewest beams) that still reaches n_beams, then
    a stable argsort on altitude keeping the first n_beams indices in file
    order.
    """
    from bf_weights_generator.weights import generate_beam_grid_altaz
    from bf_weights_generator.config import compute_beam_fwhm

    if params.grid_mode == "exact":
        # Opt-in exact-response grid: greedy max-coverage of the exact
        # array-factor response of the active antenna set, full azimuth,
        # alt up to and including 90 (no trim, no zenith cap). The mult
        # spacing search and alt_max/az bounds do not apply.
        from bf_weights_generator.exact_grid import generate_beam_grid_exact
        from bf_weights_generator.config import FrequencyConfig
        freqs_hz = FrequencyConfig.layout_64ant().get_frequencies_hz()
        grid = generate_beam_grid_exact(
            arr.active_positions, freqs_hz,
            n_beams=params.n_beams, alt_min_deg=params.alt_min_deg,
            criterion=params.exact_criterion,
            floor_weight=params.exact_floor_weight)
        alts = np.array([b.alt_deg for b in grid])
        azs = np.array([b.az_deg for b in grid])
        meta = dict(mode="exact", criterion=params.exact_criterion,
                    floor_weight=float(params.exact_floor_weight),
                    n_ant=int(arr.n_active),
                    alt_min=float(alts.min()), alt_max=float(alts.max()),
                    az_min=float(azs.min()), az_max=float(azs.max()),
                    bounds=[float(params.alt_min_deg), 90.0, 0.0, 360.0])
        return grid, meta

    if params.grid_mode == "track":
        alt_min, alt_max, az_min, az_max = track_bounds(params)
    else:
        alt_min, alt_max = params.alt_min_deg, params.alt_max_deg
        az_min, az_max = params.az_min_deg, params.az_max_deg

    fw_ew, fw_ns = compute_beam_fwhm(arr.active_positions, freq_hz=FWHM_FREQ_HZ)
    print(f"  {arr.n_active}-ant FWHM @450 MHz: {fw_ew:.2f} x {fw_ns:.2f} deg",
          flush=True)
    best = None
    for mult in np.linspace(params.mult_min, params.mult_max, params.mult_n):
        g = generate_beam_grid_altaz(alt_min_deg=alt_min, alt_max_deg=alt_max,
                                     az_min_deg=az_min, az_max_deg=az_max,
                                     spacing_ew_deg=mult * fw_ew,
                                     spacing_ns_deg=mult * fw_ns)
        if len(g) >= params.n_beams and (best is None or len(g) < len(best[1])):
            best = (mult, g)
        if params.mult_break_below_target and len(g) < params.n_beams:
            break
    if best is None:
        raise ValueError(
            f"spacing search found no grid with >= {params.n_beams} beams over "
            f"mult {params.mult_min}-{params.mult_max}; widen the search")
    mult, grid = best
    n_pre = len(grid)
    alts_pre = [b.alt_deg for b in grid]
    # kind="stable": ties in altitude must break by grid order, not by
    # whatever introsort does with them, or two runs of the same config could
    # keep different beams.
    order = np.argsort(alts_pre, kind="stable")
    if params.trim == "highest":
        order = order[::-1]
    grid = [grid[i] for i in sorted(order[:params.n_beams])]
    alts = np.array([b.alt_deg for b in grid])
    azs = np.array([b.az_deg for b in grid])
    print(f"  mult={mult:.3f} ({n_pre} beams pre-trim) -> {len(grid)} beams, "
          f"alt {alts.min():.2f}-{alts.max():.2f}, "
          f"az {azs.min():.1f}-{azs.max():.1f}, "
          f"spacing {mult*fw_ew:.2f} x {mult*fw_ns:.2f} deg", flush=True)
    # In track mode the requested box is an UNWRAPPED arc (it can run past
    # 360 deg); the per-beam azimuths come back wrapped into 0-360, so report
    # both rather than pretending the grid spans 0-360.
    meta = dict(mult=float(mult), n_pre_trim=int(n_pre),
                fwhm_ew_deg=float(fw_ew), fwhm_ns_deg=float(fw_ns),
                spacing_ew_deg=float(mult * fw_ew),
                spacing_ns_deg=float(mult * fw_ns),
                alt_min=float(alts.min()), alt_max=float(alts.max()),
                az_min=float(azs.min()), az_max=float(azs.max()),
                az_arc_deg=float(az_max - az_min),
                bounds=[float(alt_min), float(alt_max),
                        float(az_min), float(az_max)])
    return grid, meta


def build_weights(params: RecipeParams, arr, grid, cal_file, out_path,
                  pols=(None,)):
    """Combine + int8 + save. Verbatim from make_cal0819_weights.py step 2.

    ``cal_file`` is a ``{pol}`` template on a dual-pol layout; each pol's
    slots then take that pol's cal.
    """
    from bf_weights_generator.snap_weights import generate_combined_weights
    from bf_weights_generator.io import save_int8_weights_hdf5
    from bf_weights_generator.config import FrequencyConfig
    freq_cfg = FrequencyConfig.layout_64ant()
    comb = generate_combined_weights(grid, arr,
                                     cal_weights=load_cals(cal_file, list(pols)),
                                     freq_config=freq_cfg,
                                     freq_order=FREQ_ORDER)
    w8 = comb.to_int8(scale_factor=SCALE_FACTOR)
    w8.weights_int8 = w8.weights_int8[..., :N_CB_SLOTS]
    if os.path.exists(out_path):
        os.remove(out_path)
    save_int8_weights_hdf5(w8, out_path)
    print(f"  wrote {out_path}", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Step 2b: fixed cells (per-beam single-pointing overrides)
# ---------------------------------------------------------------------------

FIXED_CELL_KEYS = ("beam", "alt_deg", "az_deg", "cal_path", "antennas", "label")
FIXED_CELL_OPTIONAL_KEYS = ("pols",)

FIXED_CELL_PHASE_TOL_DEG = 1.75
"""int8 phase floor at |w| = 127. One LSB on the imaginary axis is
atan(1/127) = 0.45 deg, and independent rounding of the two components on the
worst-placed phasor reaches about 1.75 deg. Two cells built from the SAME cal
at the SAME pointing must agree to within this on every shared slot."""


def normalise_fixed_cells(cells) -> List[dict]:
    """Validate and canonicalise the fixed-cell list."""
    out = []
    for i, c in enumerate(cells or ()):
        missing = [k for k in FIXED_CELL_KEYS if k not in c]
        if missing:
            raise ValueError(f"fixed_cells[{i}] is missing {missing}; each "
                             f"cell needs {list(FIXED_CELL_KEYS)}")
        # A misspelt key (say "pol") would otherwise build a both-pol beam.
        unknown = sorted(set(c) - set(FIXED_CELL_KEYS) - set(FIXED_CELL_OPTIONAL_KEYS))
        if unknown:
            raise ValueError(f"fixed_cells[{i}] has unknown keys {unknown}; "
                             f"allowed: {list(FIXED_CELL_KEYS + FIXED_CELL_OPTIONAL_KEYS)}")
        pols = c.get("pols", [0, 1])
        if (not isinstance(pols, (list, tuple)) or not pols
                or any(p not in (0, 1) for p in pols)
                or len(set(pols)) != len(pols)):
            raise ValueError(f"fixed cell {c['label']!r} has pols {pols!r}; "
                             f"use [0], [1] or [0, 1]")
        out.append(dict(beam=int(c["beam"]),
                        alt_deg=float(c["alt_deg"]),
                        az_deg=float(c["az_deg"]),
                        cal_path=str(c["cal_path"]),
                        antennas=sorted(int(a) for a in c["antennas"]),
                        label=str(c["label"]),
                        pols=sorted(int(p) for p in pols)))
    beams = [c["beam"] for c in out]
    dup = sorted({b for b in beams if beams.count(b) > 1})
    if dup:
        raise ValueError(f"fixed_cells overwrite beam(s) {dup} more than once")
    return out


def _cb_indices(arr, antenna_ids) -> List[int]:
    """CB antenna slots (the weights_int8 antenna axis) of given antennas.

    Both pols of an antenna share one CB slot.
    """
    ids = np.asarray(arr.antenna_ids)
    cb = arr.cb_slots
    max_slots = 1 if arr.pol is None else 2
    out = []
    for aid in antenna_ids:
        slots = np.where(ids == int(aid))[0]
        if not 1 <= len(slots) <= max_slots:
            raise ValueError(f"antenna {aid} occupies {len(slots)} layout "
                             f"slots; expected 1 to {max_slots}")
        cbs = {int(cb[int(k)]) for k in slots}
        if len(cbs) != 1:
            raise ValueError(f"antenna {aid} maps to CB slots {sorted(cbs)}; "
                             f"its pols must share one")
        p = cbs.pop()
        if not 0 <= p < N_CB_SLOTS:
            raise ValueError(f"antenna {aid} maps to CB index {p}, outside "
                             f"[0, {N_CB_SLOTS})")
        out.append(p)
    return sorted(out)


def build_fixed_cell_block(params: RecipeParams, mapping, cell):
    """int8 payload for ONE fixed cell: (2, n_chan, 2, N_CB_SLOTS).

    Same FrequencyConfig, freq_order, int8 scale factor and slot truncation as
    build_weights(); the only differences are the single pointing, the cell's
    own cal file, and the cell's antenna set.

    The array config is restricted to the cell's antennas because
    ``_apply_calibration_weights`` RAISES for an active antenna that the cal
    file never solved (a subset cal only carries its own ant_ids), so a
    17-antenna config against a 15-antenna cal would abort rather than pad.
    Antennas outside the cell are then zeroed EXPLICITLY on the int8 block, so
    the guarantee holds whatever the library does internally.

    A one-pol cell (``pols`` [0] or [1]) is built as a both-pol cell and then
    has the other pol zeroed on the int8 block, so the kept pol is
    byte-identical to that pol of the both-pol cell.
    """
    from bf_weights_generator.snap_weights import Array64Config, generate_combined_weights
    from bf_weights_generator.weights import StationaryPointing
    from bf_weights_generator.config import FrequencyConfig

    ants = cell["antennas"]
    pols = layout_pols(mapping)
    if cell["pols"] != [0, 1] and pols == [None]:
        raise ValueError(f"fixed cell {cell['label']!r} asks for pols "
                         f"{cell['pols']}, but layout {params.layout_csv} "
                         f"has no pol column")
    # A dual-pol mapping lists active antennas per pol; one pol's view names
    # each antenna once.
    pol = pols[0]
    # with_inactive() is relative to the LAYOUT's active set, not to the run's
    # antenna list, so the exclusion set has to be built from the mapping.
    cell_map = mapping.with_inactive(
        sorted(set(pol_view(mapping, pol).active_antennas()) - set(ants)))
    arr = Array64Config.from_antenna_mapping(cell_map)
    active = sorted(pol_view(cell_map, pol).active_antennas())
    if active != ants:
        raise ValueError(
            f"fixed cell '{cell['label']}': layout {params.layout_csv} leaves "
            f"{active} active, not {ants}")

    pointing = StationaryPointing(alt_deg=cell["alt_deg"],
                                  az_deg=cell["az_deg"], name=cell["label"])
    comb = generate_combined_weights(
        [pointing], arr,
        cal_weights=load_cals(cell["cal_path"], pols),
        freq_config=FrequencyConfig.layout_64ant(),
        freq_order=FREQ_ORDER)
    block = comb.to_int8(scale_factor=SCALE_FACTOR).weights_int8[..., :N_CB_SLOTS]

    keep = _cb_indices(arr, ants)
    zero = [p for p in range(N_CB_SLOTS) if p not in keep]
    block = np.array(block)                       # (2, n_chan, 2, 1, n_cb)
    block[..., zero] = 0
    for p in (0, 1):
        if p not in cell["pols"]:
            block[:, :, p] = 0
    return block[:, :, :, 0, :], keep


def apply_fixed_cells(params: RecipeParams, mapping, weights_file, cells,
                      report):
    """Overwrite each fixed cell's beam in an already-written weights file.

    The grid pointings were replaced before build_weights(), so the file's
    alt/az table already states the cell pointings; only the int8 payload is
    rewritten here.
    """
    import h5py

    print("\n[fixed cells]", flush=True)
    rows = []
    with h5py.File(weights_file, "r+") as f:
        W = f["weights_int8"]
        n_beams = int(W.shape[3])
        alt = f["pointings/alt_deg"][...]
        az = f["pointings/az_deg"][...]
        for cell in cells:
            b = cell["beam"]
            if not 0 <= b < n_beams:
                raise ValueError(f"fixed cell '{cell['label']}' targets beam "
                                 f"{b}, outside [0, {n_beams})")
            block, keep = build_fixed_cell_block(params, mapping, cell)
            W[:, :, :, b, :] = block
            nz = int(np.count_nonzero(np.abs(block).max(axis=(0, 1, 2))))
            pols = " ".join(str(p) for p in cell["pols"])
            print(f"  beam {b:3d} {cell['label']:28s} alt {cell['alt_deg']:6.2f} "
                  f"az {cell['az_deg']:6.2f}  pols {pols:3s}  "
                  f"{len(cell['antennas']):2d} ant, "
                  f"{nz} CB slots populated  cal {os.path.basename(cell['cal_path'])}",
                  flush=True)
            rows.append(dict(beam=b, label=cell["label"],
                             alt_deg=cell["alt_deg"], az_deg=cell["az_deg"],
                             cal_path=cell["cal_path"],
                             pols=list(cell["pols"]),
                             n_ant=len(cell["antennas"]),
                             antennas=list(cell["antennas"]),
                             cb_slots=keep, n_slots_populated=nz,
                             stated_alt=float(alt[b]), stated_az=float(az[b])))
    report["fixed_cells"] = rows
    return rows


def write_beam_manifest(params: RecipeParams, weights_file, cells) -> str:
    """BEAM_MANIFEST_<tag>.csv next to the weights file: one row per beam.

    Grid beams carry label "grid", the primary cal and both pols; fixed cells
    carry their own label, cal, antenna list and pols.
    """
    import csv
    import h5py

    by_beam = {c["beam"]: c for c in cells}
    path = os.path.join(os.path.dirname(os.path.abspath(weights_file)),
                        f"BEAM_MANIFEST_{params.tag}.csv")
    with h5py.File(weights_file, "r") as f:
        alt = f["pointings/alt_deg"][...]
        az = f["pointings/az_deg"][...]
    grid_ants = sorted(int(a) for a in (params.antennas or []))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["beam", "label", "alt_deg", "az_deg", "cal_path",
                    "n_ant", "antennas", "pols"])
        for b in range(len(alt)):
            c = by_beam.get(b)
            label = c["label"] if c else "grid"
            cal = c["cal_path"] if c else (params.cal_path or "")
            ants = c["antennas"] if c else grid_ants
            pols = c["pols"] if c else [0, 1]
            w.writerow([b, label, f"{float(alt[b]):.4f}", f"{float(az[b]):.4f}",
                        cal, len(ants), " ".join(str(a) for a in ants),
                        " ".join(str(p) for p in pols)])
    print(f"  wrote {path}", flush=True)
    return path


def fixed_cell_section(cells, manifest_path, report):
    """(title, text, pngs) notebook section listing the fixed cells."""
    lines = ["The grid build was overwritten at these beam indices. Every "
             "other beam is an unmodified grid beam built from the primary "
             "cal. Beam manifest (one row per beam): "
             f"`{manifest_path}`.", "",
             "| beam | label | alt_deg | az_deg | pols | cal | n_ant | "
             "antennas |",
             "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        lines.append(f"| {c['beam']} | {c['label']} | {c['alt_deg']:.2f} | "
                     f"{c['az_deg']:.2f} | "
                     f"{' '.join(str(p) for p in c['pols'])} | "
                     f"`{c['cal_path']}` | {c['n_ant']} | "
                     f"{' '.join(str(a) for a in c['antennas'])} |")
    pairs = report.get("fixed_cell_phase_pairs") or []
    if pairs:
        lines += ["", f"Same-pointing int8 phase difference on shared antenna "
                      f"slots and pols. Cells sharing a cal file must agree "
                      f"to within the int8 floor {FIXED_CELL_PHASE_TOL_DEG} "
                      f"deg; cells on different cals are reported, not "
                      f"asserted.", "",
                  "| beams | pointing | same cal | shared pols | shared slots "
                  "| median abs diff | max abs diff | verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in pairs:
            if r["pass"] is None:
                verdict = ("n/a (no shared pol)" if not r["shared_pols"]
                           else "n/a (different cals)")
            else:
                verdict = "PASS" if r["pass"] else "FAIL"
            lines.append(
                f"| {r['beam_a']} vs {r['beam_b']} | alt {r['alt_deg']:.2f} "
                f"az {r['az_deg']:.2f} | {r['same_cal']} | "
                f"{' '.join(str(p) for p in r['shared_pols']) or '-'} | "
                f"{r['n_shared_slots']} | {r['median_abs_deg']:.2f} deg | "
                f"{r['max_abs_deg']:.2f} deg | {verdict} |")
    return ("Fixed cells (per-beam calibration/antenna overrides)",
            "\n".join(lines), [])


def _slot_phase_deg(block):
    """Per-(channel, CB slot) phase in degrees of an int8 cell block.

    ``block`` is (2, n_chan, 2, n_cb). Both pols are stacked on the channel
    axis, (2 * n_chan, n_cb), so every check covers both.
    """
    re = np.concatenate([block[0, :, 0, :], block[0, :, 1, :]]).astype(np.float64)
    im = np.concatenate([block[1, :, 0, :], block[1, :, 1, :]]).astype(np.float64)
    return np.rad2deg(np.arctan2(im, re)), (re != 0) | (im != 0)


def verify_fixed_cells(weights_file, cells, report):
    """Zeroing + same-pointing phase-difference check on the fixed cells.

    (i) every CB slot outside a cell's antenna list, and every slot of a pol
        the cell drops, is exactly zero;
    (ii) for every pair of cells at the same (alt, az): if the two share a cal
         file the int8 phase difference on shared slots and pols must be
         within FIXED_CELL_PHASE_TOL_DEG, otherwise the per-slot difference is
         reported and nothing is asserted (different cals legitimately differ).
         A pair with no pol in common is reported, not asserted.
    """
    import h5py

    print("\n[verify fixed cells]", flush=True)
    blocks, live, stray = {}, {}, {}
    with h5py.File(weights_file, "r") as f:
        W = f["weights_int8"]
        for c in cells:
            blk = W[:, :, :, c["beam"], :]
            ph, good = _slot_phase_deg(blk)
            blocks[c["beam"]] = ph
            live[c["beam"]] = good
            stray[c["beam"]] = [p for p in (0, 1)
                                if p not in c["pols"] and np.any(blk[:, :, p])]

    zero_rows = []
    for c in cells:
        keep = set(c["cb_slots"])
        bad = [p for p in range(N_CB_SLOTS)
               if p not in keep and live[c["beam"]][:, p].any()]
        zero_rows.append(dict(beam=c["beam"], label=c["label"],
                              pols=list(c["pols"]),
                              n_zeroed=N_CB_SLOTS - len(keep),
                              nonzero_outside_cell=bad,
                              nonzero_dropped_pols=stray[c["beam"]]))
        if bad:
            raise RuntimeError(
                f"fixed cell '{c['label']}' (beam {c['beam']}) has nonzero "
                f"weights on CB slots {bad}, which are not in its antenna "
                f"list {c['antennas']}")
        if stray[c["beam"]]:
            raise RuntimeError(
                f"fixed cell '{c['label']}' (beam {c['beam']}) carries pols "
                f"{c['pols']} but has nonzero weights on pol "
                f"{stray[c['beam']]}")
    print(f"  zeroing: {len(cells)}/{len(cells)} cells have exactly zero "
          f"outside their antenna list and pols", flush=True)
    for c in cells:
        print(f"    beam {c['beam']:3d} {c['label']:28s} pols "
              f"{' '.join(str(p) for p in c['pols'])}", flush=True)

    pairs = []
    print(f"  {'beam_a':>6} {'beam_b':>6} {'alt':>6} {'az':>6} {'same_cal':>8} "
          f"{'pols':>4} {'n_slot':>6} {'med_dphi':>9} {'max_dphi':>9}",
          flush=True)
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            if (a["alt_deg"], a["az_deg"]) != (b["alt_deg"], b["az_deg"]):
                continue
            shared = sorted(set(a["cb_slots"]) & set(b["cb_slots"]))
            same_cal = (os.path.realpath(a["cal_path"])
                        == os.path.realpath(b["cal_path"]))
            # A dropped pol is all zero (checked above), so the live masks
            # below already restrict the comparison to these pols.
            shared_pols = [p for p in a["pols"] if p in b["pols"]]
            per_slot = []
            for p in shared:
                m = live[a["beam"]][:, p] & live[b["beam"]][:, p]
                if not m.any():
                    continue
                d = (blocks[a["beam"]][m, p] - blocks[b["beam"]][m, p]
                     + 180.0) % 360.0 - 180.0
                per_slot.append(dict(cb_slot=p,
                                     median_abs_deg=float(np.median(np.abs(d))),
                                     max_abs_deg=float(np.abs(d).max())))
            worst = max((r["max_abs_deg"] for r in per_slot), default=0.0)
            med = float(np.median([r["median_abs_deg"] for r in per_slot])
                        ) if per_slot else 0.0
            row = dict(beam_a=a["beam"], beam_b=b["beam"],
                       label_a=a["label"], label_b=b["label"],
                       alt_deg=a["alt_deg"], az_deg=a["az_deg"],
                       same_cal=bool(same_cal), shared_pols=shared_pols,
                       n_shared_slots=len(per_slot),
                       median_abs_deg=med, max_abs_deg=worst,
                       tol_deg=FIXED_CELL_PHASE_TOL_DEG,
                       per_slot=per_slot)
            row["pass"] = (bool(worst <= FIXED_CELL_PHASE_TOL_DEG)
                           if same_cal and shared_pols else None)
            pairs.append(row)
            print(f"  {a['beam']:6d} {b['beam']:6d} {a['alt_deg']:6.2f} "
                  f"{a['az_deg']:6.2f} {str(same_cal):>8} "
                  f"{' '.join(str(p) for p in shared_pols) or '-':>4} "
                  f"{len(per_slot):6d} {med:9.3f} {worst:9.3f}"
                  + ("  FAIL" if row["pass"] is False else ""), flush=True)

    failed = [r for r in pairs if r["pass"] is False]
    if failed:
        raise RuntimeError(
            "same-cal, same-pointing fixed cells disagree beyond the int8 "
            f"floor {FIXED_CELL_PHASE_TOL_DEG} deg: "
            + ", ".join(f"beams {r['beam_a']}/{r['beam_b']} "
                        f"max {r['max_abs_deg']:.2f} deg" for r in failed))
    report["fixed_cell_zeroing"] = zero_rows
    report["fixed_cell_phase_pairs"] = pairs
    return pairs

# ---------------------------------------------------------------------------
# Step 3: verification
# ---------------------------------------------------------------------------

def sep_deg(alt, az, alt0, az0):
    """Angular separation, make_aug20_grid2090_weights.py."""
    a, z = np.deg2rad(alt), np.deg2rad(az)
    a0, z0 = np.deg2rad(alt0), np.deg2rad(az0)
    c = np.sin(a) * np.sin(a0) + np.cos(a) * np.cos(a0) * np.cos(z - z0)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def check_cal_subbands(params: RecipeParams, cal_file, report, pol=None):
    """Per-subband solved-channel fractions; abort on a dead subband."""
    cal_file = pol_path(cal_file, pol)
    rows = rv.subband_flag_table(cal_file)
    what = "" if pol is None else f" pol {pol}"
    print(f"  cal{what} subbands (512 ch each):", flush=True)
    for r in rows:
        print(f"    sb{r['subband']} ch {r['chan_lo']:4d}-{r['chan_hi']:4d} "
              f"{r['freq_lo_mhz']:7.2f}-{r['freq_hi_mhz']:7.2f} MHz  "
              f"good {r['n_good']:4d}/{r['n_chan']:4d} "
              f"({r['good_frac']:.3f})", flush=True)
    report[f"cal_subbands{pol_suffix(pol)}"] = rows
    bad = [r for r in rows if r["good_frac"] < params.min_subband_good_frac]
    if bad:
        raise RuntimeError(
            f"cal{what} has dead subband(s): "
            + ", ".join(f"sb{r['subband']} {r['good_frac']:.3f}" for r in bad)
            + f" (need {params.min_subband_good_frac:.2f}). Check the "
              "F-engine / missing-subband diagnostic before deploying.")
    return rows


def verify(params: RecipeParams, weights_file, cal_file, grid_meta, report,
           fixed_cells=(), pols=(None,)):
    """Pointing stats, int8 sanity, cal-division coherence, nearest beams.

    ``fixed_cells`` are the rows returned by apply_fixed_cells(); when present
    they get the zeroing and same-pointing phase-difference check on top, and
    the pointing fit skips the pol a one-pol cell drops.
    """
    import h5py
    from bf_weights_generator.snap_weights import load_calibration_weights

    print("\n[verify]", flush=True)
    with h5py.File(weights_file) as f:
        W = f["weights_int8"]
        shape = tuple(int(s) for s in W.shape)
        alt = f["pointings/alt_deg"][...]
        az = f["pointings/az_deg"][...]
        sl = W[:, 1500].astype(np.int32)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v)
                 for k, v in f.attrs.items()}
    print(f"  weights_int8 shape {shape}", flush=True)
    print(f"  pointings: n={len(alt)} alt {alt.min():.2f}-{alt.max():.2f} "
          f"(median {np.median(alt):.2f}) az {az.min():.2f}-{az.max():.2f}",
          flush=True)
    print(f"  int8 @ch1500: min={int(sl.min())} max={int(sl.max())} "
          f"mean|v|={np.abs(sl).mean():.2f} (must be NONZERO)", flush=True)
    if np.abs(sl).max() == 0:
        os.remove(weights_file)       # never leave a deployable-looking dud
        raise RuntimeError(
            f"all-zero int8 payload at ch1500; removed {weights_file}")
    report["pointings"] = dict(n=int(len(alt)), alt_min=float(alt.min()),
                               alt_max=float(alt.max()),
                               alt_median=float(np.median(alt)),
                               az_min=float(az.min()), az_max=float(az.max()))
    report["int8"] = dict(shape=list(shape), ch1500_min=int(sl.min()),
                          ch1500_max=int(sl.max()),
                          ch1500_mean_abs=float(np.abs(sl).mean()))
    report["weights_attrs"] = {k: str(v) for k, v in attrs.items()}

    for p in pols:
        check_cal_subbands(params, cal_file, report, pol=p)

    # ---- cal-division pointing coherence -------------------------------
    rows = []
    skipped = []
    # A one-pol fixed cell has no weights on its other pol to fit.
    zeroed = {(p, c["beam"]) for c in fixed_cells for p in (0, 1)
              if p not in c["pols"]}
    if not params.verify_pointing:
        print("  pointing fit SKIPPED (verify_pointing=False)", flush=True)
    else:
        meta = rv.load_file(weights_file)
        beams = sorted({int(np.clip(b, 0, len(alt) - 1))
                        for b in params.verify_beams})
        print(f"  cal-division pointing fit on beams {beams}", flush=True)
        print(f"  {'pol':>3} {'beam':>5} {'stated_alt':>10} {'stated_az':>10} "
              f"{'fit_alt':>9} {'fit_az':>9} {'coh_fit':>8} {'coh_stated':>10} "
              f"{'dalt':>7} {'daz':>8}", flush=True)
        for p in pols:
            calw = load_calibration_weights(pol_path(cal_file, p))
            for b in beams:
                if (p, b) in zeroed:
                    skipped.append(dict(pol=p, beam=b))
                    print(f"  {p:3d} {b:5d}  skipped: fixed cell with pol "
                          f"{p} zeroed", flush=True)
                    continue
                r = rv.fit_beam(weights_file, b, meta, calw,
                                pol=0 if p is None else p)
                daz = (r["fit_az"] - r["stated_az"] + 180) % 360 - 180
                r["dalt"] = r["fit_alt"] - r["stated_alt"]
                r["daz"] = daz
                rows.append(r)
                print(f"  {r['pol']:3d} {b:5d} {r['stated_alt']:10.3f} "
                      f"{r['stated_az']:10.3f} {r['fit_alt']:9.3f} "
                      f"{r['fit_az']:9.3f} {r['coh_fit']:8.4f} "
                      f"{r['coh_stated']:10.4f} {r['dalt']:7.3f} {daz:8.3f}",
                      flush=True)
    report["pointing_fit"] = [{k: (float(v) if isinstance(v, (int, float,
                                                              np.floating))
                                   else v)
                               for k, v in r.items()} for r in rows]
    report["pointing_fit_skipped"] = skipped

    # ---- nearest-beam table --------------------------------------------
    targets = [(str(n), float(a), float(z)) for n, a, z in params.nearest_targets]
    for name in params.nearest_sources:
        if params.nearest_date is None:
            raise ValueError("nearest_sources needs nearest_date")
        a, z = source_transit_altaz(name, params.nearest_date)
        targets.append((f"{name} transit {params.nearest_date}", a, z))
    near = []
    if targets:
        print("  nearest beam to each target:", flush=True)
    for name, a0, z0 in targets:
        dd = sep_deg(alt, az, a0, z0)
        k = int(np.argmin(dd))
        near.append(dict(target=name, target_alt=a0, target_az=z0, beam=k,
                         beam_alt=float(alt[k]), beam_az=float(az[k]),
                         sep_deg=float(dd[k])))
        print(f"    {name}: alt={a0:.2f} az={z0:.2f} -> beam {k} "
              f"alt={alt[k]:.2f} az={az[k]:.2f} sep={dd[k]:.2f} deg",
              flush=True)
    report["nearest_beams"] = near
    report["grid"] = grid_meta

    if fixed_cells:
        verify_fixed_cells(weights_file, fixed_cells, report)
    return report


def _deploy_commands(params, weights_file):
    stage_dir = os.path.abspath(os.path.join(params.out_dir, f"dryrun_{params.tag}"))
    command = ["casm-deploy-weights", os.path.abspath(weights_file)]
    return (command + ["-o", stage_dir],
            command + ["--upload", "--save-defaults", "-o", stage_dir])


def print_operator_commands(params: RecipeParams, weights_file):
    """Dry-run / deploy / transit commands. Nothing is executed here."""
    stage, upload = _deploy_commands(params, weights_file)
    srcs = " ".join(params.nearest_sources) or params.cal_source
    print(f"""
NEXT STEPS (operator; this driver never uploads)
  1) dry-run inspect (no network side effects):
     {shlex.join(stage)}
  2) deploy (uploads; a human action, per casm-wiki weights-and-deploy.md):
     {shlex.join(upload)}
     Omit --save-defaults only if you want the next restart to revert.
  3) beam schedule for the day:
     {TRANSIT_BIN} \\
       {weights_file} --sources {srcs} \\
       --date {params.nearest_date or params.track_date or 'YYYY-MM-DD'} \\
       --time-tz America/Los_Angeles
""", flush=True)


# ---------------------------------------------------------------------------
# Step 4: diagnostic figures (all drawing lives in recipe_diagnostics)
# ---------------------------------------------------------------------------

def _beam_check_window(params: RecipeParams, source):
    """(start, end) UTC strings centred on the source's transit."""
    if params.beam_check_window is not None:
        return tuple(params.beam_check_window)
    date = (params.beam_check_date or params.nearest_date or params.track_date
            or params.transit_date)
    if date is None and params.source_window is not None:
        date = str(params.source_window[0])[:10]
    if date is None:
        return None
    _alt, _az, t_transit = source_transit(
        source.lower().replace("-", "_").replace("+", "_"), date)
    half = params.beam_check_minutes * 30.0     # minutes/2 -> seconds
    return (_utc_string(t_transit - half), _utc_string(t_transit + half))


def run_diagnostics(params, mapping, ant, ants, cal, cal_file, fs_primary,
                    solve_diag, cal_cases, weights_file, report, sections,
                    pol=None):
    """Every figure the notebook shows. Failures here never lose a product.

    ``mapping``/``ant`` are the views of ``pol`` and ``cal_file`` its cal;
    figure names, section titles and report keys carry the pol.
    """
    figs_dir = os.path.join(params.out_dir, "figs")
    os.makedirs(figs_dir, exist_ok=True)
    sfx = pol_suffix(pol)
    tag = params.tag + sfx
    prefix = "" if pol is None else f"Pol {pol}: "
    prev_cal = pol_path(params.prev_cal_path, pol)

    def fig(name):
        return os.path.join(figs_dir, f"{name}_{tag}.png")

    def section(title, text, pngs, per_pol=True):
        sections.append(((prefix if per_pol else "") + title, text,
                         [p for p in pngs if p]))

    def step(name, fn):
        """Run one diagnostic; log and continue if it fails."""
        try:
            return fn()
        except Exception as exc:                       # pragma: no cover
            print(f"  DIAGNOSTIC '{name}' FAILED "
                  f"({type(exc).__name__}: {exc})", flush=True)
            traceback.print_exc()
            report.setdefault("diagnostic_failures", {})[prefix + name] = (
                f"{type(exc).__name__}: {exc}")
            sections.append((prefix + name, f"**SKIPPED** - this diagnostic raised "
                                   f"`{type(exc).__name__}: {exc}`.", []))
            return None

    # ---- 1. autocorrelation spectra ------------------------------------
    if solve_diag and "autos" in solve_diag:
        def _autos():
            png = fig("autocorr")
            rd.plot_autocorr_spectra(
                solve_diag["autos"], solve_diag["freq_mhz"],
                solve_diag["auto_labels"], solve_diag["time_unix"], png,
                f"Autocorrelation spectra, solve window "
                f"({rd.utc_local_title(solve_diag['time_unix'])})",
                freq_mask=fs_primary.get("freq_mask") if fs_primary else None)
            section("Autocorrelation spectra of the active antennas",
                    "Time-averaged autocorrelation power per antenna over the "
                    "same visibilities the cal was solved on.\n\n"
                    "*Healthy*: every panel shows the same smooth bandpass "
                    "shape at a similar level, with the known narrow RFI "
                    "lines. *Sick*: a flat/featureless panel (dead feed), one "
                    "sitting 12+ dB above the rest (railed ADC), or a whole "
                    "512-channel block at the floor (missing subband).",
                    [png])
        step("Autocorrelation spectra", _autos)

    # ---- 2-4. phase vs frequency through the stages --------------------
    if fs_primary is not None:
        def _phases():
            sel, labels, lengths = rd.select_ref_baselines(
                fs_primary, ant, params.phase_baselines_per_class)
            report["phase_baselines" + sfx] = [
                dict(index=int(i), label=l.replace("\n", " "),
                     length_m=float(x))
                for i, l, x in zip(sel, labels, lengths)]
            freq = np.asarray(fs_primary["freq_mhz"])
            tu = np.asarray(fs_primary["time_unix"])

            saw = fig("phase_raw_sawtooth")
            rd.plot_sawtooth(fs_primary, sel, labels, lengths, saw,
                             f"Raw cross-correlation phase vs frequency, "
                             f"ref ant {params.ref_ant} "
                             f"({rd.utc_local_title(tu)})")
            raw = fig("phase_stage1_raw")
            rd.plot_phase_stage(np.asarray(fs_primary["vis"])[:, :, sel], freq,
                                labels, raw, tu)
            section("Raw cross-correlation phase vs frequency (the delay "
                    "sawtooth)",
                    "Time-averaged raw phase for short, medium and long "
                    "reference-antenna baselines, ordered by baseline length. "
                    "First figure is wrapped phase (the sawtooth), second is "
                    "unwrapped.\n\n"
                    "*Healthy*: a clean linear ramp, wrapping many times "
                    "across the band - that slope is the geometric delay "
                    "plus the antenna's cable delay, so it grows with "
                    "baseline length only roughly. *Sick*: phase noise with "
                    "no ramp (no fringes on that baseline) or jumps at "
                    "subband edges.",
                    [saw, raw])

            stopped = fig("phase_stage2_fringe_stopped")
            rd.plot_phase_stage(
                np.asarray(fs_primary["vis_stopped"])[:, :, sel], freq,
                labels, stopped, tu)
            section("The same baselines after fringe-stopping",
                    "Geometric delay toward the calibrator removed "
                    "(`sign=-1`); only instrumental phase is left.\n\n"
                    "*Healthy*: the fast ramp is gone, leaving slow "
                    "structure - a residual cable delay of a few ns plus "
                    "bandpass ripple. *Sick*: the ramp survives (wrong source "
                    "or wrong antenna positions).",
                    [stopped])

            resid = fig("phase_stage3_calibrated")
            rd.plot_phase_stage(
                rd.calibrated_baselines(fs_primary, cal, sel), freq, labels,
                resid, tu, unwrap=False)
            section("After fringe-stopping AND the solved cal",
                    "The same baselines with the per-antenna solution divided "
                    "out: `V_ij conj(g_i) g_j`. Plotted wrapped, not "
                    "unwrapped.\n\n"
                    "*Healthy*: flat at zero across the band on every "
                    "baseline. *Sick*: any surviving slope (the delay the "
                    "solve failed to absorb) or a band where the residual "
                    "scatters over the full +/-pi.",
                    [resid])
        step("Phase vs frequency through the stages", _phases)

    # ---- 5. per-antenna gain phase + delay fit -------------------------
    def _gainfits():
        png = fig("gain_delay_fits")
        csv = os.path.join(params.out_dir, f"gain_delay_fits_{tag}.csv")
        _p, tab = rd.plot_gain_delay_fits(cal_file, params.ref_ant, png, csv,
                                          tag=tag)
        if "resid_rms_rad" in tab:
            report["gain_delay_fits" + sfx] = dict(
                median_resid_rms_rad=float(np.nanmedian(tab["resid_rms_rad"])),
                max_abs_delay_ns=float(np.nanmax(np.abs(tab["delay_ns"]))))
        section("Per-antenna solved gain phase with the fitted delay",
                f"Blue: the solved gain phase referenced to antenna "
                f"{params.ref_ant}. Red: the best-fit pure delay "
                f"(+/-300 ns brute-force search, `run_cal_diff.py`). Panel "
                f"titles carry the delay and the residual rms. Table: "
                f"`gain_delay_fits_{tag}.csv`.\n\n"
                "*Healthy*: the red line tracks the blue points across the "
                "whole band with residual rms well under ~0.5 rad. *Sick*: "
                "a large residual (structure a delay cannot describe) or a "
                "delay jumping by an ADC-sample multiple vs the last cal.",
                [png])
    step("Per-antenna gain phase with delay fit", _gainfits)

    # ---- 6. rank-1 ratio -----------------------------------------------
    if cal_cases:
        def _rank1():
            png = fig("rank1_vs_freq")
            meds = rd.plot_rank1(cal_cases, png,
                                 f"Fringe-stopped {params.cal_source} rank-1 "
                                 f"vs frequency, {len(ants)} ants, "
                                 f"{params.source_window[0]} - "
                                 f"{params.source_window[1]} UTC")
            report["rank1_medians" + sfx] = {k: list(v) for k, v in meds.items()}
            section("Rank-1 ratio vs frequency",
                    "Per-channel sigma_1/sigma_2 of the fringe-stopped "
                    "visibility matrix (phase-only SVD). Dashed line at 1.0, "
                    "dotted at the primary median.\n\n"
                    "*Healthy*: well above 1 across the band - the source "
                    "dominates and the channel is trustworthy. *Sick*: "
                    "hugging 1.0, or collapsing over a whole subband.",
                    [png])
        step("Rank-1 ratio vs frequency", _rank1)

    # ---- 7. singular values vs frequency -------------------------------
    if cal is not None and "singular_values" in cal:
        def _svd():
            png = fig("svd_vs_freq")
            _p, stats = rd.plot_svd_vs_freq(
                cal, png,
                f"SVD of the solve matrix, {len(ants)} ants, "
                f"{params.cal_source} {params.source_window[0]} - "
                f"{params.source_window[1]} UTC")
            report["svd_vs_freq" + sfx] = stats
            section("SVD singular values vs frequency",
                    "sigma_1..6 of the per-channel phase-only solve matrix "
                    "(left, log scale) and the rank-1 fraction "
                    "sigma_1/sum(sigma) (right), the "
                    "`svd_census/svd_vs_freq` view. The entries are "
                    "unit-modulus with a zeroed diagonal, so a perfectly "
                    "coherent point source gives sigma_1 = N-1 and a rank-1 "
                    "fraction of 0.5, not 1.\n\n"
                    "*Healthy*: sigma_1 pinned near N-1, far above "
                    "sigma_2..k, and the fraction near 0.5 in band. *Sick*: "
                    "the singular values bunch together and the fraction "
                    "falls toward the incoherent floor 1/N.",
                    [png])
        step("SVD singular values vs frequency", _svd)

    # ---- 8. fringe-stop waterfalls -------------------------------------
    if fs_primary is not None:
        def _waterfalls():
            fdir = os.path.join(figs_dir, f"fringe_{tag}")
            os.makedirs(fdir, exist_ok=True)
            fpngs = rd.plot_fringe_stopped(fs_primary, mapping, fdir,
                                           params.fringe_plot_max_baselines)
            section("Fringe-stopped visibility waterfalls",
                    "Per SNAP pair: raw phase, the geometric model, and the "
                    "fringe-stopped residual, against local time.\n\n"
                    "*Healthy*: raw and model show the same fringe pattern "
                    "and the residual is vertically banded (constant in "
                    "time). *Sick*: residual fringes still sloping in time "
                    "(bad positions/source) or a baseline that is pure "
                    "speckle (dead antenna).",
                    fpngs)
        step("Fringe-stopped visibility waterfalls", _waterfalls)

    # ---- 9. static A/B --------------------------------------------------
    if "static_ab" + sfx in report:
        ab = report["static_ab" + sfx]
        section("Static A/B",
                f"In-band rank-1 median with the static subtracted: "
                f"{ab['with_static_band']:.3f}; without: "
                f"{ab['no_static_band']:.3f}. Full band: "
                f"{ab['with_static_full']:.3f} vs {ab['no_static_full']:.3f}."
                f"\n\n*Healthy*: subtracting the static raises the in-band "
                f"rank-1 median. If it lowers it, the static window was not "
                f"quiet.", [])

    # ---- 10. cal diff vs the previous cal -------------------------------
    if prev_cal:
        def _caldiff():
            png = fig("cal_diff")
            csv = os.path.join(params.out_dir, f"cal_diff_{tag}.csv")
            p, loss = rd.plot_cal_diff(cal_file, prev_cal,
                                       params.ref_ant, png, csv)
            if p:
                report["cal_diff_band_avg_coherence" + sfx] = loss
                section("Per-antenna phase and delay diff vs the previous cal",
                        f"New cal minus `{prev_cal}`, referenced "
                        f"to antenna {params.ref_ant}. Band-averaged "
                        f"predicted coherent beam power if the OLD cal were "
                        f"kept: {loss:.3f}. Table: `cal_diff_{tag}.csv`.\n\n"
                        "*Healthy*: differences flat and small; predicted "
                        "coherence near 1 means nothing moved. *Sick*: clean "
                        "delay slopes per antenna (something re-cabled or an "
                        "ADC slipped) - deploying the new cal is then "
                        "necessary, not optional.", [png])
        step("Cal diff vs previous cal", _caldiff)

    # ---- 11. beamformed response on a bright source ---------------------
    if params.beam_check:
        def _beam():
            tried = []
            for src in [params.beam_check_source, params.beam_check_fallback]:
                if not src or src in tried:
                    continue
                tried.append(src)
                win = _beam_check_window(params, src)
                if win is None:
                    continue
                print(f"  beam check on {src}: {win[0]} -> {win[1]} UTC",
                      flush=True)
                res = rd.beamform_source_check(
                    cal_file, params.layout_csv, ants, src, win,
                    fig(f"beam_check_{src.replace('-', '')}"),
                    prev_cal_file=prev_cal, pol=pol, vis_dir=params.vis_dir,
                    off_alt_deg=params.beam_check_off_alt_deg,
                    min_alt_deg=params.min_alt_deg)
                if "skipped" in res:
                    print(f"    SKIP: {res['skipped']}", flush=True)
                    continue
                report["beam_check" + sfx] = res
                lines = "; ".join(f"{k} = {v['coh']:+.4f}"
                                  for k, v in res["summary"].items())
                print(f"    {lines}", flush=True)
                section(f"Beamformed response on {src}",
                        f"Coherent beam steered at {src} through the "
                        f"available span with the just-solved cal, in the "
                        f"visibility domain "
                        f"(`P = 2 Re sum_ij w_i w_j* V_ij`, normalised by "
                        f"`2 sum |V_ij|` so 1.0 is a perfectly phased point "
                        f"source). Window {win[0]} - {win[1]} UTC, "
                        f"{res['n_integrations']} integrations, altitude "
                        f"{res['alt_range'][0]:.1f}-{res['alt_range'][1]:.1f} "
                        f"deg. Band-averaged: {lines}.\n\n"
                        "*Healthy*: the new cal is clearly above zero and "
                        "beats both the off-source null and the previous "
                        "cal. *Sick*: on-source sitting at the null level - "
                        "the cal does not phase the array on an independent "
                        "source. Caveat: the null is a rough control, not a "
                        "zero - an altitude-offset beam can still land on "
                        "real sky structure, so read it as a scale, not as "
                        "a floor.",
                        [res["png"]])
                return
            section(f"Beamformed response on {params.beam_check_source}",
                    f"**SKIPPED** - no usable window for "
                    f"{' or '.join(tried) or 'the requested source'}: the "
                    f"visibilities are not on disk, or the source does not "
                    f"rise above {params.min_alt_deg} deg there. Set "
                    f"`beam_check_window` explicitly to force one.", [])
        step("Beamformed source check", _beam)

    # ---- 12. beam grid + transit coverage -------------------------------
    if weights_file:
        def _grid():
            png = fig("beam_grid").replace(sfx + ".png", ".png")
            rd.plot_grid_map(weights_file, png, report.get("nearest_beams", []),
                             f"Beam grid {tag}: {report['pointings']['n']} "
                             f"pointings, alt "
                             f"{report['pointings']['alt_min']:.1f}-"
                             f"{report['pointings']['alt_max']:.1f} deg")
            section("Beam grid",
                    "Alt/az of every beam, coloured by beam index; red stars "
                    "are the nearest-beam targets.\n\n"
                    "*Healthy*: the targets sit inside the beam cloud, well "
                    "under a beam FWHM from the nearest beam. *Sick*: a "
                    "target outside the grid, or a visible hole in the "
                    "coverage.", [png], per_pol=False)
        step("Beam grid", _grid)

        def _transit():
            date = (params.transit_date or params.nearest_date
                    or params.track_date
                    or (str(params.source_window[0])[:10]
                        if params.source_window else None))
            if date is None:
                raise ValueError("no date for the transit plot; set "
                                 "transit_date")
            png = fig("source_transit").replace(sfx + ".png", ".png")
            rd.plot_transit_coverage(weights_file, params.transit_sources,
                                     date, png)
            report["transit_plot"] = dict(date=date,
                                          sources=list(params.transit_sources))
            section("Source-transit coverage of the new grid",
                    f"`bf_weights_generator.plot_source_transit` (the same "
                    f"machinery as `casm-bf-source-transit`) for "
                    f"{', '.join(params.transit_sources)} on {date}, local "
                    f"time.\n\n"
                    "*Healthy*: each source of interest passes through beams "
                    "for a usable stretch of the day. *Sick*: a source that "
                    "never enters a beam - the grid is pointed somewhere "
                    "else.", [png], per_pol=False)
        step("Source-transit coverage", _transit)


# ---------------------------------------------------------------------------
# Step 5: diagnostics notebook
# ---------------------------------------------------------------------------

def write_notebook(params: RecipeParams, nb_path, sections, provenance):
    """Build cal_<tag>_diagnostics.ipynb and execute it so it reads as a report.

    Cells reference the PNGs by path relative to the notebook, and execution
    embeds the images as base64 outputs, so the file survives being copied
    away from out_dir.
    """
    try:
        import nbformat as nbf
    except ImportError as exc:
        print(f"  notebook SKIPPED: nbformat not importable ({exc})",
              flush=True)
        return None

    here = os.path.dirname(os.path.abspath(nb_path))
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(
        f"# CASM cal + weights diagnostics: `{params.tag}`\n\n"
        f"Generated by `bf_weights_generator/make_cal_and_weights.py` "
        f"(canonical recipe, see `docs/canonical-recipe.md`). Every figure is "
        f"described under its own heading, with what a healthy and a sick "
        f"version look like. All time axes are local time at OVRO.\n\n"
        f"## Provenance\n\n```json\n"
        f"{json.dumps(provenance, indent=2, default=str)}\n```\n\n"
        f"## Parameters\n\n```json\n"
        f"{json.dumps(asdict(params), indent=2, default=str)}\n```\n")]
    cells.append(nbf.v4.new_code_cell(
        "import os\n"
        "from IPython.display import Image, display\n"
        f"os.chdir({here!r})\n"
        "print(os.getcwd())"))
    for title, text, pngs in sections:
        md = f"## {title}\n"
        if text:
            md += f"\n{text}\n"
        cells.append(nbf.v4.new_markdown_cell(md))
        if pngs:
            rel = [os.path.relpath(p, here) for p in pngs]
            cells.append(nbf.v4.new_code_cell(
                "for p in %s:\n"
                "    if os.path.exists(p):\n"
                "        display(Image(filename=p))\n"
                "    else:\n"
                "        print('MISSING FIGURE:', p)" % repr(rel)))
    nb["cells"] = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3",
                                 "language": "python", "name": "python3"}
    if params.execute_notebook:
        try:
            from nbclient import NotebookClient
            NotebookClient(nb, timeout=900, kernel_name="python3",
                           allow_errors=True,
                           resources={"metadata": {"path": here}}).execute()
        except Exception as exc:                   # pragma: no cover
            print(f"  notebook execution failed "
                  f"({type(exc).__name__}: {exc}); saving unexecuted",
                  flush=True)
    with open(nb_path, "w") as fh:
        nbf.write(nb, fh)
    print(f"  wrote {nb_path}", flush=True)
    return nb_path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _write_report(report, path):
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    return path


def run(params: RecipeParams):
    """Execute the recipe. Returns a dict of output paths + the report."""
    from casm_io.correlator import AntennaMapping, load_format
    from bf_weights_generator.snap_weights import Array64Config

    params = params.resolved()
    os.makedirs(params.out_dir, exist_ok=True)
    fmt = load_format(FMT_NAME)
    mapping = AntennaMapping.load(params.layout_csv)
    all_active = set(pol_view(mapping, layout_pols(mapping)[0]).active_antennas())
    ants = sorted(all_active if params.antennas is None
                  else set(int(a) for a in params.antennas))
    missing = sorted(set(ants) - all_active)
    if missing:
        raise ValueError(f"antennas not active in {params.layout_csv}: {missing}")
    pols = layout_pols(mapping)
    validate_params(params, ants, pols)
    ant = mapping.with_inactive(sorted(all_active - set(ants)))
    assert sorted(pol_view(ant, pols[0]).active_antennas()) == ants
    print(f"[setup] layout {params.layout_csv}\n"
          f"  {len(ants)} antennas: {ants}\n  ref_ant {params.ref_ant}\n"
          f"  pols {'none (single-pol layout)' if pols == [None] else pols}",
          flush=True)

    out = dict(out_dir=params.out_dir, tag=params.tag)
    report = dict(params=asdict(params), antennas=ants,
                  versions=dict(numpy=np.__version__,
                                python=sys.version.split()[0]))
    rep_path = os.path.join(params.out_dir, f"report_{params.tag}.json")
    sections = []

    # ---------------- 1. calibration -----------------------------------
    # One solve per pol on a dual-pol layout; cal_file is then a {pol}
    # template naming both files.
    sols = {p: (None, None, None, []) for p in pols}
    if params.cal_path:
        cal_file = params.cal_path
        print(f"[cal] reusing {cal_file} (no solve)", flush=True)
        report["cal_reused"] = True
    else:
        from casm_calibrator import save_calibration
        static = None
        if params.static_path is not None:
            print("[static] building/loading off-source static", flush=True)
            static = build_manual_static(
                params.static_path, params.static_window,
                params.static_notes or
                f"static for cal tag {params.tag}.", fmt,
                tol_s=params.static_window_tol_s, vis_dir=params.vis_dir)
        cal_file = os.path.join(
            params.out_dir,
            f"cal_{params.tag}{'' if pols == [None] else '_pol{pol}'}.h5")
        with registered_source(params) as source:
            for p in pols:
                sfx = pol_suffix(p)
                what = "" if p is None else f" pol {p}"
                ant_p = pol_view(ant, p)
                cal_cases = []
                cal, nt, fs_primary, solve_diag = solve_calibration(
                    params, mapping, ant_p, source,
                    static_vis=None if static is None else static["static_vis"],
                    label=f"primary{sfx}", collect_diag=params.diagnostics)
                cal_cases.append((np.asarray(cal["freqs_mhz"]),
                                  np.asarray(cal["rank1_ratios"]),
                                  f"{params.cal_source}{what}, "
                                  f"{'static-subtracted' if static is not None else 'no static'}",
                                  "tab:green"))
                if static is not None and params.diagnostics:
                    # A/B: the same window without the static, for the figure.
                    cal0, _, _, _ = solve_calibration(
                        params, mapping, ant_p, source, static_vis=None,
                        label=f"nostatic-AB{sfx}")
                    cal_cases.append((np.asarray(cal0["freqs_mhz"]),
                                      np.asarray(cal0["rank1_ratios"]),
                                      f"{params.cal_source}{what}, no static",
                                      "tab:red"))
                    r1s = np.asarray(cal["rank1_ratios"])
                    r10 = np.asarray(cal0["rank1_ratios"])
                    f = np.asarray(cal["freqs_mhz"])
                    ab = dict(
                        with_static_full=float(np.nanmedian(r1s)),
                        with_static_band=float(np.nanmedian(r1s[band_mask(f)])),
                        no_static_full=float(np.nanmedian(r10)),
                        no_static_band=float(np.nanmedian(r10[band_mask(f)])))
                    report[f"static_ab{sfx}"] = ab
                    print(f"  static A/B{what}: with "
                          f"{ab['with_static_band']:.3f} "
                          f"vs without {ab['no_static_band']:.3f} "
                          f"(in-band rank-1 median)", flush=True)

                path = pol_path(cal_file, p)
                save_calibration(cal, path, n_time_averaged=nt, overwrite=True)
                print(f"  wrote {path}", flush=True)
                report[f"cal{sfx}"] = dict(
                    n_time_averaged=int(nt),
                    n_solved=int(np.asarray(cal["flags"]).sum()),
                    rank1_median=float(np.nanmedian(
                        np.asarray(cal["rank1_ratios"]))),
                    time_on_source_frac=solve_diag["time_mask_frac"])
                np.savez(os.path.join(params.out_dir,
                                      f"rank1_vs_freq_{params.tag}{sfx}.npz"),
                         freq_mhz=np.asarray(cal["freqs_mhz"]),
                         rank1=np.asarray(cal["rank1_ratios"]),
                         antennas=np.array(ants))
                sols[p] = (cal, fs_primary, solve_diag, cal_cases)
    out["cal_file"] = cal_file
    if pols != [None]:
        out["cal_files"] = {p: pol_path(cal_file, p) for p in pols}

    # ---------------- 2. weights ---------------------------------------
    weights_file = None
    grid_meta = {}
    if params.make_weights:
        print("\n[weights]", flush=True)
        arr = Array64Config.from_antenna_mapping(ant)
        # The grid depends on positions only; one pol's view avoids listing
        # each antenna twice.
        grid, grid_meta = build_grid(
            params, Array64Config.from_antenna_mapping(pol_view(ant, pols[0])))
        cells = normalise_fixed_cells(params.fixed_cells)
        if cells:
            # State the cell pointings in the grid BEFORE the build, so the
            # file's alt/az table is right and only the int8 payload has to be
            # rewritten per cell afterwards.
            from bf_weights_generator.weights import StationaryPointing
            for c in cells:
                grid[c["beam"]] = StationaryPointing(
                    alt_deg=c["alt_deg"], az_deg=c["az_deg"], name=c["label"])
            grid_meta["n_fixed_cells"] = len(cells)
            grid_meta["fixed_cell_beams"] = [c["beam"] for c in cells]
        weights_file = os.path.join(params.out_dir,
                                    f"weights_{params.tag}_"
                                    f"{len(ants)}ant_{len(grid)}_int8.h5")
        build_weights(params, arr, grid, cal_file, weights_file, pols=pols)
        out["weights_file"] = weights_file
        if cells:
            cells = apply_fixed_cells(params, mapping, weights_file, cells,
                                      report)
            out["beam_manifest"] = write_beam_manifest(params, weights_file,
                                                       cells)
        verify(params, weights_file, cal_file, grid_meta, report,
               fixed_cells=cells, pols=pols)
        print_operator_commands(params, weights_file)
    else:
        # No weights to verify, but the cal itself still has to be sound.
        print("\n[verify]", flush=True)
        for p in pols:
            check_cal_subbands(params, cal_file, report, pol=p)

    if params.make_weights and report.get("fixed_cells"):
        sections.append(fixed_cell_section(report["fixed_cells"],
                                           out.get("beam_manifest", ""),
                                           report))

    # The products exist and are verified at this point: write the report
    # before anything cosmetic can fail.
    _write_report(report, rep_path)
    out["report_json"] = rep_path
    print(f"\n[report] {rep_path}", flush=True)

    # ---------------- 3. diagnostics ------------------------------------
    if params.diagnostics:
        print("\n[diagnostics]", flush=True)
        for p in pols:
            cal, fs_primary, solve_diag, cal_cases = sols[p]
            try:
                # Grid and transit plots do not depend on pol: draw them once.
                run_diagnostics(params, pol_view(mapping, p), pol_view(ant, p),
                                ants, cal, pol_path(cal_file, p), fs_primary,
                                solve_diag, cal_cases,
                                weights_file if p == pols[0] else None,
                                report, sections, pol=p)
            except Exception as exc:                   # pragma: no cover
                print(f"  DIAGNOSTICS BLOCK FAILED ({type(exc).__name__}: "
                      f"{exc}); products are already written", flush=True)
                traceback.print_exc()
                report[f"diagnostics_error{pol_suffix(p)}"] = (
                    f"{type(exc).__name__}: {exc}")

    # ---------------- 4. notebook + final report -------------------------
    if params.notebook and sections:
        provenance = dict(driver=os.path.abspath(__file__),
                          cal_file=cal_file, pols=pols,
                          weights_file=weights_file,
                          layout=params.layout_csv, antennas=ants,
                          grid=grid_meta,
                          report_json=rep_path,
                          numpy=np.__version__,
                          fixed_policy=dict(
                              freq_config="FrequencyConfig.layout_64ant()",
                              svd=dict(threshold=SVD_THRESHOLD,
                                       mode="PHASE_ONLY",
                                       block_size=SVD_BLOCK_SIZE,
                                       masked_band_strategy=SVD_MASKED_BAND_STRATEGY),
                              fringe_stop_sign=FRINGE_SIGN,
                              scale_factor=SCALE_FACTOR,
                              freq_order=FREQ_ORDER,
                              cb_slots=N_CB_SLOTS))
        nb_path = os.path.join(params.out_dir,
                               f"cal_{params.tag}_diagnostics.ipynb")
        if write_notebook(params, nb_path, sections, provenance):
            out["notebook"] = nb_path

    _write_report(report, rep_path)
    out["report"] = report
    print("MAKE_CAL_AND_WEIGHTS_DONE", flush=True)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_FIELD_TYPES = None


def _field_type(name):
    global _FIELD_TYPES
    if _FIELD_TYPES is None:
        _FIELD_TYPES = {f.name: str(f.type) for f in fields(RecipeParams)}
    if name not in _FIELD_TYPES:
        raise SystemExit(f"unknown parameter: {name}. Known: "
                         f"{', '.join(sorted(_FIELD_TYPES))}")
    return _FIELD_TYPES[name]


def _typed(name, value):
    """Coerce an already-parsed value to the declared field type.

    Applied to BOTH ``--param`` and ``--config`` values so a config file that
    says ``"mult_min": 0`` or ``"source_window": [...]`` produces exactly what
    a Python caller would have passed.
    """
    t = _field_type(name)
    if value is None:
        if "Optional" not in t:
            raise SystemExit(f"{name} is not optional (type {t})")
        return None
    if t == "bool":
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if t in ("Optional[Tuple[str, str]]", "Tuple[str, str]"):
        v = list(value)
        if len(v) != 2:
            raise SystemExit(f"{name} needs exactly two entries, got {v!r}")
        return (str(v[0]), str(v[1]))
    if t in ("Sequence[Tuple[str, float, float]]",):
        return tuple((str(a), float(b), float(c)) for a, b, c in value)
    if t in ("Optional[Sequence[int]]", "Sequence[int]"):
        return tuple(int(x) for x in value)
    if t in ("Sequence[str]",):
        return tuple(str(x) for x in value)
    if t in ("Sequence[dict]",):
        return tuple(dict(x) for x in value)
    if t == "float":
        return float(value)
    if t == "int":
        return int(value)
    if t in ("str", "Optional[str]"):
        return str(value)
    return value


def _coerce(name, value):
    """Parse a --param VALUE string into the dataclass field's type."""
    t = _field_type(name)
    if t == "bool":
        return str(value).lower() in ("1", "true", "yes", "on")
    if value == "None":
        return _typed(name, None)
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        parsed = value
    return _typed(name, parsed)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Canonical CASM calibration + beamforming-weights recipe. "
                    "Orchestrates casm_io / casm_vis_analysis / casm_calibrator "
                    "/ bf_weights_generator. Never uploads.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Knobs (--param NAME VALUE, VALUE parsed as a Python literal):\n"
               + "\n".join(f"  {f.name:26s} {f.type}"
                           for f in fields(RecipeParams)))
    ap.add_argument("--config", help="JSON file of parameter overrides")
    ap.add_argument("--param", nargs=2, action="append", metavar=("NAME", "VALUE"),
                    default=[], help="Override one parameter; repeatable")
    ap.add_argument("--print-params", action="store_true",
                    help="Print the resolved parameters and exit")
    args = ap.parse_args(argv)

    kwargs = {}
    if args.config:
        with open(args.config) as fh:
            for k, v in json.load(fh).items():
                kwargs[k] = _typed(k, v)
    for name, value in args.param:
        kwargs[name] = _coerce(name, value)
    params = RecipeParams(**kwargs)
    if args.print_params:
        print(json.dumps(asdict(params.resolved()), indent=2, default=str))
        return 0
    run(params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
