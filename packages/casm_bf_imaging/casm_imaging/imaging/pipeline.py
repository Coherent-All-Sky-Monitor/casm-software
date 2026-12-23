"""
Main imaging pipeline for CASM phased sum imaging.

Provides high-level functions to generate beamformer images from visibility data.
"""

import numpy as np
from pathlib import Path
from datetime import datetime
from astropy.time import Time

# Delegate visibility reads to casm_io's canonical reader. It handles
# auto-discovery under data_root, stitches across observations, and
# returns a VisibilityResult that supports both attribute and dict
# access. The local ``..io`` reader is retained for any callers that
# still need single-observation reads against an explicit base_path.
from casm_io.correlator import read_visibilities as _casm_io_read_visibilities
from casm_io.correlator import load_format as _casm_io_load_format
from casm_io.site import site_path, site_value

from ..calibration import (
    load_antenna_layout,
    DEFAULT_RFI_MASK,
    fringe_stop_single_baseline,
    fit_delay_phase,
    apply_delay_correction,
    coherence_metric,
)
from ..sources.catalog import get_source_altaz, get_source_enu, check_source_visibility
from ..utils.coordinates import unix_to_astropy_time

from .beamformer import (
    make_altaz_image,
    make_lm_image,
    make_altaz_image_real,
    make_altaz_image_real_fast,
)
from .plotting import plot_beamformer_image, plot_beamformer_with_snr, plot_source_track
from .snr import compute_image_snr, theoretical_snr, compare_snr


def make_phased_sum_image(
    source: str,
    time_start: str,
    time_end: str,
    output_dir: str | Path,
    data_root: str | None = None,
    data_dir: str | None = None,
    fmt: str = "layout_64ant",
    layout_file: str | Path | None = None,
    ref_feng_idx: int | None = None,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int | str = -1,
    fast_mode: bool = True,
    compute_snr: bool = True,
    verbose: bool = True,
    show: bool = False,
    save: bool = True,
    # Legacy kwargs (single-observation reads). Either pass these or
    # the new data_root/data_dir; not both.
    base_path: str | None = None,
    base_str: str | None = None,
) -> dict:
    """
    Complete phased sum imaging pipeline.

    Visibility reads delegate to ``casm_io.correlator.read_visibilities``.
    By default, the reader discovers every
    ``visibilities_*`` directory under the configured data_root and stitches together
    any observations overlapping the requested time range. Pass
    ``data_dir`` to pin a single directory, or the legacy
    ``base_path`` + ``base_str`` to read one specific observation.

    Args:
        source: Source name ("sun", "casa", or "taua")
        time_start: Start time in ISO format (Pacific time by default)
        time_end: End time in ISO format
        output_dir: Directory for output files
        data_root: Root path to scan for visibilities_* dirs. Defaults to
            the site data_root. Ignored if data_dir or base_path is given.
        data_dir: Explicit directory containing .dat files (skips
            auto-discovery).
        fmt: Visibility format name passed to
            :func:`casm_io.correlator.load_format` (e.g. ``"layout_64ant"``)
            or a :class:`VisibilityFormat` instance.
        layout_file: Path to antenna layout CSV (site key imaging_layout)
        ref_feng_idx: Reference antenna feng_idx (site key imaging_ref).
        ang_max_deg: Image half-width in degrees
        npix: Image resolution (pixels per side)
        fs_sign: Fringe-stop sign (-1, +1, or "auto")
        fast_mode: Use fast beamformer (time-averaged)
        compute_snr: Whether to compute SNR analysis
        verbose: Print progress
        show: When True, return live matplotlib Figures in result['figures']
            so they render inline in Jupyter. Disk saves still controlled
            by ``save``.
        save: When True (default), save PNGs/NPZ to ``output_dir``.
            Set False with ``show=True`` to render-only.
        base_path: Legacy. If given (with ``base_str``), passed through
            as ``data_dir`` to the casm_io reader.
        base_str: Legacy. Observation base string. Currently informational
            only. ``casm_io.read_visibilities`` selects the matching
            observation by time range, not by base_str.

    Returns:
        dict with:
            - image: Beamformer image (npix, npix)
            - daz_deg, dalt_deg: Coordinate axes
            - delays_ns: Fitted delays per baseline
            - coherence_raw, coherence_fs, coherence_delay: Coherence metrics
            - snr_info: SNR analysis (if compute_snr=True)
            - metadata: Processing metadata
    """
    source = source.lower()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    layout_file = site_path("imaging_layout", override=layout_file)
    ref_feng_idx = int(site_value("imaging_ref", override=ref_feng_idx))

    if verbose:
        print("=" * 60)
        print(f"CASM Phased Sum Imaging: {source.upper()}")
        print("=" * 60)
        print()

    # === Step 1: Load antenna layout ===
    if verbose:
        print("Step 1: Loading antenna layout...")

    layout = load_antenna_layout(layout_file, functional_only=True)
    baselines = layout.get_baselines(ref_feng_idx=ref_feng_idx)
    targets = [bl["target_feng_idx"] for bl in baselines]

    if verbose:
        print(f"  Loaded {len(layout)} functional antennas")
        print(f"  Reference: feng_idx={ref_feng_idx}")
        print(f"  Baselines: {len(baselines)}")
        print()

    # === Step 2: Read visibility data ===
    if verbose:
        print("Step 2: Reading visibility data...")
        print(f"  Time range: {time_start} to {time_end} (Pacific)")

    # Resolve format spec: accept either a VisibilityFormat instance
    # or a name string for casm_io.load_format().
    if isinstance(fmt, str):
        fmt_obj = _casm_io_load_format(fmt)
    else:
        fmt_obj = fmt

    # Legacy base_path: if the caller still passes it, route to data_dir.
    effective_data_dir = data_dir if data_dir is not None else base_path

    data = _casm_io_read_visibilities(
        time_start=time_start,
        time_end=time_end,
        time_tz="America/Los_Angeles",
        data_root=data_root,
        data_dir=effective_data_dir,
        fmt=fmt_obj,
        ref=ref_feng_idx,
        targets=targets,
        # Imaging code below was written against ascending freq axes.
        # Force ascending here to keep downstream behaviour bit-identical.
        freq_order="ascending",
        verbose=verbose,
    )

    vis = data["vis"]
    freq_mhz = np.asarray(data["freq_mhz"])
    # casm_io stores freq in MHz only; derive Hz inline.
    freq_hz = freq_mhz * 1e6
    times_unix = np.asarray(data["time_unix"])

    n_time, n_freq, n_baseline = vis.shape

    if verbose:
        print(f"  Shape: {vis.shape}")
        print()

    # === Step 3: Apply RFI mask ===
    if verbose:
        print("Step 3: Applying RFI mask...")

    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)
    n_good = np.sum(freq_mask)

    if verbose:
        print(f"  Good frequencies: {n_good}/{n_freq}")
        print()

    # === Step 4: Check source visibility ===
    if verbose:
        print(f"Step 4: Computing {source.upper()} position...")

    times_astropy = unix_to_astropy_time(times_unix)
    visibility_info = check_source_visibility(source, times_astropy)

    if visibility_info["fraction_visible"] < 0.5:
        print(f"  WARNING: {source.upper()} is below horizon for "
              f"{100*(1-visibility_info['fraction_visible']):.0f}% of the time!")

    if verbose:
        print(f"  Altitude range: {visibility_info['min_altitude_deg']:.1f}° to "
              f"{visibility_info['max_altitude_deg']:.1f}°")
        print()

    # Get source Alt-Az for each time step
    target_alt_rad, target_az_rad = get_source_altaz(source, times_astropy)

    # === Step 5: Fit cable delays ===
    if verbose:
        print("Step 5: Fitting cable delays...")

    # Get source ENU function for fringe-stopping
    def source_enu_func(times):
        return get_source_enu(source, times)

    # Arrays to store results
    vis_calibrated = np.zeros_like(vis)  # Fringe-stopped and delay-corrected
    delays_ns = np.zeros(n_baseline)
    coherence_raw = np.zeros(n_baseline)
    coherence_fs = np.zeros(n_baseline)
    coherence_delay = np.zeros(n_baseline)

    # Baseline ENU vectors for beamformer
    baselines_enu = np.array([bl["baseline_enu"] for bl in baselines])

    # Determine fringe-stop sign for delay fitting
    if fs_sign == "auto":
        from ..calibration.fringe_stop import auto_detect_sign
        fs_sign_use = auto_detect_sign(
            vis[:, :, 0], freq_hz, times_unix, baselines_enu[0], source_enu_func, freq_mask
        )
        if verbose:
            print(f"  Auto-detected fringe-stop sign: {fs_sign_use}")
    else:
        fs_sign_use = fs_sign

    for i, bl in enumerate(baselines):
        baseline_enu = bl["baseline_enu"]
        vis_bl = vis[:, :, i]  # Raw visibility for this baseline

        # Coherence of raw data
        coherence_raw[i] = np.nanmean(coherence_metric(vis_bl, freq_mask))

        # Fringe-stop temporarily (just for delay fitting)
        vis_fs = fringe_stop_single_baseline(
            vis_bl, freq_hz, times_unix, baseline_enu, source_enu_func, sign=fs_sign_use
        )
        coherence_fs[i] = np.nanmean(coherence_metric(vis_fs, freq_mask))

        # Fit delay on fringe-stopped, masked frequencies
        vis_fs_masked = vis_fs[:, freq_mask]
        freq_hz_masked = freq_hz[freq_mask]
        vis_fs_avg = np.nanmean(vis_fs_masked, axis=0)
        delay_s, phase_offset = fit_delay_phase(vis_fs_avg, freq_hz_masked)
        delays_ns[i] = delay_s * 1e9

        # Apply delay and phase offset correction to fringe-stopped visibility
        vis_fs_delay = apply_delay_correction(vis_fs, freq_hz, delay_s, phase_offset)
        vis_calibrated[:, :, i] = vis_fs_delay

        # Check coherence after delay correction
        coherence_delay[i] = np.nanmean(coherence_metric(vis_fs_delay, freq_mask))

        if verbose:
            print(f"  Baseline {i+1}/{n_baseline} ({bl['label']}): "
                  f"delay={delays_ns[i]:.2f}ns, coh={coherence_delay[i]:.3f}")

    if verbose:
        print()

    # === Step 6: Generate beamformer image ===
    if verbose:
        print("Step 6: Generating beamformer image...")

    # Use masked frequencies for imaging
    vis_for_image = vis_calibrated[:, freq_mask, :]
    freq_hz_for_image = freq_hz[freq_mask]

    # vis_calibrated is already fringe-stopped toward the target (Step 5),
    # so steering must be DIFFERENTIAL from the target direction. The
    # absolute-steering imagers (make_altaz_image[_fast]) would re-apply
    # the full geometric phase on top of the fringe-stop. This caused the historical
    # "fringes instead of a point source" bug.
    import warnings
    warnings.warn(
        "make_phased_sum_image now uses differential steering "
        "(make_altaz_image_real[_fast]); images are real-valued and will "
        "differ from earlier (fringed) output. For absolute-steering "
        "imaging of non-fringe-stopped data use image_around_source.",
        UserWarning,
        stacklevel=2,
    )
    beamformer_func = make_altaz_image_real_fast if fast_mode else make_altaz_image_real

    image, daz_deg, dalt_deg = beamformer_func(
        vis=vis_for_image,
        freq_hz=freq_hz_for_image,
        baselines_enu=baselines_enu,
        target_alt_rad=target_alt_rad,
        target_az_rad=target_az_rad,
        ang_max_deg=ang_max_deg,
        npix=npix,
        fs_sign=fs_sign_use,
        verbose=verbose,
    )

    if verbose:
        print()

    # === Step 7: Compute SNR ===
    snr_info = None
    snr_comparison = None

    if compute_snr:
        if verbose:
            print("Step 7: Computing SNR...")

        snr_info = compute_image_snr(image, daz_deg, dalt_deg)

        # Theoretical SNR
        center_freq_mhz = np.mean(freq_mhz[freq_mask])
        bandwidth_mhz = (freq_mhz[freq_mask][-1] - freq_mhz[freq_mask][0])
        integration_s = times_unix[-1] - times_unix[0]

        theo_info = theoretical_snr(
            source_name=source,
            freq_mhz=center_freq_mhz,
            n_baselines=n_baseline,
            bandwidth_mhz=bandwidth_mhz,
            integration_s=integration_s,
        )

        snr_comparison = compare_snr(snr_info["snr"], theo_info)

        if verbose:
            print(f"  Measured SNR: {snr_info['snr']:.1f}")
            print(f"  Theoretical SNR: {theo_info['snr_theoretical']:.1f}")
            print(f"  Efficiency: {snr_comparison['efficiency_percent']:.1f}%")
            print()

    # === Step 8: Render + (optionally) save outputs ===
    if verbose:
        action = []
        if save:  action.append("save")
        if show:  action.append("show inline")
        action = " + ".join(action) if action else "(no save, no show)"
        print(f"Step 8: Generating figures [{action}]...")

    time_label = f"{time_start.replace(':', '-')}_to_{time_end.replace(':', '-')}"
    img_filename = f"beamformer_{source}_{time_label}.png"

    # close=True only when we're not displaying inline. When show=True
    # we keep the figures live so Jupyter renders them at cell end.
    keep_open = bool(show)

    fig_snr = None
    if snr_info is not None:
        fig_snr = plot_beamformer_with_snr(
            image, daz_deg, dalt_deg, snr_info, source,
            output_path=(output_dir / img_filename.replace(".png", "_snr.png")) if save else None,
            close=not keep_open,
        )

    fig_bf = plot_beamformer_image(
        image, daz_deg, dalt_deg, source,
        output_path=(output_dir / img_filename) if save else None,
        close=not keep_open,
    )

    fig_track = plot_source_track(
        times_unix,
        visibility_info["alt_deg"],
        visibility_info["az_deg"],
        source,
        output_path=(output_dir / f"source_track_{source}_{time_label}.png") if save else None,
        close=not keep_open,
    )

    # Save numpy data only when save=True.
    if save:
        np.savez(
            output_dir / f"beamformer_{source}_{time_label}.npz",
            image=image,
            daz_deg=daz_deg,
            dalt_deg=dalt_deg,
            delays_ns=delays_ns,
            coherence_raw=coherence_raw,
            coherence_fs=coherence_fs,
            coherence_delay=coherence_delay,
            baseline_labels=[bl["label"] for bl in baselines],
            baselines_enu=baselines_enu,
            times_unix=times_unix,
            freq_mhz=freq_mhz[freq_mask],
            source=source,
            time_start=time_start,
            time_end=time_end,
        )
        if verbose:
            print(f"  Saved to: {output_dir}")

    if verbose:
        print()
        print("Done!")

    # Build result dict
    result = {
        "image": image,
        "daz_deg": daz_deg,
        "dalt_deg": dalt_deg,
        "delays_ns": delays_ns,
        "coherence_raw": coherence_raw,
        "coherence_fs": coherence_fs,
        "coherence_delay": coherence_delay,
        "baselines": baselines,
        "baselines_enu": baselines_enu,
        "snr_info": snr_info,
        "snr_comparison": snr_comparison,
        "visibility_info": visibility_info,
        "figures": {
            "beamformer":    fig_bf,
            "beamformer_snr": fig_snr,
            "source_track":  fig_track,
        },
        "metadata": {
            "source": source,
            "time_start": time_start,
            "time_end": time_end,
            "n_time": n_time,
            "n_freq_total": n_freq,
            "n_freq_used": n_good,
            "n_baseline": n_baseline,
            "fs_sign": fs_sign_use,
            "ang_max_deg": ang_max_deg,
            "npix": npix,
            "output_dir": str(output_dir),
        },
    }

    return result


# =============================================================================
# image_around_source (single-cal-path imager)
# =============================================================================
#
# Pipeline:
#   1. Load canonical AntennaMapping (with optional with_inactive overrides).
#   2. Load SVD cal HDF5 (per-antenna gains; same artefact the F-engine got).
#   3. Read visibilities for the time window via casm_io.read_visibilities.
#   4. Apply RFI mask.
#   5. Apply per-antenna cal:  V'_ij = cal_i * conj(cal_j) * V_ij
#      Antenna-based cal preserves closure phases.
#   6. For each pixel in a square ang_max-degree grid centred on the source's
#      mean alt/az during the window, beamform with geometric phases.
#   7. Return image + axes + figures.

from datetime import datetime, timezone


def image_around_source(
    source: str,
    *,
    cal_h5,
    time_start,
    time_end,
    ant=None,
    inactive_antennas=(),
    data_root: str | None = None,
    data_dir=None,
    fmt: str = "layout_64ant",
    time_tz: str = "America/Los_Angeles",
    rfi_mask_version: int | None = 2,
    min_baseline_m: float = 0.0,
    normalize_bandpass: bool = False,
    freq_avg: int = 1,
    subtract_static=None,
    ang_max_deg: float = 5.0,
    npix: int = 51,
    fs_sign: int = -1,
    grid: str = "altaz",
    estimator: str | None = None,
    workers: int = 1,
    output_path=None,
    show: bool = False,
    verbose: bool = True,
) -> dict:
    """Image a ±``ang_max_deg`` square around the named source.

    Calibration comes from the SVD HDF5. Antenna positions come from the
    canonical layout. The legacy :func:`make_phased_sum_image` used
    per-baseline self-calibration.

    Parameters
    ----------
    source : str
        Source name resolvable by
        :func:`casm_vis_analysis.sources.source_altaz`
        (``"sun"``, ``"cas-a"``, ``"cyg-a"``, ``"tau-a"``,
        ``"b0329+54"``, …).
    cal_h5 : path-like or :class:`bf_weights_generator.CalibrationWeights`
        Either a path to a calibration HDF5 produced by
        :func:`casm_calibrator.save_calibration`, or an in-memory
        ``CalibrationWeights`` instance.
    time_start, time_end : str or datetime
        Window passed to :func:`casm_io.read_visibilities`.
    ant : :class:`casm_io.AntennaMapping`, optional
        Canonical layout. Defaults to ``AntennaMapping.load()`` (resolves
        the canonical CSV).
    inactive_antennas : iterable of int
        Antenna IDs to disable at runtime via
        :meth:`AntennaMapping.with_inactive`.
    data_root, data_dir, fmt, time_tz : forwarded to ``read_visibilities``.
    rfi_mask_version : int or None
        Static RFI mask version applied via
        :class:`casm_vis_analysis.RFIMask.from_static`. ``None`` skips
        masking and images the full band.
    min_baseline_m : float
        Drop baselines shorter than this (meters). Short baselines are
        dominated by cross-talk and diffuse sky rather than the source;
        5.0 is a good value for point-source imaging on the current array.
    normalize_bandpass : bool
        Divide each (channel, baseline) by its median |V| over time after
        the cal is applied, so channels contribute with equal weight
        instead of by raw power.
    freq_avg : int
        Block-average this many adjacent kept channels before imaging
        (after cal and normalization). The geometric phase is evaluated
        at each block's mean frequency, so keep blocks narrow enough
        that the phase is ~linear across them: at 32 channels
        (~1 MHz), the phase error across the longest current baseline
        is a few hundredths of a radian. Cuts imaging time by the same
        factor. 1 (default) = no averaging.
    subtract_static : ndarray, optional
        Off-source template ``(n_chan, n_bl_total)`` in native DESCENDING
        channel order. The pipeline subtracts the ``static_vis`` from
        :func:`casm_vis_analysis.offsource.build_static_visibility` before
        imaging. It reverses the channel order to match the
        ascending read order used here.
    ang_max_deg : float
        Half-width of the imaged square in degrees (image covers
        ±ang_max_deg around the source's mean position over the window).
    npix : int
        Pixels per side. Image shape is ``(npix, npix)``.
    fs_sign : int
        Beamformer sign convention (default ``-1``, matches
        ``fringe_stop`` and the rest of the stack).
    grid : str
        ``"altaz"`` (default): plate-carree (dalt, daz) offset grid via
        :func:`make_altaz_image`. Works at moderate altitude and degenerates
        near zenith (the azimuth axis compresses by cos(alt) and pixels
        cross the pole). ``"lm"``: source-tracking tangent-plane (SIN)
        grid via :func:`make_lm_image`. Pixel offsets are true sky
        angles at any altitude, so transit imaging works.
    estimator : str, optional
        ``"abs"`` (magnitude of the coherent sum, non-negative) or
        ``"real"`` (standard linear dirty image, signed, negative
        sidelobes). Defaults per grid: ``"abs"`` for ``"altaz"``
        (historical behavior), ``"real"`` for ``"lm"``.
    workers : int
        Process count for the pixel loop (see
        :func:`make_altaz_image`). 1 = serial.
    output_path : path-like, optional
        Save the figure here. ``None`` → don't save.
    show : bool
        When True, leave the figure live for inline display.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        ``image`` : ndarray, shape ``(npix, npix)``
        ``daz_deg``, ``dalt_deg`` : pixel offset axes (deg)
        ``source_alt_deg``, ``source_az_deg`` : source position at window mid-time
        ``time_unix`` : the window's time samples
        ``baselines`` : dict with the active-antenna pair list used
        ``snr_info`` : dict from :func:`compute_image_snr`
        ``figure`` : matplotlib Figure
    """
    if grid not in ("altaz", "lm"):
        raise ValueError(f"grid must be 'altaz' or 'lm', got {grid!r}")
    if estimator is None:
        estimator = "real" if grid == "lm" else "abs"
    if grid == "altaz" and estimator != "abs":
        raise ValueError("estimator='real' requires grid='lm' "
                         "(the alt/az imager is magnitude-only)")

    # ----- 1. Canonical layout ------------------------------------------
    from casm_io.correlator import (
        AntennaMapping, load_format, read_visibilities,
    )
    fmt_obj = load_format(fmt) if isinstance(fmt, str) else fmt
    if ant is None:
        ant = AntennaMapping.load()
    if inactive_antennas:
        ant = ant.with_inactive(list(inactive_antennas))
    active = sorted(ant.active_antennas())
    n_ant = len(active)
    if n_ant < 2:
        raise ValueError(f"Need ≥2 active antennas; got {n_ant}")

    df = ant.dataframe
    pos = np.array([
        df.loc[df["antenna_id"] == a, ["x_m", "y_m", "z_m"]].values[0]
        for a in active
    ], dtype=np.float64)
    pkt = np.array([int(ant.packet_index(a)) for a in active], dtype=int)

    if verbose:
        print("=" * 60)
        print(f"image_around_source: {source.upper()} (±{ang_max_deg}°)")
        print("=" * 60)
        print(f"layout: {n_ant} active antennas (IDs {active[0]}..{active[-1]})")

    # ----- 2. Load cal weights ------------------------------------------
    from bf_weights_generator import load_calibration_weights, CalibrationWeights
    if isinstance(cal_h5, CalibrationWeights):
        cal = cal_h5
    else:
        cal = load_calibration_weights(str(cal_h5))
    cal_w = np.asarray(cal.weights)                    # (n_cal_ant, n_chan)
    cal_freqs = np.asarray(cal.frequencies_hz)
    cal_ant_to_row = {int(a): i for i, a in enumerate(cal.ant_ids)}
    if verbose:
        print(f"cal:    {len(cal.ant_ids)} antennas, "
              f"{int(np.sum(cal.flags))}/{len(cal.flags)} clean channels")

    # Verify every active antenna has a cal entry.
    missing = [a for a in active if a not in cal_ant_to_row]
    if missing:
        raise ValueError(
            f"cal HDF5 missing antennas {missing}; "
            f"cal has {sorted(cal_ant_to_row.keys())}"
        )

    # ----- 3. Read visibilities -----------------------------------------
    if verbose:
        print(f"reading {time_start} → {time_end} ({time_tz}) ...")
    data = read_visibilities(
        time_start=time_start, time_end=time_end, time_tz=time_tz,
        data_root=data_root, data_dir=data_dir, fmt=fmt_obj,
        # ascending freq order so cal_w (also ascending after load) aligns
        # channel-for-channel.
        freq_order="ascending",
        verbose=False,
    )
    vis_full = np.asarray(data["vis"])              # (T, F, n_bl)
    freq_mhz = np.asarray(data["freq_mhz"])
    freq_hz = freq_mhz * 1e6
    times_unix = np.asarray(data["time_unix"])
    n_time, n_freq, n_bl_total = vis_full.shape
    n_inputs = int((-1 + (1 + 8 * n_bl_total) ** 0.5) / 2)

    if subtract_static is not None:
        static = np.asarray(subtract_static)
        if static.shape != (n_freq, n_bl_total):
            raise ValueError(
                f"subtract_static shape {static.shape} != (n_chan, n_bl) "
                f"= ({n_freq}, {n_bl_total})"
            )
        # Template is in native descending order; this read is ascending.
        static = static[::-1, :]
        vis_full = vis_full - np.where(
            np.isfinite(static), static, 0.0
        ).astype(vis_full.dtype)[None, :, :]
        if verbose:
            print("off-source static template subtracted")

    # ----- 4. RFI mask --------------------------------------------------
    if rfi_mask_version is None:
        good_chan = np.ones(n_freq, dtype=bool)
        n_good = n_freq
        if verbose:
            print(f"RFI mask: skipped (full band, {n_freq} channels)")
    else:
        from casm_vis_analysis import RFIMask, apply_rfi_mask
        apply_rfi_mask(data, RFIMask.from_static(version=rfi_mask_version))
        flagged = np.asarray(data["freq_mask"])     # True = bad
        good_chan = ~flagged
        n_good = int(good_chan.sum())
        if verbose:
            print(f"RFI mask v{rfi_mask_version}: {n_good}/{n_freq} channels kept")

    # ----- 5. Apply per-antenna cal to active cross-baselines ----------
    # Build the n_active × n_active baseline pair list (cross only).
    from casm_io.correlator.baselines import triu_flat_index
    bl_pairs = [
        (i, j) for i in range(n_ant) for j in range(i + 1, n_ant)
        if np.linalg.norm(pos[j] - pos[i]) >= min_baseline_m
    ]
    n_baseline = len(bl_pairs)
    if n_baseline == 0:
        raise ValueError(
            f"min_baseline_m={min_baseline_m} leaves no baselines "
            f"({n_ant} active antennas)"
        )
    if verbose and min_baseline_m > 0:
        n_all = n_ant * (n_ant - 1) // 2
        print(f"baselines: {n_baseline}/{n_all} with |b| >= {min_baseline_m} m")
    bl_flat_idx = np.empty(n_baseline, dtype=np.int64)
    bl_conj = np.zeros(n_baseline, dtype=bool)
    for k, (i, j) in enumerate(bl_pairs):
        p_i, p_j = int(pkt[i]), int(pkt[j])
        i_min, i_max = (p_i, p_j) if p_i <= p_j else (p_j, p_i)
        bl_flat_idx[k] = triu_flat_index(n_inputs, i_min, i_max)
        bl_conj[k] = (p_i > p_j)

    # Slice the active baselines, conjugate where needed.
    vis_band = vis_full[:, good_chan, :][:, :, bl_flat_idx].astype(np.complex64)
    if bl_conj.any():
        vis_band[:, :, bl_conj] = np.conj(vis_band[:, :, bl_conj])
    # vis_band is now V[i,j] in active-ordering, restricted to good channels.

    # Cal: load weights aligned with active antennas, ascending freq.
    cal_freqs_asc = (cal_freqs[1] > cal_freqs[0]) if cal_freqs.size > 1 else True
    if not cal_freqs_asc:
        cal_w = cal_w[:, ::-1]
    if cal_w.shape[1] != n_freq:
        raise ValueError(
            f"cal has {cal_w.shape[1]} channels, vis has {n_freq}"
        )
    cal_per_active = np.array([cal_w[cal_ant_to_row[a]] for a in active])  # (n_ant, n_chan)
    cal_band = cal_per_active[:, good_chan]                                 # (n_ant, n_good)

    # Per-baseline cal: cal_i * conj(cal_j).
    i_idx = np.array([i for (i, j) in bl_pairs])
    j_idx = np.array([j for (i, j) in bl_pairs])
    cal_pair = cal_band[i_idx] * np.conj(cal_band[j_idx])     # (n_baseline, n_good)
    vis_band *= cal_pair.T[None, :, :].astype(np.complex64)
    # vis_band now holds the cal-applied visibilities.

    if normalize_bandpass:
        bp = np.nanmedian(np.abs(vis_band), axis=0, keepdims=True)
        vis_band /= np.where(bp > 0, bp, 1.0)
        if verbose:
            print("bandpass normalized (median |V| per channel/baseline)")

    freq_hz_img = freq_hz[good_chan]
    if freq_avg > 1:
        n_blocks = vis_band.shape[1] // freq_avg
        keep = n_blocks * freq_avg
        vis_band = vis_band[:, :keep, :].reshape(
            n_time, n_blocks, freq_avg, n_baseline).mean(axis=2)
        freq_hz_img = freq_hz_img[:keep].reshape(n_blocks, freq_avg).mean(axis=1)
        if verbose:
            print(f"channels block-averaged x{freq_avg} -> {n_blocks} blocks")

    # ----- 6. Beamform around the source --------------------------------
    from casm_vis_analysis.sources import source_altaz
    s_alt, s_az = source_altaz(source, times_unix)
    s_alt_rad = np.deg2rad(s_alt); s_az_rad = np.deg2rad(s_az)
    mean_alt_deg = float(np.mean(s_alt))
    mean_az_deg = float(np.mean(s_az))
    if verbose:
        print(f"{source} alt range: {s_alt.min():.1f}°-{s_alt.max():.1f}°  "
              f"az: {s_az.min():.1f}°-{s_az.max():.1f}°  "
              f"(mid pointing alt={mean_alt_deg:.1f}° az={mean_az_deg:.1f}°)")

    baselines_enu = np.array([pos[j] - pos[i] for (i, j) in bl_pairs])

    # Per-time source-tracking beamformer (the "slow" path). The fast
    # variant uses the *mean* source direction for all time samples,
    # which silently destroys long-window images: Sun moves 30°+ during
    # a 3 h transit (~8 N-S FWHMs), so the time-averaged vis no longer
    # peaks at a single image position. We always integrate per-time
    # here so rotational synthesis works. The source
    # peak stays at offset (0, 0) regardless of how long the window is.
    if grid == "lm":
        image, daz_deg, dalt_deg = make_lm_image(
            vis=vis_band,
            freq_hz=freq_hz_img,
            baselines_enu=baselines_enu,
            target_alt_rad=s_alt_rad,
            target_az_rad=s_az_rad,
            ang_max_deg=ang_max_deg,
            npix=npix,
            fs_sign=fs_sign,
            estimator=estimator,
            workers=workers,
            verbose=verbose,
        )
    else:
        image, daz_deg, dalt_deg = make_altaz_image(
            vis=vis_band,
            freq_hz=freq_hz_img,
            baselines_enu=baselines_enu,
            target_alt_rad=s_alt_rad,
            target_az_rad=s_az_rad,
            ang_max_deg=ang_max_deg,
            npix=npix,
            fs_sign=fs_sign,
            workers=workers,
            verbose=verbose,
        )

    # SNR ring sized to fit the image. The 10°/14° defaults blow past
    # the edge for small ang_max_deg.
    snr_info = compute_image_snr(
        image, daz_deg, dalt_deg,
        inner_radius_deg=ang_max_deg * 0.4,
        outer_radius_deg=ang_max_deg * 0.85,
    )
    if verbose:
        print(f"image: peak={snr_info['peak']:.3e}  "
              f"bg_mean={snr_info['background_mean']:.3e}  "
              f"bg_σ={snr_info['background_std']:.3e}  "
              f"SNR={snr_info['snr']:.1f}")

    # ----- 7. Plot ------------------------------------------------------
    band_lo, band_hi = freq_hz_img.min() / 1e6, freq_hz_img.max() / 1e6
    mask_label = "no RFI mask" if rfi_mask_version is None else f"RFI v{rfi_mask_version}"
    subtitle = (f"{n_good} chans {band_lo:.0f}–{band_hi:.0f} MHz ({mask_label})"
                + (f", avg x{freq_avg}" if freq_avg > 1 else "")
                + f" | {n_ant} ants, {n_baseline} bl"
                + (f" ≥{min_baseline_m:g} m" if min_baseline_m > 0 else ""))
    if grid == "lm":
        subtitle += f" | l,m grid, {estimator}"
    if estimator == "real":
        plot_kw = dict(cmap="RdBu_r", symmetric=True,
                       xlabel="Δl (true sky degrees, toward increasing az)",
                       ylabel="Δm (true sky degrees, toward increasing alt)")
    else:
        plot_kw = dict(cmap="viridis")
        if grid == "lm":
            plot_kw.update(xlabel="Δl (true sky degrees, toward increasing az)",
                           ylabel="Δm (true sky degrees, toward increasing alt)")
    fig = plot_beamformer_with_snr(
        image, daz_deg, dalt_deg, snr_info, source,
        output_path=output_path, subtitle=subtitle,
        close=not show, **plot_kw,
    )

    return {
        "image": image,
        "daz_deg": daz_deg,
        "dalt_deg": dalt_deg,
        "source_alt_deg": mean_alt_deg,
        "source_az_deg": mean_az_deg,
        "time_unix": times_unix,
        "baselines": {
            "n_baseline": n_baseline,
            "active_antennas": active,
            "baselines_enu": baselines_enu,
            "labels": [f"ant{active[i]}-ant{active[j]}" for (i, j) in bl_pairs],
        },
        # Everything psf_for_result needs to replay this exact imaging
        # configuration on a simulated point source.
        "geometry": {
            "freq_hz": freq_hz_img,
            "target_alt_deg": s_alt,
            "target_az_deg": s_az,
            "ang_max_deg": ang_max_deg,
            "npix": npix,
            "fs_sign": fs_sign,
            "grid": grid,
            "estimator": estimator,
        },
        "snr_info": snr_info,
        "figure": fig,
    }
