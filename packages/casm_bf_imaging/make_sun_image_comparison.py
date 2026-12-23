#!/usr/bin/env python3
"""
Sun imaging comparison: Linear Fit vs Per-Frequency Phasor calibration.

Generates images for 3 baseline configs × 2 calibration modes × 2 frequency bands.

Baseline configurations:
1. NS only (4 baselines) - reference to the opposite row
2. NS + outrigger (5 baselines) - adds the outrigger
3. All unique pairs (36 baselines) - all C(9,2) combinations

Calibration modes:
A. Linear fit: φ(f) = 2πfτ + φ₀ (parametric, 2 params)
B. Per-freq phasor: exp(-1j × angle(V_fs.mean(time))) (non-parametric)

Frequency bands:
1. Clean band: 430-460 MHz (RFI-free)
2. Full band: all available channels (~375-469 MHz)

Output: Two 2×3 comparison plots (one per band), images normalized per baseline.
"""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities, POST_JAN27, DEFAULT_RFI_MASK,
    fringe_stop_single_baseline, fit_delay_phase, apply_delay_correction,
    compute_per_freq_phasor, apply_per_freq_phasor,
    coherence_metric, SUN, get_sun_altaz,
)
from casm_imaging.imaging import make_altaz_image_real_fast
from casm_imaging.utils.coordinates import unix_to_astropy_time


# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_TIME_START = "2026-01-31T11:30"
DATA_TIME_END = "2026-01-31T12:30"
DATA_TIME_TZ = "America/Los_Angeles"

FRINGE_STOP_SIGN = -1
ANG_MAX_DEG = 15.0
NPIX = 101
COLORBAR_MODE = 'global_best'

# Two frequency bands
BAND_CLEAN = {'name': '430-460 MHz', 'fmin': 430.0, 'fmax': 460.0, 'tag': 'clean'}
BAND_FULL = {'name': 'Full band', 'fmin': None, 'fmax': None, 'tag': 'fullband'}


# ============================================================================
# ANTENNA & BASELINE HELPERS
# ============================================================================

def load_antenna_positions(layout_path=None):
    df = pd.read_csv(site_path("imaging_layout", override=layout_path))
    inputs = set(map(int, site_value("imaging_inputs").split(",")))
    positions = {}
    for _, row in df.iterrows():
        snap, adc = int(row['snap']), int(row['adc'])
        if int(row["feng_idx"]) in inputs:
            feng_idx = int(row['feng_idx'])
            positions[feng_idx] = {
                'snap': snap, 'adc': adc,
                'x': float(row['x']), 'y': float(row['y']), 'z': float(row['z']),
            }
    return positions


def get_feng_idx(snap, adc, positions):
    for feng_idx, info in positions.items():
        if info['snap'] == snap and info['adc'] == adc:
            return feng_idx
    raise ValueError(f"SNAP {snap} ADC {adc} not found")


def fmt_label(feng_a, feng_b, positions):
    a, b = positions[feng_a], positions[feng_b]
    return f"S{a['snap']}A{a['adc']}->S{b['snap']}A{b['adc']}"


def baseline_enu(feng_a, feng_b, positions):
    pa = np.array([positions[feng_a]['x'], positions[feng_a]['y'], positions[feng_a]['z']])
    pb = np.array([positions[feng_b]['x'], positions[feng_b]['y'], positions[feng_b]['z']])
    return pb - pa


def make_baseline_dict(ref, target, positions):
    return {
        'ref_feng_idx': ref, 'target_feng_idx': target,
        'baseline_enu': baseline_enu(ref, target, positions),
        'label': fmt_label(ref, target, positions),
    }


def get_ns_baselines(positions):
    ref = int(site_value("imaging_ref"))
    targets = map(int, site_value("imaging_ns").split(","))
    return [make_baseline_dict(ref, target, positions) for target in targets]


def get_ns_outrigger_baselines(positions):
    bls = get_ns_baselines(positions)
    ref = int(site_value("imaging_ref"))
    bls.append(make_baseline_dict(ref, int(site_value("imaging_outrigger")), positions))
    return bls


def get_all_unique_baselines(positions):
    feng_indices = sorted(positions.keys())
    return [make_baseline_dict(a, b, positions)
            for a, b in combinations(feng_indices, 2)]


# ============================================================================
# DATA LOADING
# ============================================================================

def load_all_baselines_data(baselines):
    all_pairs = {(bl['ref_feng_idx'], bl['target_feng_idx']) for bl in baselines}
    ref_to_targets = {}
    for ref, target in all_pairs:
        ref_to_targets.setdefault(ref, []).append(target)

    baseline_vis = {}
    freq_mhz = freq_hz = times_unix = None

    for ref, targets in ref_to_targets.items():
        print(f"  Reading ref={ref} -> targets={targets}")
        data = read_visibilities(
            base_path=POST_JAN27.base_path,
            base_str="2026-01-27-20:38:33",
            fmt=POST_JAN27,
            time_start=DATA_TIME_START, time_end=DATA_TIME_END,
            time_tz=DATA_TIME_TZ,
            ref=ref, targets=targets, verbose=False,
        )
        if freq_mhz is None:
            freq_mhz = data['freq_mhz']
            freq_hz = data['freq_hz']
            times_unix = data['time_unix']
        for i, target in enumerate(targets):
            baseline_vis[(ref, target)] = data['vis'][:, :, i]

    print(f"  Loaded: {len(times_unix)} time samples, {len(freq_mhz)} channels")
    print(f"  Freq: {freq_mhz[0]:.1f} - {freq_mhz[-1]:.1f} MHz")
    return {'freq_mhz': freq_mhz, 'freq_hz': freq_hz, 'times_unix': times_unix,
            'baseline_vis': baseline_vis}


def get_baseline_vis(ref, target, data_cache):
    key = (ref, target)
    if key in data_cache['baseline_vis']:
        return data_cache['baseline_vis'][key]
    key_conj = (target, ref)
    if key_conj in data_cache['baseline_vis']:
        return np.conj(data_cache['baseline_vis'][key_conj])
    raise KeyError(f"Baseline ({ref}, {target}) not in cache")


# ============================================================================
# CALIBRATION
# ============================================================================

def calibrate_baselines(baselines, data_cache):
    freq_hz = data_cache['freq_hz']
    freq_mhz = data_cache['freq_mhz']
    times_unix = data_cache['times_unix']
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)

    n_time, n_freq, n_bl = len(times_unix), len(freq_hz), len(baselines)

    vis_cal_linear = np.zeros((n_time, n_freq, n_bl), dtype=complex)
    vis_cal_phasor = np.zeros((n_time, n_freq, n_bl), dtype=complex)
    results_linear, results_phasor = [], []
    baselines_enu_arr = np.zeros((n_bl, 3))

    for i, bl in enumerate(baselines):
        label = bl['label']
        bl_enu = bl['baseline_enu']
        baselines_enu_arr[i] = bl_enu

        vis = get_baseline_vis(bl['ref_feng_idx'], bl['target_feng_idx'], data_cache)

        # Fringe-stop (shared)
        vis_fs = fringe_stop_single_baseline(
            vis, freq_hz, times_unix, bl_enu,
            source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
        )

        coh_raw = np.nanmean(coherence_metric(vis, freq_mask))
        coh_fs = np.nanmean(coherence_metric(vis_fs, freq_mask))

        # Linear fit
        vis_fs_avg = np.nanmean(vis_fs, axis=0)
        delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz, freq_mask)
        vis_cal_lin = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset_rad, apply_phase_offset=True)
        coh_cal_lin = np.nanmean(coherence_metric(vis_cal_lin, freq_mask))
        vis_cal_linear[:, :, i] = vis_cal_lin

        results_linear.append({
            'label': label, 'delay_ns': delay_s * 1e9,
            'phase_offset_deg': np.rad2deg(phase_offset_rad),
            'coh_raw': coh_raw, 'coh_fs': coh_fs, 'coh_cal': coh_cal_lin,
        })

        # Per-freq phasor
        phasor = compute_per_freq_phasor(vis_fs)
        vis_cal_ph = apply_per_freq_phasor(vis_fs, phasor)
        coh_cal_ph = np.nanmean(coherence_metric(vis_cal_ph, freq_mask))
        vis_cal_phasor[:, :, i] = vis_cal_ph

        results_phasor.append({
            'label': label,
            'coh_raw': coh_raw, 'coh_fs': coh_fs, 'coh_cal': coh_cal_ph,
        })

        print(f"  [{i+1}/{n_bl}] {label}: "
              f"coh_raw={coh_raw:.3f}, coh_fs={coh_fs:.3f}, "
              f"linear={coh_cal_lin:.3f}, phasor={coh_cal_ph:.3f}")

    return {
        'linear': {'vis_cal': vis_cal_linear, 'results': results_linear},
        'phasor': {'vis_cal': vis_cal_phasor, 'results': results_phasor},
        'baselines_enu': baselines_enu_arr,
    }


# ============================================================================
# IMAGING
# ============================================================================

def make_image(vis_cal, freq_hz, freq_mhz, baselines_enu, times_unix, band):
    """Generate beamformer image, normalized per baseline."""
    # Select frequency band
    if band['fmin'] is not None and band['fmax'] is not None:
        imaging_mask = (freq_mhz >= band['fmin']) & (freq_mhz <= band['fmax'])
    else:
        # Full band: use all channels
        imaging_mask = np.ones(len(freq_mhz), dtype=bool)

    # Select time window (Sun > 20 deg)
    times = unix_to_astropy_time(times_unix)
    sun_alt_deg, sun_az_deg = get_sun_altaz(times)
    time_mask = sun_alt_deg > 20.0
    if np.sum(time_mask) == 0:
        time_mask = np.ones(len(times_unix), dtype=bool)

    vis_img = vis_cal[time_mask][:, imaging_mask, :]
    freq_img = freq_hz[imaging_mask]
    sun_alt_rad = np.deg2rad(sun_alt_deg[time_mask])
    sun_az_rad = np.deg2rad(sun_az_deg[time_mask])

    n_bl = baselines_enu.shape[0]

    image, daz_deg, dalt_deg = make_altaz_image_real_fast(
        vis=vis_img, freq_hz=freq_img, baselines_enu=baselines_enu,
        target_alt_rad=sun_alt_rad, target_az_rad=sun_az_rad,
        ang_max_deg=ANG_MAX_DEG, npix=NPIX, fs_sign=FRINGE_STOP_SIGN,
        include_conjugates=False, verbose=False,
    )

    return image, daz_deg, dalt_deg


def make_dual_mode_image(vis_cal, freq_hz, freq_mhz, baselines_enu, times_unix, band):
    """Generate beamformer images in both real and amplitude modes."""
    from casm_imaging.utils.constants import C_LIGHT
    from casm_imaging.utils.coordinates import altaz_to_enu

    # Select frequency band
    if band['fmin'] is not None and band['fmax'] is not None:
        imaging_mask = (freq_mhz >= band['fmin']) & (freq_mhz <= band['fmax'])
    else:
        imaging_mask = np.ones(len(freq_mhz), dtype=bool)

    # Select time window (Sun > 20 deg)
    times = unix_to_astropy_time(times_unix)
    sun_alt_deg, sun_az_deg = get_sun_altaz(times)
    time_mask = sun_alt_deg > 20.0
    if np.sum(time_mask) == 0:
        time_mask = np.ones(len(times_unix), dtype=bool)

    vis_img = vis_cal[time_mask][:, imaging_mask, :]
    freq_img = freq_hz[imaging_mask]
    sun_alt_rad = np.deg2rad(sun_alt_deg[time_mask])
    sun_az_rad = np.deg2rad(sun_az_deg[time_mask])

    n_time, n_freq, n_baseline = vis_img.shape
    npix = NPIX

    # Pixel grid
    ang_max_rad = np.deg2rad(ANG_MAX_DEG)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    image_real = np.zeros((npix, npix), dtype=np.float64)
    image_abs = np.zeros((npix, npix), dtype=np.float64)

    # Wavenumber
    k = 2 * np.pi * freq_img / C_LIGHT

    # Mean target direction (where data is fringe-stopped)
    mean_alt = np.mean(sun_alt_rad)
    mean_az = np.mean(sun_az_rad)
    sE_target, sN_target, sU_target = altaz_to_enu(mean_alt, mean_az)

    # Time-average visibility
    vis_mean = np.nanmean(vis_img, axis=0)  # (n_freq, n_baseline)

    baselines_expanded = baselines_enu  # no conjugates

    for pix_idx in range(npix * npix):
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        alt_pix = mean_alt + dalt_rad[i_alt]
        az_pix = mean_az + daz_rad[i_az]

        sE_pix, sN_pix, sU_pix = altaz_to_enu(alt_pix, az_pix)

        dsE = sE_pix - sE_target
        dsN = sN_pix - sN_target
        dsU = sU_pix - sU_target

        b_dot_ds = (baselines_expanded[:, 0] * dsE +
                    baselines_expanded[:, 1] * dsN +
                    baselines_expanded[:, 2] * dsU)

        delta_phase = k[:, None] * b_dot_ds[None, :]
        phasor = np.exp(FRINGE_STOP_SIGN * 1j * delta_phase)

        acc = np.nansum(vis_mean * phasor)

        image_real[i_alt, i_az] = np.real(acc) / n_freq
        image_abs[i_alt, i_az] = np.abs(acc) / n_freq

    return image_real, image_abs, daz_deg, dalt_deg


# ============================================================================
# COLORBAR LIMITS HELPER
# ============================================================================

def _compute_colorbar_limits_6panel(images_dict, cal_modes, config_names,
                                     colorbar_mode, n_bl_per_config, vmin_override):
    """Compute vmin/vmax for each panel based on colorbar_mode.

    Returns
    -------
    limits : dict
        {(mode, config): (vmin, vmax)} for each panel.
    cbar_extra : str
        Extra text to append to colorbar label (e.g. ' per Baseline').
    """
    all_imgs = {}
    for mode in cal_modes:
        for cn in config_names:
            img = images_dict.get((mode, cn))
            if img is not None:
                all_imgs[(mode, cn)] = img

    if not all_imgs:
        return {}, ''

    cbar_extra = ''

    if colorbar_mode == 'per_baseline_norm':
        normed = {}
        for (mode, cn), img in all_imgs.items():
            n_bl = (n_bl_per_config or {}).get(cn, 1)
            normed[(mode, cn)] = img / max(n_bl, 1)
        global_vmin = min(np.nanmin(v) for v in normed.values())
        global_vmax = max(np.nanmax(v) for v in normed.values())
        if vmin_override is not None:
            global_vmin = vmin_override
        limits = {k: (global_vmin, global_vmax) for k in normed}
        cbar_extra = ' per Baseline'
        return limits, cbar_extra

    if colorbar_mode == 'global_best':
        ref_key = ('phasor', 'all_baselines')
        if ref_key in all_imgs:
            ref_img = all_imgs[ref_key]
        else:
            ref_key = max(all_imgs, key=lambda k: np.nanmax(all_imgs[k]))
            ref_img = all_imgs[ref_key]
        global_vmin = np.nanmin(ref_img)
        global_vmax = np.nanmax(ref_img)
        if vmin_override is not None:
            global_vmin = vmin_override
        limits = {k: (global_vmin, global_vmax) for k in all_imgs}
        return limits, cbar_extra

    if colorbar_mode == 'per_row':
        limits = {}
        for mode in cal_modes:
            row_imgs = [all_imgs[(mode, cn)] for cn in config_names if (mode, cn) in all_imgs]
            if not row_imgs:
                continue
            row_vmin = min(np.nanmin(img) for img in row_imgs)
            row_vmax = max(np.nanmax(img) for img in row_imgs)
            if vmin_override is not None:
                row_vmin = vmin_override
            for cn in config_names:
                if (mode, cn) in all_imgs:
                    limits[(mode, cn)] = (row_vmin, row_vmax)
        return limits, cbar_extra

    if colorbar_mode == 'per_panel':
        limits = {}
        for k, img in all_imgs.items():
            panel_vmin = np.nanmin(img)
            panel_vmax = np.nanmax(img)
            if vmin_override is not None:
                panel_vmin = vmin_override
            limits[k] = (panel_vmin, panel_vmax)
        return limits, cbar_extra

    # Fallback: global across all panels
    global_vmin = min(np.nanmin(v) for v in all_imgs.values())
    global_vmax = max(np.nanmax(v) for v in all_imgs.values())
    if vmin_override is not None:
        global_vmin = vmin_override
    limits = {k: (global_vmin, global_vmax) for k in all_imgs}
    return limits, cbar_extra


# ============================================================================
# 2×3 COMPARISON PLOT
# ============================================================================

def plot_6panel_comparison(images_dict, daz_deg, dalt_deg, output_path, band_name,
                           cbar_label='Beam Response (Real Part)',
                           vmin_override=None,
                           colorbar_mode='global_best',
                           n_bl_per_config=None):
    """Plot 2×3 comparison: rows=cal mode, cols=baseline config.

    Parameters
    ----------
    vmin_override : float or None
        If set, use this value instead of auto-computed vmin for the colorscale.
    colorbar_mode : str
        One of 'global_best', 'per_row', 'per_panel', 'per_baseline_norm'.
    n_bl_per_config : dict or None
        {config_name: n_baselines} for per_baseline_norm mode.
    """
    from matplotlib.gridspec import GridSpec

    cal_modes = ['linear', 'phasor']
    cal_labels = ['Linear Fit (delay + φ₀)', 'Per-Freq Phasor']
    config_names = ['ns_only', 'ns_outrigger', 'all_baselines']
    config_labels = ['NS Only', 'NS + Outrigger', 'All Pairs']
    n_rows, n_cols = len(cal_modes), len(config_names)

    # Compute colorbar limits
    limits, cbar_extra = _compute_colorbar_limits_6panel(
        images_dict, cal_modes, config_names,
        colorbar_mode, n_bl_per_config, vmin_override,
    )
    if cbar_extra:
        cbar_label = cbar_label + cbar_extra

    # Determine if we need a global or per-row/per-panel colorbar
    unique_limits = set(limits.values())
    need_global_cbar = len(unique_limits) == 1

    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    if need_global_cbar or colorbar_mode == 'global_best':
        # Single global colorbar
        fig = plt.figure(figsize=(18, 11))
        gs = GridSpec(n_rows, n_cols + 1, width_ratios=[1]*n_cols + [0.03],
                      wspace=0.25, hspace=0.35, figure=fig)
        axes = [[fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_rows)]
        cax = fig.add_subplot(gs[:, n_cols])

        im = None
        for row, (mode, mode_label) in enumerate(zip(cal_modes, cal_labels)):
            for col, (config, config_label) in enumerate(zip(config_names, config_labels)):
                ax = axes[row][col]
                img = images_dict[(mode, config)]
                vmin_panel, vmax_panel = limits.get((mode, config), (None, None))

                im = ax.imshow(
                    img, origin='lower', extent=extent, aspect='equal',
                    cmap='afmhot', vmin=vmin_panel, vmax=vmax_panel,
                )

                peak_idx = np.unravel_index(np.nanargmax(img), img.shape)
                peak_alt = dalt_deg[peak_idx[0]]
                peak_az = daz_deg[peak_idx[1]]
                ax.plot(peak_az, peak_alt, 'k+', markersize=10, markeredgewidth=1.5)

                n_bl = images_dict.get(('n_bl', config), '?')
                ax.set_title(
                    f"{config_label} ({n_bl} bl)\n"
                    f"Peak: ({peak_az:.1f}°, {peak_alt:.1f}°)",
                    fontsize=10)

                ax.set_xlabel('ΔAzimuth (°)', fontsize=9)
                if col == 0:
                    ax.set_ylabel(f'{mode_label}\nΔAltitude (°)', fontsize=9)
                else:
                    ax.set_ylabel('ΔAltitude (°)', fontsize=9)

        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(cbar_label, fontsize=11)

    elif colorbar_mode == 'per_row':
        fig = plt.figure(figsize=(18, 11))
        gs_outer = GridSpec(n_rows, 1, hspace=0.4, figure=fig)

        for row, (mode, mode_label) in enumerate(zip(cal_modes, cal_labels)):
            gs_row = gs_outer[row].subgridspec(1, n_cols + 1,
                                                width_ratios=[1]*n_cols + [0.03],
                                                wspace=0.25)
            im_row = None
            for col, (config, config_label) in enumerate(zip(config_names, config_labels)):
                ax = fig.add_subplot(gs_row[0, col])
                img = images_dict[(mode, config)]
                vmin_panel, vmax_panel = limits.get((mode, config), (None, None))

                im_row = ax.imshow(
                    img, origin='lower', extent=extent, aspect='equal',
                    cmap='afmhot', vmin=vmin_panel, vmax=vmax_panel,
                )

                peak_idx = np.unravel_index(np.nanargmax(img), img.shape)
                peak_alt = dalt_deg[peak_idx[0]]
                peak_az = daz_deg[peak_idx[1]]
                ax.plot(peak_az, peak_alt, 'k+', markersize=10, markeredgewidth=1.5)

                n_bl = images_dict.get(('n_bl', config), '?')
                ax.set_title(
                    f"{config_label} ({n_bl} bl)\n"
                    f"Peak: ({peak_az:.1f}°, {peak_alt:.1f}°)",
                    fontsize=10)

                ax.set_xlabel('ΔAzimuth (°)', fontsize=9)
                if col == 0:
                    ax.set_ylabel(f'{mode_label}\nΔAltitude (°)', fontsize=9)
                else:
                    ax.set_ylabel('ΔAltitude (°)', fontsize=9)

            cax_row = fig.add_subplot(gs_row[0, n_cols])
            cbar = fig.colorbar(im_row, cax=cax_row)
            cbar.set_label(cbar_label, fontsize=10)

    else:
        # per_panel: each panel gets its own colorbar
        fig = plt.figure(figsize=(20, 11))
        gs_outer = GridSpec(n_rows, n_cols, wspace=0.35, hspace=0.4, figure=fig)

        for row, (mode, mode_label) in enumerate(zip(cal_modes, cal_labels)):
            for col, (config, config_label) in enumerate(zip(config_names, config_labels)):
                gs_cell = gs_outer[row, col].subgridspec(1, 2, width_ratios=[1, 0.04], wspace=0.05)
                ax = fig.add_subplot(gs_cell[0, 0])
                cax_panel = fig.add_subplot(gs_cell[0, 1])

                img = images_dict[(mode, config)]
                vmin_panel, vmax_panel = limits.get((mode, config), (None, None))

                im = ax.imshow(
                    img, origin='lower', extent=extent, aspect='equal',
                    cmap='afmhot', vmin=vmin_panel, vmax=vmax_panel,
                )

                peak_idx = np.unravel_index(np.nanargmax(img), img.shape)
                peak_alt = dalt_deg[peak_idx[0]]
                peak_az = daz_deg[peak_idx[1]]
                ax.plot(peak_az, peak_alt, 'k+', markersize=10, markeredgewidth=1.5)

                n_bl = images_dict.get(('n_bl', config), '?')
                ax.set_title(
                    f"{config_label} ({n_bl} bl)\n"
                    f"Peak: ({peak_az:.1f}°, {peak_alt:.1f}°)",
                    fontsize=10)

                ax.set_xlabel('ΔAzimuth (°)', fontsize=9)
                if col == 0:
                    ax.set_ylabel(f'{mode_label}\nΔAltitude (°)', fontsize=9)
                else:
                    ax.set_ylabel('ΔAltitude (°)', fontsize=9)

                cbar = fig.colorbar(im, cax=cax_panel)
                cbar.set_label(cbar_label, fontsize=8)

    fig.suptitle(
        f'Sun Image: Linear Fit vs Per-Freq Phasor Calibration\n'
        f'Data: {DATA_TIME_START} to {DATA_TIME_END} PT | {band_name}',
        fontsize=13, fontweight='bold',
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    output_dir = site_path("imaging_dir") / "sun_image_comparison"
    layout_path = site_path("imaging_layout")
    print("=" * 80)
    print("SUN IMAGE COMPARISON: Linear Fit vs Per-Freq Phasor")
    print("=" * 80)
    print(f"  Data: {DATA_TIME_START} to {DATA_TIME_END} ({DATA_TIME_TZ})")
    print(f"  Output: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load antenna positions
    print("\n--- Loading antenna positions ---")
    positions = load_antenna_positions(layout_path)
    print(f"  {len(positions)} functional antennas")

    baselines_ns = get_ns_baselines(positions)
    baselines_ns_out = get_ns_outrigger_baselines(positions)
    baselines_all = get_all_unique_baselines(positions)

    configs = {
        'ns_only': baselines_ns,
        'ns_outrigger': baselines_ns_out,
        'all_baselines': baselines_all,
    }

    n_bl_per_config = {cn: len(bls) for cn, bls in configs.items()}

    print(f"  NS only: {len(baselines_ns)} bl")
    print(f"  NS + outrigger: {len(baselines_ns_out)} bl")
    print(f"  All pairs: {len(baselines_all)} bl")

    # Load data
    print("\n--- Loading visibility data ---")
    data_cache = load_all_baselines_data(baselines_all)
    freq_hz = data_cache['freq_hz']
    freq_mhz = data_cache['freq_mhz']
    times_unix = data_cache['times_unix']

    times = unix_to_astropy_time(times_unix)
    sun_alt_deg, sun_az_deg = get_sun_altaz(times)
    print(f"  Sun altitude: {sun_alt_deg.min():.1f} to {sun_alt_deg.max():.1f} deg")

    # Calibrate each configuration (done once, reused for both bands)
    cal_data = {}
    all_cal_results = []

    for config_name, baselines in configs.items():
        print(f"\n{'='*60}")
        print(f"Config: {config_name} ({len(baselines)} baselines)")
        print(f"{'='*60}")

        cal = calibrate_baselines(baselines, data_cache)
        cal_data[config_name] = cal

        for r_lin, r_ph in zip(cal['linear']['results'], cal['phasor']['results']):
            all_cal_results.append({
                'config': config_name,
                'baseline': r_lin['label'],
                'coh_raw': r_lin['coh_raw'], 'coh_fs': r_lin['coh_fs'],
                'coh_linear': r_lin['coh_cal'], 'coh_phasor': r_ph['coh_cal'],
                'delay_ns': r_lin['delay_ns'],
                'phase_offset_deg': r_lin['phase_offset_deg'],
            })

    # Generate images for both frequency bands
    bands = [BAND_CLEAN, BAND_FULL]

    # Store all images for NPZ saving: key -> image array
    all_images = {}

    for band in bands:
        print(f"\n{'='*60}")
        print(f"Imaging: {band['name']}")
        print(f"{'='*60}")

        images_real = {}
        images_abs = {}

        for config_name, baselines in configs.items():
            cal = cal_data[config_name]
            images_real[('n_bl', config_name)] = len(baselines)
            images_abs[('n_bl', config_name)] = len(baselines)

            for mode in ['linear', 'phasor']:
                print(f"  {config_name} / {mode}...", end=' ')
                img_real, img_abs, daz_deg, dalt_deg = make_dual_mode_image(
                    cal[mode]['vis_cal'], freq_hz, freq_mhz,
                    cal['baselines_enu'], times_unix, band,
                )
                images_real[(mode, config_name)] = img_real
                images_abs[(mode, config_name)] = img_abs

                # Store for NPZ
                tag = band['tag']
                all_images[f'image_{mode}_{config_name}_{tag}_real'] = img_real
                all_images[f'image_{mode}_{config_name}_{tag}_abs'] = img_abs

                peak_idx_real = np.unravel_index(np.nanargmax(img_real), img_real.shape)
                peak_idx_abs = np.unravel_index(np.nanargmax(img_abs), img_abs.shape)
                print(f"real peak=({daz_deg[peak_idx_real[1]]:+.1f}°, {dalt_deg[peak_idx_real[0]]:+.1f}°)  "
                      f"abs peak=({daz_deg[peak_idx_abs[1]]:+.1f}°, {dalt_deg[peak_idx_abs[0]]:+.1f}°)")

        tag = band['tag']

        # Plot 1: Real mode, raw
        plot_6panel_comparison(
            images_real, daz_deg, dalt_deg,
            output_dir / f'sun_comparison_{tag}_real.png',
            band['name'],
            cbar_label='Beam Response (Real Part)',
            colorbar_mode=COLORBAR_MODE,
            n_bl_per_config=n_bl_per_config,
        )

        # Plot 2: Real mode, normalized per baseline
        images_real_norm = dict(images_real)
        for mode in ['linear', 'phasor']:
            for config_name in configs:
                n_bl = images_real[('n_bl', config_name)]
                images_real_norm[(mode, config_name)] = images_real[(mode, config_name)] / n_bl

        plot_6panel_comparison(
            images_real_norm, daz_deg, dalt_deg,
            output_dir / f'sun_comparison_{tag}_real_normalized.png',
            band['name'],
            cbar_label='Beam Response per Baseline (Real Part)',
            colorbar_mode=COLORBAR_MODE,
            n_bl_per_config=n_bl_per_config,
        )

        # Plot 3: Abs mode, raw
        plot_6panel_comparison(
            images_abs, daz_deg, dalt_deg,
            output_dir / f'sun_comparison_{tag}_abs.png',
            band['name'],
            cbar_label='Beam Response (Amplitude)',
            vmin_override=0,
            colorbar_mode=COLORBAR_MODE,
            n_bl_per_config=n_bl_per_config,
        )

        # Plot 4: Abs mode, normalized per baseline
        images_abs_norm = dict(images_abs)
        for mode in ['linear', 'phasor']:
            for config_name in configs:
                n_bl = images_abs[('n_bl', config_name)]
                images_abs_norm[(mode, config_name)] = images_abs[(mode, config_name)] / n_bl

        plot_6panel_comparison(
            images_abs_norm, daz_deg, dalt_deg,
            output_dir / f'sun_comparison_{tag}_abs_normalized.png',
            band['name'],
            cbar_label='Beam Response per Baseline (Amplitude)',
            vmin_override=0,
            colorbar_mode=COLORBAR_MODE,
            n_bl_per_config=n_bl_per_config,
        )

    # Save calibration summary
    summary_df = pd.DataFrame(all_cal_results)
    summary_df.to_csv(output_dir / 'calibration_summary.csv', index=False)
    print(f"\nSaved: {output_dir / 'calibration_summary.csv'}")

    # Save results
    save_dict = {
        'daz_deg': daz_deg, 'dalt_deg': dalt_deg,
        'times_unix': times_unix,
        'sun_alt_deg': sun_alt_deg, 'sun_az_deg': sun_az_deg,
    }
    save_dict.update(all_images)

    np.savez(output_dir / 'results.npz', **save_dict)
    print(f"Saved: {output_dir / 'results.npz'}")

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
