#!/usr/bin/env python3
"""
Voltage vs Visibility Beamforming Comparison.

Proves the mathematical identity:
    P_voltage(l,m) = auto_floor + 2 × vis_image(l,m)

Where:
    P_voltage = |Σ_i w_i × E_i|² (time-averaged power beam)
    auto_floor = Σ_i <V_ii>_freq (constant across all pixels)
    vis_image = Σ_{i<j} Re(V_ij × phasor_ij) / n_freq

Uses DADA voltage data from Jan 4, 2026 and computes both voltage-domain
and visibility-domain beamformer images, comparing them.

Output:
    images/voltage_vs_visibility/
      voltage_vs_visibility_comparison.png
      adc_sanity_check.png
      results.npz
"""

import sys
from functools import cache
from importlib import import_module
from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from casm_imaging.utils.constants import C_LIGHT, OVRO
from casm_imaging.utils.coordinates import (
    altaz_to_enu, get_sun_altaz, get_earth_location, unix_to_astropy_time,
)
from casm_io.site import site_path, site_value
from casm_imaging import (
    load_antenna_layout, DEFAULT_RFI_MASK, fringe_stop_single_baseline,
    fit_delay_phase, apply_delay_correction, coherence_metric, SUN,
    compute_per_freq_phasor, apply_per_freq_phasor,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

OUTPUT_DIR = Path("images/voltage_vs_visibility")

FRINGE_STOP_SIGN = -1
ANG_MAX_DEG = 15.0
NPIX = 101

# RFI mask: 430-462 MHz clean band
FREQ_MIN_MHZ = 430.0
FREQ_MAX_MHZ = 462.0


@cache
def antenna_map():
    layout = load_antenna_layout(site_path("imaging_layout"))
    inputs = map(int, site_value("imaging_inputs").split(","))
    # The outrigger was offline for this observation.
    outrigger = int(site_value("imaging_outrigger"))
    selected = {}
    for idx in inputs:
        if idx == outrigger:
            continue
        ant = layout.get_antenna_by_feng_idx(idx)
        if ant is None:
            raise ValueError(f"Input {idx} missing from imaging_layout")
        selected[f"S{ant.snap}A{ant.adc}"] = ant
    return selected


# ============================================================================
# STEP 0: ADC SANITY CHECK
# ============================================================================

def adc_sanity_check(voltages, header):
    """Check mean power for all ADC inputs on the selected boards."""
    print("\n" + "=" * 70)
    print("STEP 0: ADC SANITY CHECK")
    print("=" * 70)

    results = []
    snaps = sorted(voltages)
    for snap_id in snaps:
        v = voltages[snap_id]  # (n_time, n_chan, 12)
        for adc in range(12):
            power = np.mean(np.abs(v[:, :, adc]) ** 2)
            name = f"S{snap_id}A{adc}"
            status = "SELECTED" if name in antenna_map() else ("OK" if power > 0.1 else "LOW")
            results.append({
                'snap': snap_id, 'adc': adc, 'power': power,
                'name': name, 'status': status,
            })

    print(f"\n{'SNAP':>4} {'ADC':>4} {'Name':>8} {'Mean Power':>12} {'Status':>10}")
    print("-" * 45)
    for r in results:
        marker = " <<" if r['status'] == "SELECTED" else ""
        print(f"{r['snap']:>4} {r['adc']:>4} {r['name']:>8} {r['power']:>12.4f} {r['status']:>10}{marker}")

    # Plot bar chart
    fig, axes = plt.subplots(1, len(snaps), figsize=(14, 5))
    axes = np.atleast_1d(axes)
    for ax_idx, snap_id in enumerate(snaps):
        snap_results = [r for r in results if r['snap'] == snap_id]
        adcs = [r['adc'] for r in snap_results]
        powers = [r['power'] for r in snap_results]
        colors = ['#2196F3' if r['status'] == 'SELECTED' else '#BDBDBD' for r in snap_results]

        bars = axes[ax_idx].bar(adcs, powers, color=colors, edgecolor='black', linewidth=0.5)
        axes[ax_idx].set_xlabel('ADC Input', fontsize=11)
        axes[ax_idx].set_ylabel('Mean Power', fontsize=11)
        axes[ax_idx].set_title(f'SNAP {snap_id}', fontsize=12, fontweight='bold')
        axes[ax_idx].set_xticks(range(12))

        # Label selected antennas
        for r in snap_results:
            if r['status'] == 'SELECTED':
                axes[ax_idx].text(r['adc'], r['power'] * 1.05, r['name'],
                                  ha='center', va='bottom', fontsize=7, fontweight='bold')

    fig.suptitle('ADC Mean Power Check (Blue = Selected Antennas)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'adc_sanity_check.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {output_path}")

    selected_powers = [r['power'] for r in results if r['status'] == 'SELECTED']
    min_power = min(selected_powers)
    print(f"\nSelected antenna power range: {min(selected_powers):.4f} - {max(selected_powers):.4f}")
    assert min_power > 0.1, f"Selected antenna has low power: {min_power:.4f}"
    print("All selected antennas have reasonable signal.")

    return results


# ============================================================================
# STEP 1: READ AND PREPARE VOLTAGE DATA
# ============================================================================

def read_and_prepare_voltages():
    """Read DADA file, extract selected antennas, reverse frequency axis."""
    print("\n" + "=" * 70)
    print("STEP 1: READ VOLTAGE DATA")
    print("=" * 70)

    # The original single-file reader is also named casm_io. Keep it separate
    # from the installed package that provides site configuration.
    analysis_dir = site_path("voltage_analysis_dir").resolve()
    sys.path.insert(0, str(analysis_dir.parent))
    try:
        reader = import_module(f"{analysis_dir.name}.casm_io")
    finally:
        sys.path.pop(0)

    dada_file = site_path("comparison_dada")
    snaps = sorted({ant.snap for ant in antenna_map().values()})
    voltages, header = reader.read_dada_data(str(dada_file), n_time=65536, snaps=snaps)

    # The DADA header gives the frequency axis in descending order.
    # get_frequency_axis returns ascending order (low to high)
    freq_mhz = reader.get_frequency_axis(header)
    print(f"  Frequency axis from header: {freq_mhz[0]:.2f} - {freq_mhz[-1]:.2f} MHz")

    # Check if descending and reverse if needed
    if freq_mhz[0] > freq_mhz[-1]:
        print("  Frequency is DESCENDING. Reversing to ascending")
        freq_mhz = freq_mhz[::-1]
        for snap_id in voltages:
            voltages[snap_id] = voltages[snap_id][:, ::-1, :]
    else:
        print("  Frequency is already ASCENDING")

    print(f"  Final freq range: {freq_mhz[0]:.2f} - {freq_mhz[-1]:.2f} MHz")

    freq_hz = freq_mhz * 1e6

    # ADC sanity check (before extracting specific antennas)
    adc_results = adc_sanity_check(voltages, header)

    # Extract selected antennas into a single array: (n_time, n_freq, n_ant)
    n_time = voltages[snaps[0]].shape[0]
    n_freq = len(freq_mhz)

    n_ant = len(antenna_map())
    print(f"\n  Extracting {n_ant} antennas...")
    E = np.zeros((n_time, n_freq, n_ant), dtype=np.complex64)
    for i, (name, ant) in enumerate(antenna_map().items()):
        snap_id, adc = ant.snap, ant.adc
        E[:, :, i] = voltages[snap_id][:, :, adc]
        print(f"    {name}: SNAP {snap_id} ADC {adc} -> antenna index {i}")

    # Free raw voltage data
    del voltages

    # Parse UTC_START for observation time
    utc_start_str = header.get('UTC_START', '2026-01-04-23:30:27')
    tsamp_us = float(header.get('TSAMP', 32.768))
    print(f"  UTC_START: {utc_start_str}")
    print(f"  TSAMP: {tsamp_us} us")
    print(f"  Total duration: {n_time * tsamp_us * 1e-6:.3f} s")

    return E, freq_mhz, freq_hz, header, adc_results


# ============================================================================
# STEP 2: COMPUTE VISIBILITY MATRIX (TIME-AVERAGED + TIME-RESOLVED)
# ============================================================================

def compute_visibility_matrices(E, freq_hz, header, n_time_bins=64):
    """
    Compute both time-averaged and time-resolved visibility matrices.

    Returns:
        V_avg: Time-averaged visibility matrix, shape (n_freq, n_ant, n_ant)
        V_time: Time-resolved visibility, shape (n_time_bins, n_freq, n_ant, n_ant)
        chunk_times_unix: Unix timestamps for each time bin center
    """
    print("\n" + "=" * 70)
    print("STEP 2: COMPUTE VISIBILITY MATRIX")
    print("=" * 70)

    n_time, n_freq, n_ant = E.shape
    chunk_size = n_time // n_time_bins
    print(f"  Voltage shape: ({n_time}, {n_freq}, {n_ant})")
    print(f"  Time bins: {n_time_bins} × {chunk_size} samples = {chunk_size * 32.768e-6 * 1e3:.1f} ms/bin")

    # Parse UTC_START for timestamps
    utc_start_str = header.get('UTC_START', '2026-01-04-23:30:27')
    parts = utc_start_str.split('-')
    utc_iso = f"{parts[0]}-{parts[1]}-{parts[2]}T{parts[3]}"
    from astropy.time import Time
    t0_astropy = Time(utc_iso, format='isot', scale='utc')
    tsamp_s = float(header.get('TSAMP', 32.768)) * 1e-6

    # Compute time-resolved visibilities
    V_time = np.zeros((n_time_bins, n_freq, n_ant, n_ant), dtype=np.complex128)

    for c in range(n_time_bins):
        t_start = c * chunk_size
        t_end = (c + 1) * chunk_size
        E_chunk = E[t_start:t_end].astype(np.complex128)
        V_time[c] = np.einsum('tfi,tfj->fij', E_chunk, np.conj(E_chunk)) / chunk_size

        if (c + 1) % 16 == 0 or c == n_time_bins - 1:
            print(f"    Bin {c+1}/{n_time_bins} done", end='\r')

    print()

    # Time-averaged V from time bins
    V_avg = np.mean(V_time, axis=0)
    print(f"  V_avg shape: {V_avg.shape}")
    print(f"  V_time shape: {V_time.shape}")

    # Timestamps for each bin center
    chunk_times_unix = np.array([
        t0_astropy.unix + (c + 0.5) * chunk_size * tsamp_s
        for c in range(n_time_bins)
    ])
    total_dur = (chunk_times_unix[-1] - chunk_times_unix[0])
    print(f"  Time span: {total_dur:.3f} s ({n_time_bins} bins)")

    # Check auto-correlations
    print("\n  Auto-correlation powers (mean over freq):")
    for i, name in enumerate(antenna_map()):
        auto_power = np.mean(np.real(V_avg[:, i, i]))
        print(f"    {name}: {auto_power:.4f}")

    return V_avg, V_time, chunk_times_unix


# ============================================================================
# STEP 3: SUN POSITION
# ============================================================================

def get_observation_sun_position(header):
    """Get Sun alt/az at observation time."""
    print("\n" + "=" * 70)
    print("STEP 3: SUN POSITION")
    print("=" * 70)

    utc_start_str = header.get('UTC_START', '2026-01-04-23:30:27')
    # Parse: "2026-01-04-23:30:27" -> ISO "2026-01-04T23:30:27"
    # The format uses dashes throughout: YYYY-MM-DD-HH:MM:SS
    # Split on '-' gives: ['2026', '01', '04', '23:30:27']
    parts = utc_start_str.split('-')
    utc_iso = f"{parts[0]}-{parts[1]}-{parts[2]}T{parts[3]}"

    from astropy.time import Time
    obs_time = Time(utc_iso, format='isot', scale='utc')
    print(f"  Observation time: {obs_time.iso}")

    sun_alt_deg, sun_az_deg = get_sun_altaz(obs_time)
    sun_alt_deg = float(sun_alt_deg)
    sun_az_deg = float(sun_az_deg)
    print(f"  Sun altitude: {sun_alt_deg:.2f} deg")
    print(f"  Sun azimuth: {sun_az_deg:.2f} deg")

    if sun_alt_deg < 0:
        print("  WARNING: Sun is below the horizon!")

    sun_alt_rad = np.deg2rad(sun_alt_deg)
    sun_az_rad = np.deg2rad(sun_az_deg)

    return sun_alt_rad, sun_az_rad, sun_alt_deg, sun_az_deg, obs_time


# ============================================================================
# STEP 4: VOLTAGE POWER BEAM IMAGE
# ============================================================================

def voltage_beam_image(V, freq_hz, freq_mask, positions, sun_alt_rad, sun_az_rad):
    """
    Compute voltage power beam image using the visibility matrix.

    P(pixel) = mean_f( w^H @ V(f) @ w )

    where w_i(f) = exp(+1j × 2π × f × pos_i · s_pixel / c)
    """
    print("\n" + "=" * 70)
    print("STEP 4: VOLTAGE POWER BEAM IMAGE")
    print("=" * 70)

    n_freq_total, n_ant, _ = V.shape
    V_masked = V[freq_mask]
    freq_masked = freq_hz[freq_mask]
    n_freq = len(freq_masked)
    print(f"  Using {n_freq} frequency channels (masked)")

    npix = NPIX
    ang_max_rad = np.deg2rad(ANG_MAX_DEG)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    image = np.zeros((npix, npix), dtype=np.float64)

    # Pre-compute positions array: (n_ant, 3)
    pos_arr = positions  # already (n_ant, 3)

    print(f"  Computing {npix}×{npix} voltage power beam...")

    for pix_idx in range(npix * npix):
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        # Pixel direction in Alt-Az
        alt_pix = sun_alt_rad + dalt_rad[i_alt]
        az_pix = sun_az_rad + daz_rad[i_az]

        # ENU unit vector for pixel
        sE, sN, sU = altaz_to_enu(alt_pix, az_pix)

        # pos · s_pixel for each antenna: (n_ant,)
        pos_dot_s = pos_arr[:, 0] * sE + pos_arr[:, 1] * sN + pos_arr[:, 2] * sU

        # Steering vector: w_i(f) = exp(+1j × 2π × f × pos_i·s / c)
        # Shape: (n_freq, n_ant)
        phase = 2 * np.pi * freq_masked[:, None] * pos_dot_s[None, :] / C_LIGHT
        w = np.exp(1j * phase)  # (n_freq, n_ant)

        # Power: P(f) = w^H @ V(f) @ w = Σ_{ij} conj(w_i) V_ij w_j
        # Using einsum: 'fi,fij,fj->f'
        P_f = np.einsum('fi,fij,fj->f', np.conj(w), V_masked, w)

        # Average over frequency. P should be real (V is Hermitian)
        image[i_alt, i_az] = np.real(np.mean(P_f))

        if (pix_idx + 1) % 2000 == 0:
            print(f"    Pixel {pix_idx+1}/{npix*npix}", end='\r')

    print(f"    Done. Image range: {image.min():.3e} to {image.max():.3e}")

    return image, daz_deg, dalt_deg


# ============================================================================
# STEP 5: AUTO-CORRELATION FLOOR
# ============================================================================

def compute_auto_floor(V, freq_mask):
    """Compute auto-correlation floor: Σ_i mean_f(V_ii)."""
    print("\n" + "=" * 70)
    print("STEP 5: AUTO-CORRELATION FLOOR")
    print("=" * 70)

    V_masked = V[freq_mask]
    n_ant = V_masked.shape[1]

    auto_floor = 0.0
    names = list(antenna_map())
    for i in range(n_ant):
        auto_power = np.real(np.mean(V_masked[:, i, i]))
        auto_floor += auto_power
        print(f"  {names[i]}: mean auto = {auto_power:.4f}")

    print(f"\n  Auto floor (sum): {auto_floor:.4f}")
    return auto_floor


# ============================================================================
# STEP 6: VISIBILITY BEAM IMAGE (UNCALIBRATED, DIRECT)
# ============================================================================

def visibility_beam_image_direct(V, freq_hz, freq_mask, positions, sun_alt_rad, sun_az_rad):
    """
    Compute visibility beam image directly from cross-correlations.

    image(pixel) = Σ_{i<j} Re(mean_f(V_ij × phasor_ij)) / n_freq

    where phasor_ij = exp(-1j × 2π × f × b_ij · s_pixel / c)
    and b_ij = pos_j - pos_i (baseline vector)
    """
    print("\n" + "=" * 70)
    print("STEP 6: VISIBILITY BEAM IMAGE (UNCALIBRATED, DIRECT)")
    print("=" * 70)

    V_masked = V[freq_mask]
    freq_masked = freq_hz[freq_mask]
    n_freq = len(freq_masked)
    n_ant = V_masked.shape[1]

    # Build list of baselines (i < j)
    baselines = []
    for i, j in combinations(range(n_ant), 2):
        b_enu = positions[j] - positions[i]
        baselines.append((i, j, b_enu))

    n_bl = len(baselines)
    print(f"  {n_bl} cross-correlation baselines")

    npix = NPIX
    ang_max_rad = np.deg2rad(ANG_MAX_DEG)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)

    image = np.zeros((npix, npix), dtype=np.float64)

    # Pre-compute baseline array: (n_bl, 3)
    bl_arr = np.array([b[2] for b in baselines])

    # Pre-extract cross-correlation visibilities: (n_freq, n_bl)
    V_cross = np.zeros((n_freq, n_bl), dtype=np.complex128)
    for k, (i, j, _) in enumerate(baselines):
        V_cross[:, k] = V_masked[:, i, j]

    print(f"  Computing {npix}×{npix} visibility beam (direct)...")

    for pix_idx in range(npix * npix):
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        alt_pix = sun_alt_rad + dalt_rad[i_alt]
        az_pix = sun_az_rad + daz_rad[i_az]

        sE, sN, sU = altaz_to_enu(alt_pix, az_pix)

        # b · s for all baselines: (n_bl,)
        b_dot_s = bl_arr[:, 0] * sE + bl_arr[:, 1] * sN + bl_arr[:, 2] * sU

        # Phasor: exp(+1j × 2π × f × b·s/c)
        # The +1j sign follows from the identity:
        # conj(w_i) × w_j = exp(+1j × 2π × f × (pos_j - pos_i)·s/c)
        phase = 2 * np.pi * freq_masked[:, None] * b_dot_s[None, :] / C_LIGHT
        phasor = np.exp(+1j * phase)  # (n_freq, n_bl)

        # Visibility image: Σ_{i<j} Re(mean_f(V_ij × phasor))
        steered = V_cross * phasor  # (n_freq, n_bl)
        pixel_val = np.sum(np.real(np.mean(steered, axis=0)))

        image[i_alt, i_az] = pixel_val

        if (pix_idx + 1) % 2000 == 0:
            print(f"    Pixel {pix_idx+1}/{npix*npix}", end='\r')

    print(f"    Done. Image range: {image.min():.3e} to {image.max():.3e}")

    return image


# ============================================================================
# STEP 7: VISIBILITY BEAM IMAGE (CALIBRATED)
# ============================================================================

def visibility_beam_image_calibrated(V, freq_hz, freq_mhz, freq_mask, positions,
                                      sun_alt_rad, sun_az_rad, obs_time):
    """
    Compute calibrated visibility beam image.

    For each baseline:
    1. Fringe-stop toward Sun
    2. Fit delay + phase offset
    3. Apply calibration
    Then build image with differential steering (matching make_altaz_image_real_fast).
    """
    print("\n" + "=" * 70)
    print("STEP 7: VISIBILITY BEAM IMAGE (CALIBRATED)")
    print("=" * 70)

    V_full = V  # full frequency axis
    n_freq_full = V_full.shape[0]

    # Build baselines (i < j)
    names = list(antenna_map())
    baselines_list = []
    for i, j in combinations(range(len(names)), 2):
        b_enu = positions[j] - positions[i]
        baselines_list.append((i, j, b_enu))

    n_bl = len(baselines_list)
    print(f"  {n_bl} baselines to calibrate")

    # For fringe-stopping, we need a "time" array.
    # DADA file is a single ~2s dump. Use observation time as a single point.
    from astropy.time import Time
    times_unix = np.array([obs_time.unix])

    # RFI mask for calibration
    rfi_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)

    # Calibrate each baseline
    vis_cal_all = np.zeros((n_freq_full, n_bl), dtype=np.complex128)
    bl_enu_arr = np.zeros((n_bl, 3))
    cal_results = []

    for k, (i, j, b_enu) in enumerate(baselines_list):
        name_i = names[i]
        name_j = names[j]
        label = f"{name_i}->{name_j}"
        bl_enu_arr[k] = b_enu

        # Extract visibility: V(f) is already time-averaged, shape it as (1, n_freq)
        vis_raw = V_full[:, i, j][None, :]  # (1, n_freq)

        # Fringe-stop
        vis_fs = fringe_stop_single_baseline(
            vis_raw, freq_hz, times_unix, b_enu,
            source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
        )

        # Coherence after fringe-stop
        coh_fs = float(np.nanmean(coherence_metric(vis_fs, rfi_mask)))

        # Fit delay + phase offset (time-averaged = squeeze to 1D)
        vis_fs_avg = vis_fs[0]  # (n_freq,)
        delay_s, phase_offset = fit_delay_phase(vis_fs_avg, freq_hz, rfi_mask)

        # Apply calibration
        vis_cal = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset, apply_phase_offset=True,
        )
        coh_cal = float(np.nanmean(coherence_metric(vis_cal, rfi_mask)))

        vis_cal_all[:, k] = vis_cal[0]  # squeeze time dim

        cal_results.append({
            'label': label, 'delay_ns': delay_s * 1e9,
            'phase_deg': np.rad2deg(phase_offset),
            'coh_fs': coh_fs, 'coh_cal': coh_cal,
        })

        print(f"  [{k+1}/{n_bl}] {label}: delay={delay_s*1e9:.1f} ns, "
              f"coh_fs={coh_fs:.3f}, coh_cal={coh_cal:.3f}")

    # Build calibrated image using differential steering
    # vis_cal_all is time-averaged and has shape (n_freq, n_bl).
    print(f"\n  Building calibrated beamformer image...")

    npix = NPIX
    ang_max_rad = np.deg2rad(ANG_MAX_DEG)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)

    # Apply freq mask for imaging
    vis_img = vis_cal_all[freq_mask]
    freq_img = freq_hz[freq_mask]
    n_freq_img = len(freq_img)
    k_arr = 2 * np.pi * freq_img / C_LIGHT

    # Target direction (where data is fringe-stopped)
    sE_target, sN_target, sU_target = altaz_to_enu(sun_alt_rad, sun_az_rad)

    image = np.zeros((npix, npix), dtype=np.float64)

    for pix_idx in range(npix * npix):
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        alt_pix = sun_alt_rad + dalt_rad[i_alt]
        az_pix = sun_az_rad + daz_rad[i_az]

        sE_pix, sN_pix, sU_pix = altaz_to_enu(alt_pix, az_pix)

        # Differential steering
        dsE = sE_pix - sE_target
        dsN = sN_pix - sN_target
        dsU = sU_pix - sU_target

        b_dot_ds = (bl_enu_arr[:, 0] * dsE +
                    bl_enu_arr[:, 1] * dsN +
                    bl_enu_arr[:, 2] * dsU)

        delta_phase = k_arr[:, None] * b_dot_ds[None, :]
        phasor = np.exp(FRINGE_STOP_SIGN * 1j * delta_phase)

        acc = np.nansum(vis_img * phasor)
        image[i_alt, i_az] = np.real(acc) / n_freq_img

        if (pix_idx + 1) % 2000 == 0:
            print(f"    Pixel {pix_idx+1}/{npix*npix}", end='\r')

    print(f"    Done. Image range: {image.min():.3e} to {image.max():.3e}")

    return image, cal_results


# ============================================================================
# STEP 9: VERIFY MATHEMATICAL IDENTITY
# ============================================================================

def verify_identity(image_voltage, image_vis_direct, auto_floor):
    """
    Verify: P_voltage = auto_floor + 2 × image_vis_direct.

    The factor of 2 arises because the sum over i<j pairs only covers
    half the off-diagonal; the full sum (all i≠j) would give Re(V_ij)
    + Re(V_ji) = 2×Re(V_ij) since V is Hermitian.
    """
    print("\n" + "=" * 70)
    print("STEP 9: VERIFY MATHEMATICAL IDENTITY")
    print("=" * 70)

    reconstructed = auto_floor + 2 * image_vis_direct
    residual = image_voltage - reconstructed

    max_voltage = np.max(np.abs(image_voltage))
    max_residual = np.max(np.abs(residual))
    relative_error = max_residual / max_voltage if max_voltage > 0 else float('inf')

    print(f"  max(|P_voltage|)     = {max_voltage:.6e}")
    print(f"  auto_floor           = {auto_floor:.6e}")
    print(f"  max(|vis_image|)     = {np.max(np.abs(image_vis_direct)):.6e}")
    print(f"  max(|residual|)      = {max_residual:.6e}")
    print(f"  relative error       = {relative_error:.2e}")

    if relative_error < 1e-5:
        print("\n  IDENTITY VERIFIED (relative error < 1e-5)")
    else:
        print(f"\n  WARNING: relative error = {relative_error:.2e} (expected < 1e-5)")

    return residual, relative_error


# ============================================================================
# BASELINE DIAGNOSTICS (Phase Waterfalls)
# ============================================================================

def generate_baseline_diagnostics(V_time, chunk_times_unix, freq_hz, freq_mhz,
                                   positions, rfi_mask):
    """
    Generate 4-panel phase waterfall for every baseline.

    Panels: RAW | Post Fringe-Stop | Post Delay Cal | Post Per-Freq Phasor
    """
    print("\n" + "=" * 70)
    print("BASELINE DIAGNOSTICS")
    print("=" * 70)

    diag_dir = OUTPUT_DIR / 'diagnostics'
    diag_dir.mkdir(parents=True, exist_ok=True)

    names = list(antenna_map())
    n_time_bins, n_freq, n_ant, _ = V_time.shape

    # Time axis in ms relative to start
    t_rel_ms = (chunk_times_unix - chunk_times_unix[0]) * 1e3

    baselines = []
    for i, j in combinations(range(n_ant), 2):
        b_enu = positions[j] - positions[i]
        label = f"{names[i]}->{names[j]}"
        baselines.append((i, j, b_enu, label))

    diag_results = []

    for k, (i, j, b_enu, label) in enumerate(baselines):
        # Extract time-resolved visibility for this baseline
        vis_raw = V_time[:, :, i, j]  # (n_time_bins, n_freq)

        # Fringe-stop
        vis_fs = fringe_stop_single_baseline(
            vis_raw, freq_hz, chunk_times_unix, b_enu,
            source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
        )

        # Coherence
        coh_raw = float(np.nanmean(coherence_metric(vis_raw, rfi_mask)))
        coh_fs = float(np.nanmean(coherence_metric(vis_fs, rfi_mask)))

        # Fit delay + phase offset (on time-averaged fringe-stopped data)
        vis_fs_avg = np.nanmean(vis_fs, axis=0)
        delay_s, phase_offset = fit_delay_phase(vis_fs_avg, freq_hz, rfi_mask)

        # Apply delay cal
        vis_delay_cal = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset, apply_phase_offset=True,
        )
        coh_delay = float(np.nanmean(coherence_metric(vis_delay_cal, rfi_mask)))

        # Per-freq phasor cal
        phasor = compute_per_freq_phasor(vis_fs)
        vis_phasor_cal = apply_per_freq_phasor(vis_fs, phasor)
        coh_phasor = float(np.nanmean(coherence_metric(vis_phasor_cal, rfi_mask)))

        # Baseline type
        same_snap = antenna_map()[names[i]].snap == antenna_map()[names[j]].snap
        dy = abs(b_enu[1])
        bl_type = "E-W" if dy < 1.0 else ("N-S" if abs(b_enu[0]) < 1.0 else "Diag")
        bl_len = np.linalg.norm(b_enu)

        diag_results.append({
            'label': label, 'bl_type': bl_type, 'bl_len': bl_len,
            'same_snap': same_snap, 'delay_ns': delay_s * 1e9,
            'coh_raw': coh_raw, 'coh_fs': coh_fs,
            'coh_delay': coh_delay, 'coh_phasor': coh_phasor,
        })

        print(f"  [{k+1}/{len(baselines)}] {label} ({bl_type}, {bl_len:.1f}m, "
              f"{'same' if same_snap else 'cross'}-SNAP): "
              f"coh: raw={coh_raw:.3f} fs={coh_fs:.3f} "
              f"delay={coh_delay:.3f} phasor={coh_phasor:.3f}")

        # --- 4-panel waterfall plot with dedicated colorbar axis ---
        fig = plt.figure(figsize=(20, 5))
        gs = GridSpec(1, 5, width_ratios=[1, 1, 1, 1, 0.03], wspace=0.15)
        axes = [fig.add_subplot(gs[0, c]) for c in range(4)]
        cax = fig.add_subplot(gs[0, 4])

        panels = [
            (vis_raw, f'RAW\ncoh={coh_raw:.3f}'),
            (vis_fs, f'Post Fringe-Stop\ncoh={coh_fs:.3f}'),
            (vis_delay_cal, f'Post Delay Cal\ncoh={coh_delay:.3f}\ndelay={delay_s*1e9:.1f} ns'),
            (vis_phasor_cal, f'Post Per-Freq Phasor\ncoh={coh_phasor:.3f}'),
        ]

        for idx, (ax, (vis_panel, panel_title)) in enumerate(zip(axes, panels)):
            phase = np.angle(vis_panel)  # (n_time_bins, n_freq)
            im = ax.imshow(
                phase.T, origin='lower', aspect='auto',
                extent=[t_rel_ms[0], t_rel_ms[-1], freq_mhz[0], freq_mhz[-1]],
                cmap='RdBu', vmin=-np.pi, vmax=np.pi,
            )
            ax.set_xlabel('Time (ms)', fontsize=9)
            ax.set_title(panel_title, fontsize=9)
            if idx > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel('Frequency (MHz)', fontsize=10)

        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label('Phase (rad)', fontsize=9)

        snap_label = 'same-SNAP' if same_snap else 'cross-SNAP'
        fig.suptitle(
            f'{label}  |  {bl_type}, |b|={bl_len:.2f} m, {snap_label}',
            fontsize=12, fontweight='bold',
        )

        safe_label = label.replace('->', '_to_')
        output_path = diag_dir / f'waterfall_{safe_label}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"\n  Saved {len(baselines)} waterfall plots to {diag_dir}/")

    # Print summary table grouped by type
    print(f"\n  {'Baseline':>18} {'Type':>5} {'|b|':>6} {'SNAP':>6} "
          f"{'Coh_raw':>8} {'Coh_FS':>8} {'Coh_Del':>8} {'Coh_Ph':>8} {'Delay':>8}")
    print("  " + "-" * 95)
    for r in sorted(diag_results, key=lambda x: (-x['same_snap'], x['bl_type'], -x['coh_fs'])):
        snap_str = 'same' if r['same_snap'] else 'cross'
        print(f"  {r['label']:>18} {r['bl_type']:>5} {r['bl_len']:>6.1f} {snap_str:>6} "
              f"{r['coh_raw']:>8.3f} {r['coh_fs']:>8.3f} {r['coh_delay']:>8.3f} "
              f"{r['coh_phasor']:>8.3f} {r['delay_ns']:>8.1f}")

    return diag_results


# ============================================================================
# STEP 10: COMPARISON PLOT (1×3)
# ============================================================================

def plot_comparison(image_voltage, image_vis_direct,
                    residual, auto_floor, daz_deg, dalt_deg,
                    sun_alt_deg, sun_az_deg, relative_error):
    """Generate 1×3 comparison plot: Voltage Beam | Reconstructed | Residual."""
    print("\n" + "=" * 70)
    print("STEP 10: COMPARISON PLOT")
    print("=" * 70)

    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- Panel 1: Voltage beam ---
    ax1 = axes[0]
    im1 = ax1.imshow(image_voltage, origin='lower', extent=extent, aspect='equal', cmap='afmhot')
    peak_idx = np.unravel_index(np.argmax(image_voltage), image_voltage.shape)
    peak_az = daz_deg[peak_idx[1]]
    peak_alt = dalt_deg[peak_idx[0]]
    ax1.plot(peak_az, peak_alt, 'w+', markersize=10, markeredgewidth=1.5)
    ax1.set_title(f'Voltage Beam P(l,m)\nPeak: ({peak_az:.1f}, {peak_alt:.1f})', fontsize=10)
    ax1.set_xlabel('dAz (deg)')
    ax1.set_ylabel('dAlt (deg)')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # --- Panel 2: Reconstructed ---
    ax2 = axes[1]
    reconstructed = auto_floor + 2 * image_vis_direct
    im2 = ax2.imshow(reconstructed, origin='lower', extent=extent, aspect='equal', cmap='afmhot',
                     vmin=im1.get_clim()[0], vmax=im1.get_clim()[1])
    peak_idx2 = np.unravel_index(np.argmax(reconstructed), reconstructed.shape)
    ax2.plot(daz_deg[peak_idx2[1]], dalt_deg[peak_idx2[0]], 'w+', markersize=10, markeredgewidth=1.5)
    ax2.set_title(f'auto + 2 x vis_image\nauto_floor = {auto_floor:.4f}', fontsize=10)
    ax2.set_xlabel('dAz (deg)')
    ax2.set_ylabel('dAlt (deg)')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # --- Panel 3: Residual ---
    ax3 = axes[2]
    abs_max_res = np.max(np.abs(residual))
    if abs_max_res > 0:
        im3 = ax3.imshow(residual, origin='lower', extent=extent, aspect='equal',
                         cmap='RdBu_r', vmin=-abs_max_res, vmax=abs_max_res)
    else:
        im3 = ax3.imshow(residual, origin='lower', extent=extent, aspect='equal', cmap='RdBu_r')
    ax3.set_title(f'Residual\nmax|res|/max|P| = {relative_error:.2e}', fontsize=10)
    ax3.set_xlabel('dAz (deg)')
    ax3.set_ylabel('dAlt (deg)')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    fig.suptitle(
        f'Voltage vs Visibility Beamforming Comparison\n'
        f'DADA: 2026-01-04-23:30:27 | Sun: alt={sun_alt_deg:.1f}, az={sun_az_deg:.1f} | '
        f'{len(antenna_map())} antennas, {FREQ_MIN_MHZ:.0f}-{FREQ_MAX_MHZ:.0f} MHz',
        fontsize=12, fontweight='bold',
    )

    plt.tight_layout()
    output_path = OUTPUT_DIR / 'voltage_vs_visibility_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("VOLTAGE vs VISIBILITY BEAMFORMING COMPARISON")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Read voltages
    E, freq_mhz, freq_hz, header, adc_results = read_and_prepare_voltages()
    n_time, n_freq, n_ant = E.shape
    print(f"\n  Voltage array: ({n_time}, {n_freq}, {n_ant})")

    # Step 2: Compute visibility matrices (time-resolved + time-averaged)
    V, V_time, chunk_times_unix = compute_visibility_matrices(E, freq_hz, header)

    # Free voltage data (we only need V from here)
    del E

    # Step 3: Sun position
    sun_alt_rad, sun_az_rad, sun_alt_deg, sun_az_deg, obs_time = \
        get_observation_sun_position(header)

    # Build frequency mask
    print("\n" + "=" * 70)
    print("FREQUENCY MASK")
    print("=" * 70)
    freq_mask = (freq_mhz >= FREQ_MIN_MHZ) & (freq_mhz <= FREQ_MAX_MHZ)
    rfi_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)
    print(f"  Total channels: {len(freq_mhz)}")
    print(f"  Masked channels ({FREQ_MIN_MHZ}-{FREQ_MAX_MHZ} MHz): {np.sum(freq_mask)}")
    print(f"  Freq range used: {freq_mhz[freq_mask][0]:.2f} - {freq_mhz[freq_mask][-1]:.2f} MHz")

    # Antenna positions array: (n_ant, 3)
    positions = np.array([ant.position_enu for ant in antenna_map().values()])

    # Baseline diagnostics (phase waterfalls)
    diag_results = generate_baseline_diagnostics(
        V_time, chunk_times_unix, freq_hz, freq_mhz, positions, rfi_mask)

    # Free time-resolved data
    del V_time

    # Step 4: Voltage power beam
    image_voltage, daz_deg, dalt_deg = voltage_beam_image(
        V, freq_hz, freq_mask, positions, sun_alt_rad, sun_az_rad)

    # Step 5: Auto-correlation floor
    auto_floor = compute_auto_floor(V, freq_mask)

    # Step 6: Visibility beam (uncalibrated, direct)
    image_vis_direct = visibility_beam_image_direct(
        V, freq_hz, freq_mask, positions, sun_alt_rad, sun_az_rad)

    # Step 9: Verify identity
    residual, relative_error = verify_identity(image_voltage, image_vis_direct, auto_floor)

    # Step 10: Plot (1×3: Voltage | Reconstructed | Residual)
    plot_comparison(
        image_voltage, image_vis_direct,
        residual, auto_floor, daz_deg, dalt_deg,
        sun_alt_deg, sun_az_deg, relative_error)

    # Save results
    save_path = OUTPUT_DIR / 'results.npz'
    np.savez(
        save_path,
        image_voltage=image_voltage,
        image_vis_direct=image_vis_direct,
        residual=residual,
        auto_floor=auto_floor,
        relative_error=relative_error,
        daz_deg=daz_deg,
        dalt_deg=dalt_deg,
        sun_alt_deg=sun_alt_deg,
        sun_az_deg=sun_az_deg,
        freq_mhz=freq_mhz[freq_mask],
        positions=positions,
        antenna_names=list(antenna_map()),
    )
    print(f"Saved: {save_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"\nOutput files:")
    for f in sorted(OUTPUT_DIR.glob("**/*")):
        if f.is_file():
            print(f"  {f.relative_to(OUTPUT_DIR)}: {f.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
