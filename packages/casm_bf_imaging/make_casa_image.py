#!/usr/bin/env python3
"""
Generate Cas A (Cassiopeia A) images from CASM visibility data.

Creates two images:
1. With outrigger antenna
2. Without outrigger antenna

Purpose: Cas A is a point source (~5 arcmin), so the synthesized beam (PSF)
is directly visible in the image. This reveals the resolution difference
between configurations that is masked when imaging extended sources like Sun.

Expected results:
- Without outrigger: Beam elongated E-W (all N-S baselines)
- With outrigger: Better E-W resolution from SW baseline
- Difference should be clearly visible (unlike Sun images)

IMPORTANT: This script uses Sun-derived calibration (delays and phase offsets).
Cas A is ~40x weaker than the Sun, so we cannot reliably fit delays from Cas A
data alone. Instead we:
1. Load calibration from Sun imaging results
2. Apply those delays/phase offsets
3. Fringe-stop toward Cas A (different sky direction)
4. Image Cas A using the Sun-calibrated system

Pipeline:
1. Load antenna layout (with/without outrigger filtering)
2. Load Sun calibration (delays + phase offsets)
3. Read visibility data for time range (evening when Cas A is high)
4. Build RFI mask (430-462 MHz)
5. For each baseline:
   a. Apply Sun-derived delay correction
   b. Fringe-stop toward Cas A (sign=-1)
6. Select time window (Cas A alt > 20 deg)
7. Generate alt-az beamformer image using mean(real(vis))
8. Save plots and data
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities, POST_JAN27, load_antenna_layout, DEFAULT_RFI_MASK,
    fringe_stop_single_baseline, fit_delay_phase, apply_delay_correction,
    coherence_metric, format_input, CASA,
)
from casm_imaging.sources import get_source_altaz_deg
from casm_imaging.imaging import (
    make_altaz_image_real_fast,
    plot_beamformer_image_real,
    plot_beamformer_comparison,
)
from casm_imaging.utils.coordinates import unix_to_astropy_time


# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Data Selection ---
# Cas A observation: 4-7 PM PT (evening, Cas A at high elevation 45-65 deg)
# At OVRO, Cas A is circumpolar - best viewing when it transits in evening
DATA_DATE = "2026-01-31"
DATA_TIME_START = "2026-01-31T16:00"  # 4 PM PT (00:00 UTC Feb 1)
DATA_TIME_END = "2026-01-31T19:00"    # 7 PM PT (03:00 UTC Feb 1)
DATA_TIME_TZ = "America/Los_Angeles"

# --- Calibration settings ---
FRINGE_STOP_SIGN = -1  # Verified correct sign
APPLY_PHASE_OFFSET = True  # Apply phase offset for coherent imaging

# --- Image settings ---
ANG_MAX_DEG = 15.0  # Image half-width in degrees
NPIX = 101          # Pixels per side

# --- Time selection ---
MIN_SOURCE_ALTITUDE_DEG = 20.0  # Minimum Cas A altitude for imaging

# --- Frequency selection ---
# Use 430-460 MHz band where calibrated phase is cleanest
FREQ_MIN_MHZ = 430.0
FREQ_MAX_MHZ = 460.0


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def build_imaging_freq_mask(freq_mhz, freq_min=FREQ_MIN_MHZ, freq_max=FREQ_MAX_MHZ):
    """
    Build frequency mask for imaging using the specified band.

    Args:
        freq_mhz: Frequency array in MHz
        freq_min, freq_max: Band limits in MHz

    Returns:
        Boolean mask for imaging frequencies
    """
    mask = (freq_mhz >= freq_min) & (freq_mhz <= freq_max)
    n_good = np.sum(mask)
    print(f"  Imaging frequency band: {freq_min:.0f}-{freq_max:.0f} MHz")
    print(f"  Channels in band: {n_good}/{len(freq_mhz)}")
    return mask


def select_time_window(times_unix, min_alt_deg=MIN_SOURCE_ALTITUDE_DEG):
    """
    Select time window when Cas A is above minimum altitude.

    Returns:
        time_mask: Boolean mask for good times
        source_alt_deg, source_az_deg: Source position arrays
    """
    times = unix_to_astropy_time(times_unix)
    source_alt_deg, source_az_deg = get_source_altaz_deg("casa", times)

    time_mask = source_alt_deg > min_alt_deg

    print(f"  Cas A altitude range: {source_alt_deg.min():.1f} to {source_alt_deg.max():.1f} deg")
    print(f"  Times with Cas A > {min_alt_deg} deg: {np.sum(time_mask)}/{len(time_mask)}")

    return time_mask, source_alt_deg, source_az_deg


def load_sun_calibration(cal_path, with_outrigger=True):
    """
    Load Sun-derived calibration (delays and phase offsets).

    Args:
        cal_path: Path to sun_imaging_results.npz
        with_outrigger: True to load with outrigger, False for without

    Returns:
        dict with 'delays_ns', 'baselines_enu', 'phase_offsets_deg'
    """
    print(f"\n--- Loading Sun calibration from {cal_path} ---")
    data = np.load(cal_path)

    suffix = 'with' if with_outrigger else 'without'
    delays_ns = data[f'delays_ns_{suffix}']
    baselines_enu = data[f'baselines_{suffix}']

    # Note: Sun imaging doesn't save phase offsets directly, so we'll need to
    # re-compute them or set to zero. For now, set to zero (delay only).
    # In practice the beamformer handles phase alignment through fringe-stopping.
    phase_offsets_deg = np.zeros_like(delays_ns)

    print(f"  Loaded {len(delays_ns)} baseline calibrations")
    print(f"  Delays (ns): {delays_ns}")

    return {
        'delays_ns': delays_ns,
        'baselines_enu': baselines_enu,
        'phase_offsets_deg': phase_offsets_deg,
    }


def calibrate_baselines_direct(
    vis_all, freq_hz, freq_mhz, times_unix, baselines, freq_mask
):
    """
    Calibrate all baselines directly: fringe-stop toward Cas A + fit delay.

    This is the same approach used for Sun imaging - fringe-stop first,
    then fit and remove residual delay.

    Args:
        vis_all: Visibility data (n_time, n_freq, n_baseline)
        freq_hz: Frequency array in Hz
        freq_mhz: Frequency array in MHz
        times_unix: Unix timestamps
        baselines: List of baseline dicts
        freq_mask: Boolean mask for good frequencies

    Returns:
        vis_calibrated: Calibrated visibility array (n_time, n_freq, n_baseline)
        calibration_results: List of dicts with calibration info per baseline
    """
    n_time, n_freq, n_baseline = vis_all.shape
    vis_calibrated = np.zeros_like(vis_all)
    calibration_results = []

    print("\n--- Calibrating baselines toward Cas A (direct fit) ---")

    for i, baseline in enumerate(baselines):
        target_feng_idx = baseline['target_feng_idx']
        baseline_enu = baseline['baseline_enu']
        label = baseline['label']

        print(f"  [{i+1}/{len(baselines)}] {label}")

        # Extract this baseline
        vis = vis_all[:, :, i]

        # Compute raw coherence
        coh_raw = np.nanmean(coherence_metric(vis, freq_mask))

        # Step 1: Fringe-stop toward Cas A
        vis_fs = fringe_stop_single_baseline(
            vis, freq_hz, times_unix, baseline_enu,
            source_enu_func=CASA, sign=FRINGE_STOP_SIGN,
        )
        coh_fs = np.nanmean(coherence_metric(vis_fs, freq_mask))

        # Step 2: Time-average for delay fitting
        vis_fs_avg = np.nanmean(vis_fs, axis=0)

        # Step 3: Fit delay and phase offset
        delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz, freq_mask)
        delay_ns = delay_s * 1e9
        phase_offset_deg = np.rad2deg(phase_offset_rad)

        # Step 4: Apply delay correction with phase offset
        vis_cal = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset_rad,
            apply_phase_offset=APPLY_PHASE_OFFSET
        )
        coh_cal = np.nanmean(coherence_metric(vis_cal, freq_mask))

        print(f"       Delay: {delay_ns:.2f} ns, Phase offset: {phase_offset_deg:.1f} deg")
        print(f"       Coherence: raw={coh_raw:.3f}, FS={coh_fs:.3f}, cal={coh_cal:.3f}")

        vis_calibrated[:, :, i] = vis_cal

        calibration_results.append({
            'label': label,
            'target_feng_idx': target_feng_idx,
            'baseline_enu': baseline_enu,
            'delay_ns': delay_ns,
            'phase_offset_deg': phase_offset_deg,
            'coh_raw': coh_raw,
            'coh_fs': coh_fs,
            'coh_cal': coh_cal,
        })

    return vis_calibrated, calibration_results


def generate_diagnostic_plots(
    vis_calibrated, freq_mhz, times_unix, baselines, calibration_results,
    source_alt_deg, source_az_deg, freq_mask, output_dir
):
    """Generate diagnostic plots for frequency and time selection."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Phase vs frequency for each baseline ---
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for i, (bl, cal_result) in enumerate(zip(baselines, calibration_results)):
        if i >= len(axes):
            break
        ax = axes[i]

        vis_cal = vis_calibrated[:, :, i]
        vis_avg = np.nanmean(vis_cal, axis=0)
        phase_avg = np.rad2deg(np.angle(vis_avg))

        # Plot masked and unmasked
        ax.scatter(freq_mhz[~freq_mask], phase_avg[~freq_mask],
                   c='gray', s=3, alpha=0.3, label='Masked')
        ax.scatter(freq_mhz[freq_mask], phase_avg[freq_mask],
                   c='blue', s=5, alpha=0.7, label='Good')

        ax.axhline(0, color='red', linestyle='--', linewidth=1)
        # Shade the imaging frequency band
        ax.axvspan(FREQ_MIN_MHZ, FREQ_MAX_MHZ, alpha=0.1, color='green', label='Imaging band')

        ax.set_xlabel('Frequency (MHz)')
        ax.set_ylabel('Phase (deg)')
        ax.set_title(f"{cal_result['label']}\ndelay={cal_result['delay_ns']:.1f}ns")
        ax.set_ylim(-180, 180)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Calibrated Phase vs Frequency (time-averaged) - Cas A', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'phase_vs_frequency.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: phase_vs_frequency.png")

    # --- 2. Cas A altitude and coherence vs time ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Convert times to hours
    t0 = times_unix[0]
    times_hr = (times_unix - t0) / 3600.0

    # Top: Cas A altitude
    ax1 = axes[0]
    ax1.plot(times_hr, source_alt_deg, 'b-', linewidth=2, label='Cas A altitude')
    ax1.axhline(MIN_SOURCE_ALTITUDE_DEG, color='red', linestyle='--',
                label=f'Min alt ({MIN_SOURCE_ALTITUDE_DEG} deg)')
    ax1.fill_between(times_hr, 0, source_alt_deg,
                     where=source_alt_deg > MIN_SOURCE_ALTITUDE_DEG,
                     alpha=0.3, color='yellow')
    ax1.set_ylabel('Cas A Altitude (deg)')
    ax1.set_title('Cas A Position and Data Quality')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # Bottom: Coherence vs time for each baseline
    ax2 = axes[1]
    for i, (bl, cal_result) in enumerate(zip(baselines, calibration_results)):
        vis_cal = vis_calibrated[:, :, i]
        coh = coherence_metric(vis_cal, freq_mask)
        ax2.plot(times_hr, coh, alpha=0.7, label=cal_result['label'])

    ax2.set_xlabel('Time (hours from start)')
    ax2.set_ylabel('Coherence')
    ax2.set_ylim(0, 1)
    ax2.legend(loc='best', fontsize=8, ncol=3)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'time_selection.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: time_selection.png")


def run_imaging_pipeline(
    layout_label, layout, output_dir, data_cache=None
):
    """
    Run full imaging pipeline for a given antenna layout.

    Args:
        layout_label: Label for this configuration (e.g., 'with_outrigger')
        layout: AntennaLayout object
        output_dir: Output directory for this configuration
        data_cache: Optional dict with pre-loaded data (for reuse)

    Returns:
        image, daz_deg, dalt_deg, results_dict
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"CAS A IMAGING PIPELINE: {layout_label}")
    print(f"{'='*80}")
    print(f"  Antennas: {len(layout)}")

    # Get baselines from reference antenna
    ref_feng_idx = int(site_value("imaging_ref"))
    baselines = layout.get_baselines(ref_feng_idx=ref_feng_idx)
    print(f"  Baselines: {len(baselines)}")

    target_indices = [b['target_feng_idx'] for b in baselines]

    # Read visibility data (or use cache)
    if data_cache is not None and 'full_vis' in data_cache:
        print("\n--- Using cached visibility data ---")
        # Extract relevant baselines from cached full data
        full_targets = data_cache['full_targets']
        target_idx_map = {t: i for i, t in enumerate(full_targets)}

        vis_indices = [target_idx_map[t] for t in target_indices if t in target_idx_map]
        if len(vis_indices) != len(target_indices):
            missing = [t for t in target_indices if t not in target_idx_map]
            print(f"  WARNING: Missing targets in cache: {missing}")
            # Need to read data
            data_cache = None

    if data_cache is None or 'full_vis' not in data_cache:
        print(f"\n--- Reading visibility data ({DATA_TIME_START} to {DATA_TIME_END}) ---")
        data = read_visibilities(
            base_path=POST_JAN27.base_path,
            base_str="2026-01-27-20:38:33",
            fmt=POST_JAN27,
            time_start=DATA_TIME_START,
            time_end=DATA_TIME_END,
            time_tz=DATA_TIME_TZ,
            ref=ref_feng_idx,
            targets=target_indices,
            verbose=True,
        )
        vis_all = data['vis']
        freq_mhz = data['freq_mhz']
        freq_hz = data['freq_hz']
        times_unix = data['time_unix']
    else:
        # Use cached data with extracted baselines
        full_vis = data_cache['full_vis']
        vis_all = full_vis[:, :, vis_indices]
        freq_mhz = data_cache['freq_mhz']
        freq_hz = data_cache['freq_hz']
        times_unix = data_cache['times_unix']

    print(f"\n  Data shape: {vis_all.shape}")
    print(f"  Frequency range: {freq_mhz[0]:.2f} - {freq_mhz[-1]:.2f} MHz")
    print(f"  Time samples: {len(times_unix)}")

    # Build RFI mask
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)
    n_good = np.sum(freq_mask)
    print(f"\n  RFI mask: {n_good}/{len(freq_mhz)} good channels ({100*n_good/len(freq_mhz):.1f}%)")

    # Calibrate all baselines toward Cas A (direct fit)
    vis_calibrated, calibration_results = calibrate_baselines_direct(
        vis_all, freq_hz, freq_mhz, times_unix, baselines, freq_mask
    )

    # Select time window (Cas A above min altitude)
    time_mask, source_alt_deg, source_az_deg = select_time_window(times_unix)

    # Build imaging frequency mask (430-460 MHz band)
    print("\n--- Selecting imaging frequency band ---")
    imaging_freq_mask = build_imaging_freq_mask(freq_mhz)

    # Generate diagnostic plots
    print("\n--- Generating diagnostic plots ---")
    generate_diagnostic_plots(
        vis_calibrated, freq_mhz, times_unix, baselines, calibration_results,
        source_alt_deg, source_az_deg, imaging_freq_mask, output_dir
    )

    # Prepare data for imaging
    vis_for_image = vis_calibrated[time_mask][:, imaging_freq_mask, :]
    freq_for_image = freq_hz[imaging_freq_mask]
    source_alt_for_image = np.deg2rad(source_alt_deg[time_mask])
    source_az_for_image = np.deg2rad(source_az_deg[time_mask])

    # Get baseline vectors
    baselines_enu = np.array([b['baseline_enu'] for b in baselines])

    print(f"\n--- Generating beamformer image ---")
    print(f"  Using {np.sum(time_mask)} time samples, {np.sum(imaging_freq_mask)} frequencies")
    print(f"  Image grid: {NPIX}x{NPIX}, +/-{ANG_MAX_DEG} deg")

    # Generate image using mean(real(vis))
    image, daz_deg, dalt_deg = make_altaz_image_real_fast(
        vis=vis_for_image,
        freq_hz=freq_for_image,
        baselines_enu=baselines_enu,
        target_alt_rad=source_alt_for_image,
        target_az_rad=source_az_for_image,
        ang_max_deg=ANG_MAX_DEG,
        npix=NPIX,
        fs_sign=FRINGE_STOP_SIGN,
        include_conjugates=False,
        verbose=True,
    )

    # Get baseline labels for plotting
    baseline_labels = [b['label'] for b in baselines]

    # Save individual image
    plot_beamformer_image_real(
        image=image,
        daz_deg=daz_deg,
        dalt_deg=dalt_deg,
        source_name="Cas A",
        output_path=output_dir / f"casa_image_{layout_label}.png",
        title="Image of Cas A",
        subtitle=f"Beamformed image from visibilities ({layout_label})",
    )

    # Build results dict
    results = {
        'image': image,
        'daz_deg': daz_deg,
        'dalt_deg': dalt_deg,
        'baselines_enu': baselines_enu,
        'baselines': baselines,
        'baseline_labels': baseline_labels,
        'calibration_results': calibration_results,
        'freq_used_mhz': freq_mhz[imaging_freq_mask],
        'times_used_unix': times_unix[time_mask],
        'source_alt_deg': source_alt_deg[time_mask],
        'source_az_deg': source_az_deg[time_mask],
        'n_baselines': len(baselines),
        'n_freq': np.sum(imaging_freq_mask),
        'n_time': np.sum(time_mask),
    }

    return image, daz_deg, dalt_deg, results


def main():
    """Run Cas A imaging pipeline."""
    output_dir = site_path("imaging_dir") / "casa_imaging"
    layout_path = site_path("imaging_layout")

    print("=" * 80)
    print("CAS A (CASSIOPEIA A) IMAGING PIPELINE")
    print("=" * 80)
    print(f"  Data: {DATA_TIME_START} to {DATA_TIME_END} ({DATA_TIME_TZ})")
    print(f"  Layout: {layout_path}")
    print(f"  Calibration: Direct fit toward Cas A")
    print(f"  Output: {output_dir}")
    print(f"  Fringe-stop sign: {FRINGE_STOP_SIGN}")
    print(f"  Apply phase offset: {APPLY_PHASE_OFFSET}")
    print(f"  Image grid: {NPIX}x{NPIX}, +/-{ANG_MAX_DEG} deg")

    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load layouts ---
    print("\n--- Loading antenna layouts ---")

    # With outrigger (all functional antennas)
    layout_with_outrigger = load_antenna_layout(layout_path, functional_only=True)
    print(f"  With outrigger: {len(layout_with_outrigger)} antennas")

    outrigger = layout_with_outrigger.get_antenna_by_feng_idx(int(site_value("imaging_outrigger")))
    layout_without_outrigger = load_antenna_layout(
        layout_path,
        functional_only=True,
        exclude=[(outrigger.snap, outrigger.adc)],
    )
    print(f"  Without outrigger: {len(layout_without_outrigger)} antennas")

    # --- Run imaging for both configurations ---

    # Configuration 1: With outrigger
    image_with, daz, dalt, results_with = run_imaging_pipeline(
        layout_label="with_outrigger",
        layout=layout_with_outrigger,
        output_dir=output_dir / "with_outrigger",
    )

    # Configuration 2: Without outrigger
    image_without, _, _, results_without = run_imaging_pipeline(
        layout_label="without_outrigger",
        layout=layout_without_outrigger,
        output_dir=output_dir / "without_outrigger",
    )

    # --- Generate comparison plot ---
    print("\n--- Generating comparison plot ---")
    plot_beamformer_comparison(
        images=[image_with, image_without],
        daz_deg=daz,
        dalt_deg=dalt,
        labels=[
            f"With Outrigger ({results_with['n_baselines']} baselines)",
            f"Without Outrigger ({results_without['n_baselines']} baselines)"
        ],
        source_name="Cas A",
        output_path=output_dir / "casa_image_comparison.png",
        title="Image of Cas A",
    )

    # --- Save results to NPZ ---
    print("\n--- Saving results ---")
    np.savez(
        output_dir / "casa_imaging_results.npz",
        # Images
        image_with_outrigger=image_with,
        image_without_outrigger=image_without,
        daz_deg=daz,
        dalt_deg=dalt,
        # With outrigger metadata
        baselines_with=np.array([b['baseline_enu'] for b in results_with['baselines']]),
        delays_ns_with=np.array([c['delay_ns'] for c in results_with['calibration_results']]),
        freq_used_mhz_with=results_with['freq_used_mhz'],
        # Without outrigger metadata
        baselines_without=np.array([b['baseline_enu'] for b in results_without['baselines']]),
        delays_ns_without=np.array([c['delay_ns'] for c in results_without['calibration_results']]),
        freq_used_mhz_without=results_without['freq_used_mhz'],
        # Common metadata
        times_used=results_with['times_used_unix'],
        source_alt_deg=results_with['source_alt_deg'],
        source_az_deg=results_with['source_az_deg'],
        # Settings
        fringe_stop_sign=FRINGE_STOP_SIGN,
        apply_phase_offset=APPLY_PHASE_OFFSET,
        ang_max_deg=ANG_MAX_DEG,
        npix=NPIX,
        ref_feng_idx=int(site_value("imaging_ref")),
    )
    print(f"  Saved: {output_dir / 'casa_imaging_results.npz'}")

    # --- Summary ---
    print("\n" + "=" * 80)
    print("IMAGING COMPLETE")
    print("=" * 80)

    # Find peak locations
    peak_with = np.unravel_index(np.argmax(image_with), image_with.shape)
    peak_without = np.unravel_index(np.argmax(image_without), image_without.shape)

    print(f"\n  WITH OUTRIGGER:")
    print(f"    Baselines: {results_with['n_baselines']}")
    print(f"    Image peak: ({daz[peak_with[1]]:.1f}, {dalt[peak_with[0]]:.1f}) deg")
    print(f"    Image range: {image_with.min():.3e} to {image_with.max():.3e}")

    print(f"\n  WITHOUT OUTRIGGER:")
    print(f"    Baselines: {results_without['n_baselines']}")
    print(f"    Image peak: ({daz[peak_without[1]]:.1f}, {dalt[peak_without[0]]:.1f}) deg")
    print(f"    Image range: {image_without.min():.3e} to {image_without.max():.3e}")

    # Compare E-W and N-S extent at half maximum
    print("\n  BEAM COMPARISON (from peak to half-max):")

    # Extract 1D profiles through peak
    for label, img, peak in [("With outrigger", image_with, peak_with),
                              ("Without outrigger", image_without, peak_without)]:
        # E-W profile (constant alt, varying az)
        ew_profile = img[peak[0], :]
        ns_profile = img[:, peak[1]]

        half_max = img.max() / 2

        # Find FWHM in E-W direction
        above_half = ew_profile > half_max
        if np.any(above_half):
            ew_extent = np.sum(above_half) * (daz[1] - daz[0])
        else:
            ew_extent = 0

        # Find FWHM in N-S direction
        above_half = ns_profile > half_max
        if np.any(above_half):
            ns_extent = np.sum(above_half) * (dalt[1] - dalt[0])
        else:
            ns_extent = 0

        print(f"    {label}: E-W FWHM ~ {ew_extent:.1f} deg, N-S FWHM ~ {ns_extent:.1f} deg")

    print(f"\n  Output directory: {output_dir}")
    print("\n  Output files:")
    for f in sorted(output_dir.glob("**/*.png")):
        print(f"    {f.relative_to(output_dir)}")
    print(f"    casa_imaging_results.npz")


if __name__ == "__main__":
    main()
