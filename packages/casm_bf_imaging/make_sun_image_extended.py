#!/usr/bin/env python3
"""
Extended Sun imaging with all functional antenna pairs.

This script generates Sun images using three baseline configurations:
1. NS baselines only (4 baselines) - reference to the opposite row
2. NS + outrigger (5 baselines) - adds the outrigger
3. All unique pairs (36 baselines) - all C(9,2) combinations

For each baseline, generates a 4-panel phase waterfall showing:
- RAW: Original phase
- Geometric Model: Expected geometric phase toward Sun
- Post Fringe-Stop: After fringe-stopping
- Post Delay Correction: After delay + phase offset calibration

Pipeline per baseline:
1. Read visibility data
2. Apply RFI mask (430-462 MHz)
3. Compute geometric phase toward Sun
4. Fringe-stop (sign=-1)
5. Fit delay + phase offset
6. Apply calibration
7. Generate 4-panel waterfall

Imaging:
- Uses mean(real(vis)) beamformer
- Generates comparison plot of all three configurations

Author: CASM Team
Date: 2026-02-05
"""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timezone

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities, POST_JAN27, load_antenna_layout, DEFAULT_RFI_MASK,
    fringe_stop_single_baseline, fit_delay_phase, apply_delay_correction,
    coherence_metric, format_input, SUN,
    get_sun_altaz, get_sun_enu, geometric_phase,
)
from casm_imaging.imaging import (
    make_altaz_image_real_fast,
    plot_beamformer_image_real,
    plot_beamformer_comparison,
)
from casm_imaging.utils.coordinates import unix_to_astropy_time
from casm_imaging.diagnostics.waterfall import plot_phase_waterfall_4panel


# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Data Selection ---
DATA_DATE = "2026-01-31"
DATA_TIME_START = "2026-01-31T11:00"  # Sun up
DATA_TIME_END = "2026-01-31T13:00"    # 2 hours around solar noon
DATA_TIME_TZ = "America/Los_Angeles"

# --- Calibration settings ---
FRINGE_STOP_SIGN = -1  # Verified correct sign
APPLY_PHASE_OFFSET = True  # Apply phase offset for coherent imaging

# --- Image settings ---
ANG_MAX_DEG = 15.0
NPIX = 101

# --- Time selection ---
MIN_SUN_ALTITUDE_DEG = 20.0

# --- Frequency selection ---
FREQ_MIN_MHZ = 430.0
FREQ_MAX_MHZ = 460.0


# ============================================================================
# ANTENNA POSITION MAPPING
# ============================================================================

def load_antenna_positions(layout_path=None):
    """
    Load antenna positions from layout CSV.

    Returns:
        Dict mapping feng_idx -> {'snap': int, 'adc': int, 'x': float, 'y': float, 'z': float, 'row': str}
    """
    df = pd.read_csv(site_path("imaging_layout", override=layout_path))
    inputs = set(map(int, site_value("imaging_inputs").split(",")))
    positions = {}
    for _, row in df.iterrows():
        snap, adc = int(row['snap']), int(row['adc'])
        if int(row["feng_idx"]) in inputs:
            feng_idx = int(row['feng_idx'])
            positions[feng_idx] = {
                'snap': snap,
                'adc': adc,
                'x': float(row['x']),
                'y': float(row['y']),
                'z': float(row['z']),
                'row': str(row.get('row', '')),
            }
    return positions


def get_feng_idx(snap: int, adc: int, positions: dict) -> int:
    """Get feng_idx for a SNAP/ADC pair."""
    for feng_idx, info in positions.items():
        if info['snap'] == snap and info['adc'] == adc:
            return feng_idx
    raise ValueError(f"SNAP {snap} ADC {adc} not found in positions")


def format_baseline_label(feng_a: int, feng_b: int, positions: dict) -> str:
    """Create human-readable baseline label like 'S0A6->S0A9'."""
    info_a = positions[feng_a]
    info_b = positions[feng_b]
    return f"S{info_a['snap']}A{info_a['adc']}->S{info_b['snap']}A{info_b['adc']}"


def compute_baseline_enu(feng_a: int, feng_b: int, positions: dict) -> np.ndarray:
    """Compute baseline vector: position_b - position_a."""
    pos_a = np.array([positions[feng_a]['x'], positions[feng_a]['y'], positions[feng_a]['z']])
    pos_b = np.array([positions[feng_b]['x'], positions[feng_b]['y'], positions[feng_b]['z']])
    return pos_b - pos_a


# ============================================================================
# BASELINE CONFIGURATION FUNCTIONS
# ============================================================================

def get_ns_baselines(positions: dict) -> list[dict]:
    """
    Get North-South baselines only (reference to the opposite row).

    Returns:
        List of baseline dicts with keys: ref_feng_idx, target_feng_idx, baseline_enu, label
    """
    ref_feng_idx = int(site_value("imaging_ref"))
    targets = map(int, site_value("imaging_ns").split(","))

    baselines = []
    for target_feng_idx in targets:
        baseline_enu = compute_baseline_enu(ref_feng_idx, target_feng_idx, positions)
        label = format_baseline_label(ref_feng_idx, target_feng_idx, positions)
        baselines.append({
            'ref_feng_idx': ref_feng_idx,
            'target_feng_idx': target_feng_idx,
            'baseline_enu': baseline_enu,
            'label': label,
        })
    return baselines


def get_ns_outrigger_baselines(positions: dict) -> list[dict]:
    """
    Get NS baselines plus outrigger.

    Returns:
        List of baseline dicts
    """
    baselines = get_ns_baselines(positions)

    # Add outrigger baseline
    ref_feng_idx = int(site_value("imaging_ref"))
    outrigger_feng_idx = int(site_value("imaging_outrigger"))
    baseline_enu = compute_baseline_enu(ref_feng_idx, outrigger_feng_idx, positions)
    label = format_baseline_label(ref_feng_idx, outrigger_feng_idx, positions)
    baselines.append({
        'ref_feng_idx': ref_feng_idx,
        'target_feng_idx': outrigger_feng_idx,
        'baseline_enu': baseline_enu,
        'label': label,
    })
    return baselines


def get_all_unique_baselines(positions: dict) -> list[dict]:
    """
    Get all unique antenna pairs C(n,2).

    For each pair (i, j) where i < j by feng_idx:
    - Reference = antenna with lower feng_idx
    - Target = antenna with higher feng_idx

    Returns:
        List of baseline dicts
    """
    feng_indices = sorted(positions.keys())

    baselines = []
    for feng_a, feng_b in combinations(feng_indices, 2):
        # Convention: ref is lower feng_idx, target is higher
        ref_feng_idx = feng_a
        target_feng_idx = feng_b
        baseline_enu = compute_baseline_enu(ref_feng_idx, target_feng_idx, positions)
        label = format_baseline_label(ref_feng_idx, target_feng_idx, positions)
        baselines.append({
            'ref_feng_idx': ref_feng_idx,
            'target_feng_idx': target_feng_idx,
            'baseline_enu': baseline_enu,
            'label': label,
        })
    return baselines


# ============================================================================
# CALIBRATION AND WATERFALL GENERATION
# ============================================================================

def calibrate_baseline_with_waterfall(
    ref_feng_idx: int,
    target_feng_idx: int,
    baseline_enu: np.ndarray,
    label: str,
    freq_hz: np.ndarray,
    freq_mhz: np.ndarray,
    times_unix: np.ndarray,
    freq_mask: np.ndarray,
    output_dir: Path,
    data_cache: dict,
) -> dict:
    """
    Calibrate a single baseline and generate 4-panel waterfall.

    Args:
        ref_feng_idx, target_feng_idx: Input indices
        baseline_enu: Baseline vector (target - ref) in ENU meters
        label: Human-readable baseline label
        freq_hz, freq_mhz: Frequency arrays
        times_unix: Unix timestamps
        freq_mask: Boolean mask for good frequencies (RFI mask)
        output_dir: Directory to save waterfall plot
        data_cache: Dict with cached full visibility matrix

    Returns:
        Dict with calibration results and calibrated visibility
    """
    # Read visibility for this baseline
    vis = read_single_baseline(ref_feng_idx, target_feng_idx, data_cache)

    # Compute raw coherence
    coh_raw = np.nanmean(coherence_metric(vis, freq_mask))

    # Compute geometric phase toward Sun
    phi_geom = geometric_phase(freq_hz, times_unix, baseline_enu, source_enu_func=SUN)

    # Apply fringe-stop
    vis_fs = fringe_stop_single_baseline(
        vis, freq_hz, times_unix, baseline_enu,
        source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
    )
    coh_fs = np.nanmean(coherence_metric(vis_fs, freq_mask))

    # Time-average for delay fitting
    vis_fs_avg = np.nanmean(vis_fs, axis=0)

    # Fit delay and phase offset
    delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz, freq_mask)
    delay_ns = delay_s * 1e9
    phase_offset_deg = np.rad2deg(phase_offset_rad)

    # Apply delay correction with phase offset
    vis_cal = apply_delay_correction(
        vis_fs, freq_hz, delay_s, phase_offset_rad,
        apply_phase_offset=APPLY_PHASE_OFFSET
    )
    coh_cal = np.nanmean(coherence_metric(vis_cal, freq_mask))

    # Generate 4-panel waterfall
    waterfall_filename = f"waterfall_{label.replace('->', '_to_')}.png"
    waterfall_path = output_dir / waterfall_filename

    plot_phase_waterfall_4panel(
        vis_raw=vis,
        vis_fs=vis_fs,
        vis_delay_corrected=vis_cal,
        phi_geom=phi_geom,
        freq_mhz=freq_mhz,
        times_unix=times_unix,
        baseline_label=f"{label} | delay={delay_ns:.1f}ns",
        output_path=waterfall_path,
        freq_mask=freq_mask,
    )

    return {
        'label': label,
        'ref_feng_idx': ref_feng_idx,
        'target_feng_idx': target_feng_idx,
        'baseline_enu': baseline_enu,
        'delay_ns': delay_ns,
        'phase_offset_deg': phase_offset_deg,
        'coh_raw': coh_raw,
        'coh_fs': coh_fs,
        'coh_cal': coh_cal,
        'vis_calibrated': vis_cal,
    }


def read_single_baseline(ref_feng_idx: int, target_feng_idx: int, data_cache: dict) -> np.ndarray:
    """
    Extract single baseline visibility from cached data.

    The cache contains the full visibility matrix read in chunks.
    We need to extract V[ref, target] with proper conjugation.

    Args:
        ref_feng_idx, target_feng_idx: Input indices
        data_cache: Dict with 'vis_matrix' key containing (T, F, N, N) array

    Returns:
        Visibility array (T, F)
    """
    if 'baseline_vis' in data_cache:
        # Use pre-extracted baseline data
        key = (ref_feng_idx, target_feng_idx)
        if key in data_cache['baseline_vis']:
            return data_cache['baseline_vis'][key]
        # Try conjugate
        key_conj = (target_feng_idx, ref_feng_idx)
        if key_conj in data_cache['baseline_vis']:
            return np.conj(data_cache['baseline_vis'][key_conj])

    # Fallback: read directly
    raise KeyError(f"Baseline ({ref_feng_idx}, {target_feng_idx}) not in cache")


# ============================================================================
# DATA LOADING
# ============================================================================

def load_all_baselines_data(baselines: list[dict]) -> dict:
    """
    Read visibility data for all unique baselines.

    Returns dict with:
        - freq_mhz, freq_hz, times_unix: Common arrays
        - baseline_vis: Dict mapping (ref, target) -> visibility array
    """
    # Collect all unique pairs
    all_pairs = set()
    for bl in baselines:
        pair = (bl['ref_feng_idx'], bl['target_feng_idx'])
        all_pairs.add(pair)

    print(f"\n--- Loading data for {len(all_pairs)} unique baselines ---")

    # Group by reference antenna for efficient reading
    ref_to_targets = {}
    for ref, target in all_pairs:
        if ref not in ref_to_targets:
            ref_to_targets[ref] = []
        ref_to_targets[ref].append(target)

    baseline_vis = {}
    freq_mhz = None
    freq_hz = None
    times_unix = None

    for ref, targets in ref_to_targets.items():
        print(f"  Reading baselines from ref={ref} to targets={targets}")

        data = read_visibilities(
            base_path=POST_JAN27.base_path,
            base_str="2026-01-27-20:38:33",
            fmt=POST_JAN27,
            time_start=DATA_TIME_START,
            time_end=DATA_TIME_END,
            time_tz=DATA_TIME_TZ,
            ref=ref,
            targets=targets,
            verbose=False,
        )

        if freq_mhz is None:
            freq_mhz = data['freq_mhz']
            freq_hz = data['freq_hz']
            times_unix = data['time_unix']

        # Store each baseline
        for i, target in enumerate(targets):
            baseline_vis[(ref, target)] = data['vis'][:, :, i]

    print(f"  Data shape: ({len(times_unix)}, {len(freq_mhz)}) per baseline")
    print(f"  Frequency range: {freq_mhz[0]:.2f} - {freq_mhz[-1]:.2f} MHz")

    return {
        'freq_mhz': freq_mhz,
        'freq_hz': freq_hz,
        'times_unix': times_unix,
        'baseline_vis': baseline_vis,
    }


# ============================================================================
# IMAGING PIPELINE
# ============================================================================

def run_imaging_config(
    config_name: str,
    baselines: list[dict],
    data_cache: dict,
    output_dir: Path,
) -> dict:
    """
    Run imaging pipeline for a specific baseline configuration.

    Args:
        config_name: Configuration name (e.g., 'ns_only')
        baselines: List of baseline dicts
        data_cache: Cached visibility data
        output_dir: Output directory

    Returns:
        Dict with image and calibration results
    """
    print(f"\n{'='*80}")
    print(f"CONFIGURATION: {config_name}")
    print(f"{'='*80}")
    print(f"  Baselines: {len(baselines)}")

    # Create output directories
    config_dir = output_dir / config_name
    waterfalls_dir = config_dir / "waterfalls"
    waterfalls_dir.mkdir(parents=True, exist_ok=True)

    freq_mhz = data_cache['freq_mhz']
    freq_hz = data_cache['freq_hz']
    times_unix = data_cache['times_unix']

    # Build RFI mask
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)

    # Build imaging frequency mask
    imaging_freq_mask = (freq_mhz >= FREQ_MIN_MHZ) & (freq_mhz <= FREQ_MAX_MHZ)
    print(f"  Imaging band: {FREQ_MIN_MHZ:.0f}-{FREQ_MAX_MHZ:.0f} MHz ({np.sum(imaging_freq_mask)} channels)")

    # Calibrate each baseline and generate waterfalls
    print("\n--- Calibrating baselines ---")
    calibration_results = []
    vis_calibrated_list = []
    baseline_enu_list = []

    for i, bl in enumerate(baselines):
        print(f"  [{i+1}/{len(baselines)}] {bl['label']}")

        result = calibrate_baseline_with_waterfall(
            ref_feng_idx=bl['ref_feng_idx'],
            target_feng_idx=bl['target_feng_idx'],
            baseline_enu=bl['baseline_enu'],
            label=bl['label'],
            freq_hz=freq_hz,
            freq_mhz=freq_mhz,
            times_unix=times_unix,
            freq_mask=freq_mask,
            output_dir=waterfalls_dir,
            data_cache=data_cache,
        )

        print(f"       Delay: {result['delay_ns']:.2f} ns, Phase: {result['phase_offset_deg']:.1f} deg")
        print(f"       Coherence: raw={result['coh_raw']:.3f}, FS={result['coh_fs']:.3f}, cal={result['coh_cal']:.3f}")

        calibration_results.append(result)
        vis_calibrated_list.append(result['vis_calibrated'])
        baseline_enu_list.append(bl['baseline_enu'])

    # Stack calibrated visibilities
    vis_calibrated = np.stack(vis_calibrated_list, axis=2)  # (T, F, N_baseline)
    baselines_enu = np.array(baseline_enu_list)  # (N_baseline, 3)

    # Save calibration summary
    summary_df = pd.DataFrame([{
        'baseline': r['label'],
        'ref_feng_idx': r['ref_feng_idx'],
        'target_feng_idx': r['target_feng_idx'],
        'delay_ns': r['delay_ns'],
        'phase_offset_deg': r['phase_offset_deg'],
        'coh_raw': r['coh_raw'],
        'coh_fs': r['coh_fs'],
        'coh_cal': r['coh_cal'],
    } for r in calibration_results])
    summary_df.to_csv(config_dir / "calibration_summary.csv", index=False)
    print(f"\n  Saved calibration_summary.csv")

    # Select time window (Sun > 20 deg)
    times = unix_to_astropy_time(times_unix)
    sun_alt_deg, sun_az_deg = get_sun_altaz(times)
    time_mask = sun_alt_deg > MIN_SUN_ALTITUDE_DEG

    print(f"\n--- Time selection ---")
    print(f"  Sun altitude range: {sun_alt_deg.min():.1f} to {sun_alt_deg.max():.1f} deg")
    print(f"  Times with Sun > {MIN_SUN_ALTITUDE_DEG} deg: {np.sum(time_mask)}/{len(time_mask)}")

    # Prepare imaging data
    vis_for_image = vis_calibrated[time_mask][:, imaging_freq_mask, :]
    freq_for_image = freq_hz[imaging_freq_mask]
    sun_alt_for_image = np.deg2rad(sun_alt_deg[time_mask])
    sun_az_for_image = np.deg2rad(sun_az_deg[time_mask])

    print(f"\n--- Generating beamformer image ---")
    print(f"  Time samples: {np.sum(time_mask)}")
    print(f"  Frequencies: {np.sum(imaging_freq_mask)}")
    print(f"  Baselines: {len(baselines)}")

    # Generate image
    image, daz_deg, dalt_deg = make_altaz_image_real_fast(
        vis=vis_for_image,
        freq_hz=freq_for_image,
        baselines_enu=baselines_enu,
        target_alt_rad=sun_alt_for_image,
        target_az_rad=sun_az_for_image,
        ang_max_deg=ANG_MAX_DEG,
        npix=NPIX,
        fs_sign=FRINGE_STOP_SIGN,
        include_conjugates=False,
        verbose=True,
    )

    # Save individual image
    plot_beamformer_image_real(
        image=image,
        daz_deg=daz_deg,
        dalt_deg=dalt_deg,
        source_name="Sun",
        output_path=config_dir / f"sun_image_{config_name}.png",
        title="Image of Sun",
        subtitle=f"{config_name} ({len(baselines)} baselines)",
    )

    return {
        'image': image,
        'daz_deg': daz_deg,
        'dalt_deg': dalt_deg,
        'baselines_enu': baselines_enu,
        'calibration_results': calibration_results,
        'n_baselines': len(baselines),
        'n_time': np.sum(time_mask),
        'n_freq': np.sum(imaging_freq_mask),
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run extended Sun imaging pipeline."""
    output_dir = site_path("imaging_dir") / "sun_imaging_extended"
    layout_path = site_path("imaging_layout")

    print("=" * 80)
    print("EXTENDED SUN IMAGING PIPELINE")
    print("=" * 80)
    print(f"  Data: {DATA_TIME_START} to {DATA_TIME_END} ({DATA_TIME_TZ})")
    print(f"  Layout: {layout_path}")
    print(f"  Output: {output_dir}")
    print(f"  Fringe-stop sign: {FRINGE_STOP_SIGN}")
    print(f"  Apply phase offset: {APPLY_PHASE_OFFSET}")
    print(f"  Image grid: {NPIX}x{NPIX}, +/-{ANG_MAX_DEG} deg")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load antenna positions
    print("\n--- Loading antenna positions ---")
    positions = load_antenna_positions(layout_path)
    print(f"  Loaded {len(positions)} functional antennas:")
    for feng_idx, info in sorted(positions.items()):
        print(f"    feng_idx={feng_idx}: S{info['snap']}A{info['adc']} at ({info['x']:.3f}, {info['y']:.3f}, {info['z']:.3f}) [{info['row']}]")

    # Generate baseline configurations
    print("\n--- Generating baseline configurations ---")
    baselines_ns = get_ns_baselines(positions)
    baselines_ns_outrigger = get_ns_outrigger_baselines(positions)
    baselines_all = get_all_unique_baselines(positions)

    print(f"  NS only: {len(baselines_ns)} baselines")
    print(f"  NS + outrigger: {len(baselines_ns_outrigger)} baselines")
    print(f"  All unique pairs: {len(baselines_all)} baselines")

    # Collect all unique baselines for data loading
    all_baselines = []
    seen_pairs = set()
    for bl in baselines_all:  # baselines_all contains all pairs
        pair = (bl['ref_feng_idx'], bl['target_feng_idx'])
        if pair not in seen_pairs:
            all_baselines.append(bl)
            seen_pairs.add(pair)

    # Load all baseline data
    data_cache = load_all_baselines_data(all_baselines)

    # Run imaging for each configuration
    results = {}

    results['ns_only'] = run_imaging_config(
        config_name='ns_only',
        baselines=baselines_ns,
        data_cache=data_cache,
        output_dir=output_dir,
    )

    results['ns_outrigger'] = run_imaging_config(
        config_name='ns_outrigger',
        baselines=baselines_ns_outrigger,
        data_cache=data_cache,
        output_dir=output_dir,
    )

    results['all_baselines'] = run_imaging_config(
        config_name='all_baselines',
        baselines=baselines_all,
        data_cache=data_cache,
        output_dir=output_dir,
    )

    # Generate 3-panel comparison plot
    print("\n--- Generating comparison plot ---")
    daz = results['ns_only']['daz_deg']
    dalt = results['ns_only']['dalt_deg']

    # Custom 3-panel comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    configs = ['ns_only', 'ns_outrigger', 'all_baselines']
    labels = [
        f"NS Only\n({results['ns_only']['n_baselines']} baselines)",
        f"NS + Outrigger\n({results['ns_outrigger']['n_baselines']} baselines)",
        f"All Pairs\n({results['all_baselines']['n_baselines']} baselines)",
    ]

    # Find global colorscale
    all_abs_max = max(np.nanmax(np.abs(results[c]['image'])) for c in configs)
    vmin, vmax = -all_abs_max, all_abs_max

    extent = [daz[0], daz[-1], dalt[0], dalt[-1]]

    for ax, config, label in zip(axes, configs, labels):
        img = results[config]['image']
        im = ax.imshow(
            img,
            origin='lower',
            extent=extent,
            aspect='equal',
            cmap='RdBu_r',
            vmin=vmin,
            vmax=vmax,
        )

        # Mark peak
        peak_idx = np.unravel_index(np.nanargmax(img), img.shape)
        peak_alt = dalt[peak_idx[0]]
        peak_az = daz[peak_idx[1]]
        ax.plot(peak_az, peak_alt, 'k+', markersize=10, markeredgewidth=1.5)

        ax.set_xlabel('ΔAzimuth (°)', fontsize=11)
        ax.set_ylabel('ΔAltitude (°)', fontsize=11)
        ax.set_title(f"{label}\nPeak: ({peak_az:.1f}°, {peak_alt:.1f}°)", fontsize=10)

    # Colorbar
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.04)
    cbar.set_label('Brightness per pixel', fontsize=11)

    fig.suptitle('Sun Image Comparison - Different Baseline Configurations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'sun_image_comparison_3panel.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: sun_image_comparison_3panel.png")

    # Save all results to NPZ
    print("\n--- Saving results ---")
    np.savez(
        output_dir / 'results.npz',
        # Images
        image_ns_only=results['ns_only']['image'],
        image_ns_outrigger=results['ns_outrigger']['image'],
        image_all_baselines=results['all_baselines']['image'],
        daz_deg=daz,
        dalt_deg=dalt,
        # Baseline info
        baselines_ns_only=results['ns_only']['baselines_enu'],
        baselines_ns_outrigger=results['ns_outrigger']['baselines_enu'],
        baselines_all=results['all_baselines']['baselines_enu'],
        # Metadata
        n_baselines_ns=results['ns_only']['n_baselines'],
        n_baselines_ns_outrigger=results['ns_outrigger']['n_baselines'],
        n_baselines_all=results['all_baselines']['n_baselines'],
        # Settings
        fringe_stop_sign=FRINGE_STOP_SIGN,
        apply_phase_offset=APPLY_PHASE_OFFSET,
        ang_max_deg=ANG_MAX_DEG,
        npix=NPIX,
        freq_min_mhz=FREQ_MIN_MHZ,
        freq_max_mhz=FREQ_MAX_MHZ,
    )
    print(f"  Saved: results.npz")

    # Summary
    print("\n" + "=" * 80)
    print("IMAGING COMPLETE")
    print("=" * 80)

    for config in configs:
        r = results[config]
        img = r['image']
        peak_idx = np.unravel_index(np.argmax(img), img.shape)
        peak_alt = dalt[peak_idx[0]]
        peak_az = daz[peak_idx[1]]

        print(f"\n  {config.upper()}:")
        print(f"    Baselines: {r['n_baselines']}")
        print(f"    Image peak: ({peak_az:.1f}, {peak_alt:.1f}) deg")
        print(f"    Image range: {img.min():.3e} to {img.max():.3e}")

    print(f"\n  Output directory: {output_dir}")
    print("\n  Output files:")
    for f in sorted(output_dir.glob("**/*")):
        if f.is_file():
            rel_path = f.relative_to(output_dir)
            print(f"    {rel_path}")


if __name__ == "__main__":
    main()
