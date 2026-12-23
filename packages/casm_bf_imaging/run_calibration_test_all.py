#!/usr/bin/env python3
"""
Full calibration test for ALL baselines.

This script supports two calibration modes:

Category A (FIT_X_POSITIONS=False):
- Uses existing antenna positions from layout CSV
- Applies fringe-stop with sign=-1
- Fits delay and optionally phase offset
- Generates diagnostics in diagnostics/category_a/

Category B (FIT_X_POSITIONS=True):
- Fits x-positions by minimizing phase variance after fringe-stopping
- Uses fitted positions for calibration
- Generates diagnostics in diagnostics/category_b/ + score curves
- Optionally exports fitted layout to CSV
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities, POST_JAN27, load_antenna_layout, DEFAULT_RFI_MASK,
    fringe_stop_single_baseline, fit_delay_phase, apply_delay_correction,
    coherence_metric, format_input, SUN
)
from casm_imaging.calibration import (
    fit_x_position, fit_x_positions_all_baselines,
    export_layout, update_layout_x_positions,
    PositionFitResult,
)
from casm_imaging.diagnostics import (
    generate_position_fit_diagnostics,
)
from casm_imaging.utils import get_sun_altaz
from casm_imaging.utils.coordinates import unix_to_astropy_time


# ============================================================================
# CONFIGURATION
# ============================================================================

# --- Feature Toggles ---
FIT_X_POSITIONS = False       # Enable Category B (position fitting)
FIT_PHASE_OFFSET = True       # Include phase offset in delay calibration
EXPORT_FITTED_LAYOUT = True   # Export updated antenna positions (if FIT_X_POSITIONS=True)

# --- X-Position Fitting Parameters ---
X_SCAN_MIN = -4.0             # Default minimum x-position to scan (meters)
X_SCAN_MAX = +4.0             # Default maximum x-position to scan (meters)
X_SCAN_STEP = 0.05            # Default step size (meters)
X_FIT_METRIC = "circvar"      # Metric: "circvar" or "stdev"

# --- Data Selection ---
DATA_TIME_START = "2026-01-31T12:00"
DATA_TIME_END = "2026-01-31T12:30"
DATA_TIME_TZ = "America/Los_Angeles"

# --- Fringe-Stop ---
FRINGE_STOP_SIGN = -1  # Verified correct sign


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def wrap_phase(phase):
    """Wrap phase to [-pi, pi]."""
    return np.angle(np.exp(1j * phase))


def compute_phase_stats(vis, freq_mask):
    """Compute mean and std of phase after time-averaging."""
    vis_avg = np.nanmean(vis, axis=0)
    phase = np.angle(vis_avg[freq_mask])
    return np.rad2deg(np.nanmean(phase)), np.rad2deg(np.nanstd(phase))


def create_diagnostic_plot(
    baseline_label,
    freq_mhz,
    times_unix,
    vis_raw,
    vis_fs,
    vis_cal,
    freq_mask,
    delay_ns,
    coh_raw,
    coh_fs,
    coh_cal,
    output_path,
    fitted_x=None,
    original_x=None,
    baseline_enu=None,
):
    """Create 6-panel diagnostic plot for a single baseline."""

    # Convert delay to distance in meters: d = c * t
    C_LIGHT = 299_792_458.0  # m/s
    delay_m = delay_ns * 1e-9 * C_LIGHT

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 4, figure=fig, hspace=0.3, wspace=0.3)

    # Convert times to hours from start
    t0 = times_unix[0]
    times_hr = (times_unix - t0) / 3600.0

    # Panel 1: Raw phase waterfall
    ax1 = fig.add_subplot(gs[0, 0])
    phase_raw = np.angle(vis_raw)
    im1 = ax1.imshow(
        phase_raw.T,
        aspect='auto',
        origin='lower',
        extent=[times_hr[0], times_hr[-1], freq_mhz[0], freq_mhz[-1]],
        cmap='RdBu',
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Frequency (MHz)')
    ax1.set_title('Raw Phase')
    plt.colorbar(im1, ax=ax1, label='Phase (rad)')

    # Panel 2: Post-FS phase waterfall
    ax2 = fig.add_subplot(gs[0, 1])
    phase_fs = np.angle(vis_fs)
    im2 = ax2.imshow(
        phase_fs.T,
        aspect='auto',
        origin='lower',
        extent=[times_hr[0], times_hr[-1], freq_mhz[0], freq_mhz[-1]],
        cmap='RdBu',
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Frequency (MHz)')
    fs_title = f'Post Fringe-Stop (sign={FRINGE_STOP_SIGN:+d})'
    if fitted_x is not None and original_x is not None:
        fs_title += f'\nx: {original_x:.3f} -> {fitted_x:.3f} m'
    elif fitted_x is not None:
        fs_title += f'\nx={fitted_x:.3f} m'
    ax2.set_title(fs_title)
    plt.colorbar(im2, ax=ax2, label='Phase (rad)')

    # Panel 3: Post-calibration phase waterfall
    ax3 = fig.add_subplot(gs[0, 2])
    phase_cal = np.angle(vis_cal)
    im3 = ax3.imshow(
        phase_cal.T,
        aspect='auto',
        origin='lower',
        extent=[times_hr[0], times_hr[-1], freq_mhz[0], freq_mhz[-1]],
        cmap='RdBu',
        vmin=-np.pi,
        vmax=np.pi,
    )
    ax3.set_xlabel('Time (hours)')
    ax3.set_ylabel('Frequency (MHz)')
    ax3.set_title('Post Full Calibration')
    plt.colorbar(im3, ax=ax3, label='Phase (rad)')

    # Panel 4: Coherence vs time
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.plot(times_hr, coh_raw, 'b-', alpha=0.6, label='Raw')
    ax4.plot(times_hr, coh_fs, 'g-', alpha=0.8, label='Post-FS')
    ax4.plot(times_hr, coh_cal, 'r-', linewidth=2, label='Post-Cal')
    ax4.set_xlabel('Time (hours)')
    ax4.set_ylabel('Coherence')
    ax4.set_title('Coherence vs Time')
    ax4.legend(loc='best')
    ax4.set_ylim(0, 1)
    ax4.grid(True, alpha=0.3)

    # Panel 5: Time-averaged phase vs frequency (post-FS)
    ax5 = fig.add_subplot(gs[1, :2])
    vis_fs_avg = np.nanmean(vis_fs, axis=0)
    phase_fs_avg = np.unwrap(np.angle(vis_fs_avg))

    # Highlight good frequencies
    ax5.scatter(freq_mhz[~freq_mask], np.rad2deg(phase_fs_avg[~freq_mask]),
                c='gray', s=5, alpha=0.3, label='Masked')
    ax5.scatter(freq_mhz[freq_mask], np.rad2deg(phase_fs_avg[freq_mask]),
                c='blue', s=10, alpha=0.7, label='Good')

    # Show linear fit
    freq_good = freq_mhz[freq_mask]
    phase_good = phase_fs_avg[freq_mask]
    if len(freq_good) > 10:
        coeffs = np.polyfit(freq_good, phase_good, 1)
        fit_line = np.polyval(coeffs, freq_mhz)
        ax5.plot(freq_mhz, np.rad2deg(fit_line), 'r-', linewidth=2,
                 label=f'Fit: delay={delay_ns:.2f} ns')

    ax5.set_xlabel('Frequency (MHz)')
    ax5.set_ylabel('Phase (degrees)')
    ax5.set_title('Time-Averaged Phase (Post-FS, Unwrapped)')
    ax5.legend(loc='best')
    ax5.grid(True, alpha=0.3)

    # Panel 6: Time-averaged phase vs frequency (post-Cal)
    ax6 = fig.add_subplot(gs[1, 2:])
    vis_cal_avg = np.nanmean(vis_cal, axis=0)
    phase_cal_avg = np.angle(vis_cal_avg)

    ax6.scatter(freq_mhz[~freq_mask], np.rad2deg(phase_cal_avg[~freq_mask]),
                c='gray', s=5, alpha=0.3, label='Masked')
    ax6.scatter(freq_mhz[freq_mask], np.rad2deg(phase_cal_avg[freq_mask]),
                c='green', s=10, alpha=0.7, label='Good')

    # Show mean and std
    phase_cal_good = phase_cal_avg[freq_mask]
    mean_deg = np.rad2deg(np.nanmean(phase_cal_good))
    std_deg = np.rad2deg(np.nanstd(phase_cal_good))
    ax6.axhline(mean_deg, color='red', linestyle='--',
                label=f'Mean: {mean_deg:.1f} +/- {std_deg:.1f} deg')

    ax6.set_xlabel('Frequency (MHz)')
    ax6.set_ylabel('Phase (degrees)')
    ax6.set_title('Time-Averaged Phase (Post-Cal, Wrapped)')
    ax6.legend(loc='best')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(-180, 180)

    # Suptitle
    mode = "Category B (Position Fit)" if FIT_X_POSITIONS else "Category A (Fixed Layout)"

    # Build title with x-position info for Category B
    if FIT_X_POSITIONS and fitted_x is not None and original_x is not None:
        x_info = f'X-position: {original_x:.3f} -> {fitted_x:.3f} m | '
    else:
        x_info = ''

    fig.suptitle(
        f'Calibration Diagnostics: {baseline_label} [{mode}]\n'
        f'{x_info}Delay: {delay_ns:.2f} ns ({delay_m:.3f} m) | '
        f'Coherence: raw={np.nanmean(coh_raw):.3f}, FS={np.nanmean(coh_fs):.3f}, cal={np.nanmean(coh_cal):.3f}',
        fontsize=14, fontweight='bold'
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def run_category_a(vis_all, freq_hz, freq_mhz, times_unix, baselines, freq_mask, output_dir):
    """
    Category A: Use existing layout, fit delays only.
    """
    print("\n" + "=" * 80)
    print("CATEGORY A: Fixed Layout Calibration")
    print("=" * 80)

    results = []

    for i, baseline in enumerate(baselines):
        target_feng_idx = baseline['target_feng_idx']
        baseline_enu = baseline['baseline_enu']
        label = baseline['label']

        print(f"\n[{i+1}/{len(baselines)}] Processing baseline: {label}")
        print(f"  Baseline ENU: ({baseline_enu[0]:.3f}, {baseline_enu[1]:.3f}, {baseline_enu[2]:.3f}) m")

        # Extract this baseline
        vis = vis_all[:, :, i]

        # Compute raw coherence
        coh_raw = coherence_metric(vis, freq_mask)

        # Apply fringe-stop
        vis_fs = fringe_stop_single_baseline(
            vis, freq_hz, times_unix, baseline_enu,
            source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
        )
        coh_fs = coherence_metric(vis_fs, freq_mask)

        # Time-average for delay fitting
        vis_fs_avg = np.nanmean(vis_fs, axis=0)

        # Fit delay and phase offset
        delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz, freq_mask)
        delay_ns = delay_s * 1e9
        phase_offset_deg = np.rad2deg(phase_offset_rad)

        print(f"  Fitted delay: {delay_ns:.3f} ns")
        print(f"  Fitted phase offset: {phase_offset_deg:.1f} deg")

        # Apply calibration
        vis_cal = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset_rad,
            apply_phase_offset=FIT_PHASE_OFFSET
        )
        coh_cal = coherence_metric(vis_cal, freq_mask)

        # Compute phase statistics
        mean_phase_deg, std_phase_deg = compute_phase_stats(vis_cal, freq_mask)

        print(f"  Coherence: raw={np.nanmean(coh_raw):.4f}, FS={np.nanmean(coh_fs):.4f}, cal={np.nanmean(coh_cal):.4f}")

        # Store results
        results.append({
            'label': label,
            'target_feng_idx': target_feng_idx,
            'baseline_enu': baseline_enu,
            'delay_ns': delay_ns,
            'phase_offset_deg': phase_offset_deg,
            'coh_raw': np.nanmean(coh_raw),
            'coh_fs': np.nanmean(coh_fs),
            'coh_cal': np.nanmean(coh_cal),
            'mean_phase_deg': mean_phase_deg,
            'std_phase_deg': std_phase_deg,
        })

        # Create diagnostic plot
        plot_path = output_dir / f"calibration_{label.replace('->', '_to_')}.png"
        create_diagnostic_plot(
            label, freq_mhz, times_unix,
            vis, vis_fs, vis_cal,
            freq_mask, delay_ns,
            coh_raw, coh_fs, coh_cal,
            plot_path, baseline_enu=baseline_enu,
        )
        print(f"  Saved: {plot_path.name}")

    return results


def run_category_b(vis_all, freq_hz, freq_mhz, times_unix, times_astropy, baselines, freq_mask, output_dir, layout):
    """
    Category B: Fit x-positions, then calibrate.
    """
    print("\n" + "=" * 80)
    print("CATEGORY B: Position Fitting Calibration")
    print("=" * 80)

    # First, fit x-positions for all baselines
    print("\n--- Phase 1: Fitting X-Positions ---")

    position_results = fit_x_positions_all_baselines(
        vis_all=vis_all,
        freq_hz=freq_hz,
        times=times_astropy,
        baselines=baselines,
        source_enu_func=SUN,
        freq_mask=freq_mask,
        fringe_stop_sign=FRINGE_STOP_SIGN,
        x_scan_min=X_SCAN_MIN,
        x_scan_max=X_SCAN_MAX,
        x_scan_step=X_SCAN_STEP,
        x_scan_overrides={int(site_value("imaging_outrigger")): {"x_min": -7.0, "x_max": 7.0}},
        metric=X_FIT_METRIC,
        verbose=True,
    )

    # Generate position fit diagnostics
    print("\n--- Generating Position Fit Diagnostics ---")
    position_diag_dir = output_dir / "position_fit"
    ref_feng_idx = baselines[0]['ref_feng_idx']

    generate_position_fit_diagnostics(
        vis_all=vis_all,
        freq_hz=freq_hz,
        freq_mhz=freq_mhz,
        times=times_astropy,
        times_unix=times_unix,
        baselines=baselines,
        results=position_results,
        output_dir=position_diag_dir,
        ref_feng_idx=ref_feng_idx,
        source_enu_func=SUN,
        fringe_stop_sign=FRINGE_STOP_SIGN,
        freq_mask=freq_mask,
        metric_name=X_FIT_METRIC,
    )

    # Build fitted x-positions dict
    fitted_x = {}
    for feng_idx, result in position_results.items():
        x = result.best_x_parabola if result.parabola_fit_success else result.best_x
        fitted_x[feng_idx] = x

    # Export fitted layout if requested
    if EXPORT_FITTED_LAYOUT:
        export_path = output_dir / "fitted_layout.csv"
        export_layout(layout, export_path, fitted_x=fitted_x)

    # Now run calibration with fitted positions
    print("\n--- Phase 2: Calibration with Fitted Positions ---")

    results = []

    for i, baseline in enumerate(baselines):
        target_feng_idx = baseline['target_feng_idx']
        baseline_enu = baseline['baseline_enu'].copy()
        label = baseline['label']

        # Store original x-position before updating
        original_x = baseline_enu[0]

        # Use fitted x-position
        if target_feng_idx in fitted_x:
            baseline_enu[0] = fitted_x[target_feng_idx]

        pos_result = position_results.get(target_feng_idx)
        fitted_x_value = fitted_x.get(target_feng_idx)

        print(f"\n[{i+1}/{len(baselines)}] Processing baseline: {label}")
        print(f"  X-position: {original_x:.3f} -> {fitted_x_value:.3f} m" if fitted_x_value else "  (using original x)")
        print(f"  Baseline ENU: ({baseline_enu[0]:.3f}, {baseline_enu[1]:.3f}, {baseline_enu[2]:.3f}) m")

        # Extract this baseline
        vis = vis_all[:, :, i]

        # Compute raw coherence
        coh_raw = coherence_metric(vis, freq_mask)

        # Apply fringe-stop with fitted baseline
        vis_fs = fringe_stop_single_baseline(
            vis, freq_hz, times_unix, baseline_enu,
            source_enu_func=SUN, sign=FRINGE_STOP_SIGN,
        )
        coh_fs = coherence_metric(vis_fs, freq_mask)

        # Use delay from position fit result, or fit again
        if pos_result is not None:
            delay_s = pos_result.best_delay_s
            phase_offset_rad = pos_result.best_phase_offset_rad
        else:
            vis_fs_avg = np.nanmean(vis_fs, axis=0)
            delay_s, phase_offset_rad = fit_delay_phase(vis_fs_avg, freq_hz, freq_mask)

        delay_ns = delay_s * 1e9
        phase_offset_deg = np.rad2deg(phase_offset_rad)

        print(f"  Delay: {delay_ns:.3f} ns")
        print(f"  Phase offset: {phase_offset_deg:.1f} deg")

        # Apply calibration
        vis_cal = apply_delay_correction(
            vis_fs, freq_hz, delay_s, phase_offset_rad,
            apply_phase_offset=FIT_PHASE_OFFSET
        )
        coh_cal = coherence_metric(vis_cal, freq_mask)

        # Compute phase statistics
        mean_phase_deg, std_phase_deg = compute_phase_stats(vis_cal, freq_mask)

        print(f"  Coherence: raw={np.nanmean(coh_raw):.4f}, FS={np.nanmean(coh_fs):.4f}, cal={np.nanmean(coh_cal):.4f}")

        # Store results
        results.append({
            'label': label,
            'target_feng_idx': target_feng_idx,
            'baseline_enu': baseline_enu,
            'original_x': original_x,
            'fitted_x': fitted_x_value,
            'delay_ns': delay_ns,
            'phase_offset_deg': phase_offset_deg,
            'coh_raw': np.nanmean(coh_raw),
            'coh_fs': np.nanmean(coh_fs),
            'coh_cal': np.nanmean(coh_cal),
            'mean_phase_deg': mean_phase_deg,
            'std_phase_deg': std_phase_deg,
        })

        # Create diagnostic plot
        plot_path = output_dir / f"calibration_{label.replace('->', '_to_')}.png"
        create_diagnostic_plot(
            label, freq_mhz, times_unix,
            vis, vis_fs, vis_cal,
            freq_mask, delay_ns,
            coh_raw, coh_fs, coh_cal,
            plot_path,
            fitted_x=fitted_x_value,
            original_x=original_x,
            baseline_enu=baseline_enu,
        )
        print(f"  Saved: {plot_path.name}")

    return results


def print_summary_table(results, category_name):
    """Print formatted summary table."""
    # Convert delay to meters
    C_LIGHT = 299_792_458.0  # m/s

    print("\n" + "=" * 140)
    print(f"CALIBRATION SUMMARY TABLE - {category_name}")
    print("=" * 140)

    # Check if this is Category B (has fitted_x values)
    has_position_fit = any(r.get('fitted_x') is not None for r in results)

    if has_position_fit:
        header = (
            f"{'Baseline':<20} {'Old X':>10} {'New X':>10} {'Delay (ns)':>12} {'Delay (m)':>12} "
            f"{'Coh Raw':>10} {'Coh FS':>10} {'Coh Cal':>10} {'Phase Std':>10}"
        )
    else:
        header = (
            f"{'Baseline':<20} {'Delay (ns)':>12} {'Delay (m)':>12} "
            f"{'Coh Raw':>10} {'Coh FS':>10} {'Coh Cal':>10} {'Phase Std':>10}"
        )
    print(header)
    print("-" * 140)

    for r in results:
        delay_m = r['delay_ns'] * 1e-9 * C_LIGHT
        if has_position_fit:
            old_x_str = f"{r.get('original_x', np.nan):>10.3f}" if r.get('original_x') is not None else f"{'---':>10}"
            new_x_str = f"{r.get('fitted_x', np.nan):>10.3f}" if r.get('fitted_x') is not None else f"{'---':>10}"
            print(
                f"{r['label']:<20} {old_x_str} {new_x_str} {r['delay_ns']:>12.3f} {delay_m:>12.3f} "
                f"{r['coh_raw']:>10.4f} {r['coh_fs']:>10.4f} {r['coh_cal']:>10.4f} {r['std_phase_deg']:>10.1f}"
            )
        else:
            print(
                f"{r['label']:<20} {r['delay_ns']:>12.3f} {delay_m:>12.3f} "
                f"{r['coh_raw']:>10.4f} {r['coh_fs']:>10.4f} {r['coh_cal']:>10.4f} {r['std_phase_deg']:>10.1f}"
            )

    print("-" * 140)

    # Compute averages
    avg_coh_raw = np.mean([r['coh_raw'] for r in results])
    avg_coh_fs = np.mean([r['coh_fs'] for r in results])
    avg_coh_cal = np.mean([r['coh_cal'] for r in results])
    avg_std_phase = np.mean([r['std_phase_deg'] for r in results])

    if has_position_fit:
        print(
            f"{'AVERAGE':<20} {'':>10} {'':>10} {'':>12} {'':>12} "
            f"{avg_coh_raw:>10.4f} {avg_coh_fs:>10.4f} {avg_coh_cal:>10.4f} {avg_std_phase:>10.1f}"
        )
    else:
        print(
            f"{'AVERAGE':<20} {'':>12} {'':>12} "
            f"{avg_coh_raw:>10.4f} {avg_coh_fs:>10.4f} {avg_coh_cal:>10.4f} {avg_std_phase:>10.1f}"
        )
    print("=" * 140)


def main():
    """Run calibration test."""

    mode_str = "Category B (Position Fitting)" if FIT_X_POSITIONS else "Category A (Fixed Layout)"
    print("=" * 80)
    print(f"CALIBRATION TEST - {mode_str}")
    print("=" * 80)
    print(f"  FIT_X_POSITIONS = {FIT_X_POSITIONS}")
    print(f"  FIT_PHASE_OFFSET = {FIT_PHASE_OFFSET}")
    print(f"  FRINGE_STOP_SIGN = {FRINGE_STOP_SIGN}")
    if FIT_X_POSITIONS:
        print(f"  X_SCAN_RANGE = [{X_SCAN_MIN}, {X_SCAN_MAX}] m, step={X_SCAN_STEP} m")
        print(f"  X_FIT_METRIC = {X_FIT_METRIC}")
        print(f"  EXPORT_FITTED_LAYOUT = {EXPORT_FITTED_LAYOUT}")

    # Output directory based on category
    category_name = "category_b" if FIT_X_POSITIONS else "category_a"
    output_dir = site_path("imaging_dir") / "calibration_test_all" / category_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load antenna layout (functional only)
    print("\nLoading antenna layout...")
    layout = load_antenna_layout(site_path("imaging_layout"), functional_only=True)
    print(f"Loaded {len(layout)} functional antennas")

    ref_feng_idx = int(site_value("imaging_ref"))
    baselines = layout.get_baselines(ref_feng_idx=ref_feng_idx)
    print(f"Found {len(baselines)} baselines from reference antenna {format_input(ref_feng_idx)}")

    # Read visibility data
    print(f"\nReading visibility data ({DATA_TIME_START} to {DATA_TIME_END} {DATA_TIME_TZ})...")
    target_indices = [b['target_feng_idx'] for b in baselines]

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

    print(f"\nData loaded: {vis_all.shape}")
    print(f"Frequency range: {freq_mhz[0]:.2f} - {freq_mhz[-1]:.2f} MHz")
    print(f"Time samples: {len(times_unix)}")

    # Convert to astropy Time
    times_astropy = unix_to_astropy_time(times_unix)

    # Build RFI mask
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)
    n_good = np.sum(freq_mask)
    print(f"\nRFI mask: {n_good}/{len(freq_mhz)} good channels ({100*n_good/len(freq_mhz):.1f}%)")

    # Run appropriate category
    if FIT_X_POSITIONS:
        results = run_category_b(
            vis_all, freq_hz, freq_mhz, times_unix, times_astropy,
            baselines, freq_mask, output_dir, layout
        )
    else:
        results = run_category_a(
            vis_all, freq_hz, freq_mhz, times_unix,
            baselines, freq_mask, output_dir
        )

    # Print summary table
    print_summary_table(results, category_name.upper())

    # Save results to NPZ
    results_path = output_dir / "calibration_results.npz"
    np.savez(
        results_path,
        labels=[r['label'] for r in results],
        target_feng_indices=[r['target_feng_idx'] for r in results],
        delays_ns=[r['delay_ns'] for r in results],
        phase_offsets_deg=[r['phase_offset_deg'] for r in results],
        coherence_raw=[r['coh_raw'] for r in results],
        coherence_fs=[r['coh_fs'] for r in results],
        coherence_cal=[r['coh_cal'] for r in results],
        mean_phase_deg=[r['mean_phase_deg'] for r in results],
        std_phase_deg=[r['std_phase_deg'] for r in results],
        fitted_x=[r.get('fitted_x', np.nan) for r in results],
        ref_feng_idx=ref_feng_idx,
        sign=FRINGE_STOP_SIGN,
        category=category_name,
        fit_phase_offset=FIT_PHASE_OFFSET,
    )
    print(f"\nResults saved to: {results_path}")

    # Final summary
    avg_coh_cal = np.mean([r['coh_cal'] for r in results])
    avg_std_phase = np.mean([r['std_phase_deg'] for r in results])

    print("\n" + "=" * 80)
    print("CALIBRATION COMPLETE")
    print("=" * 80)
    print(f"Mode: {mode_str}")
    print(f"Baselines processed: {len(results)}")
    print(f"Output directory: {output_dir}")
    print(f"Average coherence after calibration: {avg_coh_cal:.4f}")
    print(f"Average phase std after calibration: {avg_std_phase:.1f} deg")


if __name__ == "__main__":
    main()
