#!/usr/bin/env python3
"""
Run full diagnostic pipeline for CASM visibility data.

This script:
1. Loads antenna layout from the configured imaging CSV
2. Reads Jan 31 2026 visibility data (3AM-6PM PT)
3. Applies RFI mask (430-462 MHz)
4. Fringe-stops each baseline toward Sun
5. Fits delays per baseline
6. Generates diagnostic plots for all baselines

Usage:
    python run_diagnostics.py

Output:
    diagnostics/
    ├── waterfalls/waterfall_<baseline>.png
    ├── phase_vs_freq/phase_<baseline>.png
    ├── time_diagnostics_<baseline>.png
    ├── delay_spectrum.png
    ├── coherence_summary.png
    └── diagnostics_summary.npz
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities,
    POST_JAN27,
    load_antenna_layout,
    DEFAULT_RFI_MASK,
)
from casm_imaging.diagnostics import (
    generate_all_diagnostics,
    save_diagnostics_summary,
)


def main():
    """Run the full diagnostic pipeline."""

    # === Configuration ===
    DATA_PATH = POST_JAN27.base_path
    BASE_STR = "2026-01-27-20:38:33"
    LAYOUT_FILE = site_path("imaging_layout")
    OUTPUT_DIR = Path(__file__).parent / "diagnostics"

    # Time range: Jan 31 2026, 3AM-6PM PT
    TIME_START = "2026-01-31T03:00"
    TIME_END = "2026-01-31T18:00"
    TIME_TZ = "America/Los_Angeles"

    REF_FENG_IDX = int(site_value("imaging_ref"))

    # Fringe-stop sign (default -1, can be changed)
    FS_SIGN = -1

    print("=" * 60)
    print("CASM Visibility Diagnostics Pipeline")
    print("=" * 60)
    print()

    # === Step 1: Load antenna layout ===
    print("Step 1: Loading antenna layout...")
    layout = load_antenna_layout(LAYOUT_FILE, functional_only=True)
    print(f"  Loaded {len(layout)} functional antennas")

    # Get baselines from reference
    baselines = layout.get_baselines(ref_feng_idx=REF_FENG_IDX)
    print(f"  Reference antenna: feng_idx={REF_FENG_IDX}")
    print(f"  Number of baselines: {len(baselines)}")
    print()

    # Get target feng indices
    targets = [bl["target_feng_idx"] for bl in baselines]

    # === Step 2: Read visibility data ===
    print("Step 2: Reading visibility data...")
    print(f"  Data path: {DATA_PATH}")
    print(f"  Base string: {BASE_STR}")
    print(f"  Time range: {TIME_START} to {TIME_END} ({TIME_TZ})")
    print()

    data = read_visibilities(
        base_path=DATA_PATH,
        base_str=BASE_STR,
        fmt=POST_JAN27,
        time_start=TIME_START,
        time_end=TIME_END,
        time_tz=TIME_TZ,
        ref=REF_FENG_IDX,
        targets=targets,
        verbose=True,
    )

    vis = data["vis"]
    freq_mhz = data["freq_mhz"]
    freq_hz = data["freq_hz"]
    times_unix = data["time_unix"]

    print()
    print(f"  Visibility shape: {vis.shape}")
    print(f"  Frequency range: {freq_mhz[0]:.1f} - {freq_mhz[-1]:.1f} MHz")
    print(f"  Time samples: {len(times_unix)}")
    print()

    # === Step 3: Create RFI mask ===
    print("Step 3: Creating RFI mask...")
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)
    n_good = np.sum(freq_mask)
    n_total = len(freq_mask)
    print(f"  Good frequencies: {n_good}/{n_total} ({100*n_good/n_total:.1f}%)")
    print(f"  Freq range after mask: {freq_mhz[freq_mask][0]:.1f} - {freq_mhz[freq_mask][-1]:.1f} MHz")
    print()

    # === Step 4: Generate diagnostics ===
    print("Step 4: Generating diagnostic plots...")
    print(f"  Output directory: {OUTPUT_DIR}")
    print()

    results = generate_all_diagnostics(
        vis_all=vis,
        freq_hz=freq_hz,
        freq_mhz=freq_mhz,
        times_unix=times_unix,
        baselines=baselines,
        output_dir=OUTPUT_DIR,
        source_enu_func=None,  # Default: Sun
        freq_mask=freq_mask,
        fringe_stop_sign=FS_SIGN,
        verbose=True,
    )

    # === Step 5: Save summary ===
    print()
    print("Step 5: Saving diagnostics summary...")
    save_diagnostics_summary(
        results=results,
        output_path=OUTPUT_DIR / "diagnostics_summary.npz",
    )

    # === Summary ===
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    print(f"{'Baseline':<25} {'Delay (ns)':>12} {'Coh RAW':>10} {'Coh FS':>10} {'Coh Delay':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r.label:<25} {r.delay_ns:>12.3f} {r.coherence_raw_mean:>10.3f} "
              f"{r.coherence_fs_mean:>10.3f} {r.coherence_delay_mean:>10.3f}")

    print()
    print(f"Output files saved to: {OUTPUT_DIR}")
    print()

    # List output files
    print("Generated files:")
    for f in sorted(OUTPUT_DIR.rglob("*.png")):
        print(f"  {f.relative_to(OUTPUT_DIR)}")
    print(f"  diagnostics_summary.npz")
    print()
    print("Done!")


if __name__ == "__main__":
    main()
