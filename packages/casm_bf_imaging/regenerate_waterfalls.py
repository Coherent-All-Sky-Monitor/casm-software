#!/usr/bin/env python3
"""
Regenerate only the waterfall plots (without re-reading all data).

This script re-reads the visibility data and generates new waterfall plots
with updated styling.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from casm_io.site import site_path, site_value
from casm_imaging import (
    read_visibilities,
    POST_JAN27,
    load_antenna_layout,
    DEFAULT_RFI_MASK,
)
from casm_imaging.calibration.fringe_stop import geometric_phase, fringe_stop_single_baseline
from casm_imaging.calibration.delay_fit import fit_delay_phase, apply_delay_correction
from casm_imaging.diagnostics.waterfall import plot_phase_waterfall_4panel


def main():
    # Configuration
    DATA_PATH = POST_JAN27.base_path
    BASE_STR = "2026-01-27-20:38:33"
    LAYOUT_FILE = site_path("imaging_layout")
    OUTPUT_DIR = Path(__file__).parent / "diagnostics" / "waterfalls"

    TIME_START = "2026-01-31T03:00"
    TIME_END = "2026-01-31T18:00"
    TIME_TZ = "America/Los_Angeles"
    REF_FENG_IDX = int(site_value("imaging_ref"))
    FS_SIGN = -1

    print("Regenerating waterfall plots with RdBu colormap...")
    print()

    # Load layout
    layout = load_antenna_layout(LAYOUT_FILE, functional_only=True)
    baselines = layout.get_baselines(ref_feng_idx=REF_FENG_IDX)
    targets = [bl["target_feng_idx"] for bl in baselines]

    print(f"Loading visibility data...")
    data = read_visibilities(
        base_path=DATA_PATH,
        base_str=BASE_STR,
        fmt=POST_JAN27,
        time_start=TIME_START,
        time_end=TIME_END,
        time_tz=TIME_TZ,
        ref=REF_FENG_IDX,
        targets=targets,
        verbose=False,
    )

    vis = data["vis"]
    freq_mhz = data["freq_mhz"]
    freq_hz = data["freq_hz"]
    times_unix = data["time_unix"]

    # RFI mask
    freq_mask = DEFAULT_RFI_MASK.build_mask(freq_mhz)

    print(f"Regenerating {len(baselines)} waterfall plots...")
    print()

    from casm_imaging.sources import SUN

    for i, bl in enumerate(baselines):
        vis_raw = vis[:, :, i]
        baseline_enu = bl["baseline_enu"]
        label = bl["label"]
        safe_label = label.replace("->", "_to_").replace(" ", "_")

        print(f"  [{i+1}/{len(baselines)}] {label}")

        # Compute geometric phase
        phi_geom = geometric_phase(freq_hz, times_unix, baseline_enu, SUN)

        # Fringe-stop
        vis_fs = fringe_stop_single_baseline(
            vis_raw, freq_hz, times_unix, baseline_enu, SUN, sign=FS_SIGN
        )

        # Fit delay
        vis_fs_masked = vis_fs[:, freq_mask]
        freq_hz_masked = freq_hz[freq_mask]
        vis_fs_avg = np.nanmean(vis_fs_masked, axis=0)
        delay_s, phase_offset = fit_delay_phase(vis_fs_avg, freq_hz_masked)

        # Apply delay and phase offset correction
        vis_delay = apply_delay_correction(vis_fs, freq_hz, delay_s, phase_offset)

        # Generate waterfall plot
        plot_phase_waterfall_4panel(
            vis_raw=vis_raw,
            vis_fs=vis_fs,
            vis_delay_corrected=vis_delay,
            phi_geom=phi_geom,
            freq_mhz=freq_mhz,
            times_unix=times_unix,
            baseline_label=label,
            output_path=OUTPUT_DIR / f"waterfall_{safe_label}.png",
            freq_mask=freq_mask,
        )

    print()
    print(f"Done! Waterfall plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
