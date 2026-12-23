#!/usr/bin/env python3
"""
Make phased sum image of a celestial source.

This script provides a simple interface to generate beamformer images
from CASM visibility data.

Usage:
    # Sun image (daytime)
    python make_image.py --source sun --start "2026-01-31T10:00" --end "2026-01-31T14:00"

    # Cas A image (nighttime)
    python make_image.py --source casa --start "2026-01-31T03:00" --end "2026-01-31T06:00"

    # Tau A (Crab) image
    python make_image.py --source taua --start "2026-01-31T04:00" --end "2026-01-31T07:00"

Options:
    --source: Source to image (sun, casa, taua)
    --start: Start time in Pacific time (ISO format)
    --end: End time in Pacific time (ISO format)
    --output: Output directory (default: images/)
    --fov: Field of view half-width in degrees (default: 15)
    --npix: Image resolution in pixels (default: 101)
    --fast: Use fast beamformer mode (default: True)
    --no-snr: Skip SNR computation
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from casm_imaging.imaging import make_phased_sum_image


def main():
    parser = argparse.ArgumentParser(
        description="Make phased sum image of a celestial source",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Sun image (daytime, 10AM-2PM PT)
  python make_image.py --source sun --start "2026-01-31T10:00" --end "2026-01-31T14:00"

  # Cas A image (nighttime, 3AM-6AM PT)
  python make_image.py --source casa --start "2026-01-31T03:00" --end "2026-01-31T06:00"

  # Custom FOV and resolution
  python make_image.py --source sun --start "2026-01-31T12:00" --end "2026-01-31T13:00" --fov 10 --npix 201
        """,
    )

    parser.add_argument(
        "--source", "-s",
        type=str,
        required=True,
        choices=["sun", "casa", "taua"],
        help="Source to image: sun, casa (Cas A), or taua (Tau A/Crab)",
    )
    parser.add_argument(
        "--start", "-t0",
        type=str,
        required=True,
        help="Start time in Pacific time (ISO format, e.g., 2026-01-31T10:00)",
    )
    parser.add_argument(
        "--end", "-t1",
        type=str,
        required=True,
        help="End time in Pacific time (ISO format, e.g., 2026-01-31T14:00)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="images",
        help="Output directory (default: images/)",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=15.0,
        help="Field of view half-width in degrees (default: 15)",
    )
    parser.add_argument(
        "--npix",
        type=int,
        default=101,
        help="Image resolution in pixels per side (default: 101)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        default=True,
        help="Use fast beamformer mode (time-averaged, default: True)",
    )
    parser.add_argument(
        "--no-fast",
        action="store_false",
        dest="fast",
        help="Use full beamformer (slower but more accurate for long observations)",
    )
    parser.add_argument(
        "--no-snr",
        action="store_true",
        help="Skip SNR computation",
    )
    parser.add_argument(
        "--fs-sign",
        type=str,
        default="-1",
        choices=["-1", "+1", "auto"],
        help="Fringe-stop sign: -1, +1, or auto (default: -1)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Reduce output verbosity",
    )

    args = parser.parse_args()

    # Parse fringe-stop sign
    if args.fs_sign == "auto":
        fs_sign = "auto"
    else:
        fs_sign = int(args.fs_sign)

    # Run imaging pipeline
    result = make_phased_sum_image(
        source=args.source,
        time_start=args.start,
        time_end=args.end,
        output_dir=args.output,
        ang_max_deg=args.fov,
        npix=args.npix,
        fs_sign=fs_sign,
        fast_mode=args.fast,
        compute_snr=not args.no_snr,
        verbose=not args.quiet,
    )

    # Print summary
    if not args.quiet:
        print()
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Source: {args.source.upper()}")
        print(f"Time range: {args.start} to {args.end} (Pacific)")
        print(f"Image size: {args.npix}×{args.npix} pixels, ±{args.fov}° FOV")
        print()

        print("Baseline delays (ns):")
        for i, (bl, delay) in enumerate(zip(result["baselines"], result["delays_ns"])):
            print(f"  {bl['label']}: {delay:.2f}")
        print()

        print("Coherence (RAW → FS → Delay):")
        for i, bl in enumerate(result["baselines"]):
            print(f"  {bl['label']}: {result['coherence_raw'][i]:.3f} → "
                  f"{result['coherence_fs'][i]:.3f} → {result['coherence_delay'][i]:.3f}")
        print()

        if result["snr_info"] is not None:
            print(f"Measured SNR: {result['snr_info']['snr']:.1f}")
            if result["snr_comparison"] is not None:
                print(f"Theoretical SNR: {result['snr_comparison']['theoretical_snr']:.1f}")
                print(f"Efficiency: {result['snr_comparison']['efficiency_percent']:.1f}%")
        print()

        print(f"Output saved to: {args.output}/")


if __name__ == "__main__":
    main()
