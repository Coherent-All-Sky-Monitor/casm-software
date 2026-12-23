"""CLI entry points for casm_imaging.

Phase 5 surface: ``casm-bf-image`` wraps
:func:`casm_imaging.imaging.make_phased_sum_image`. Mirrors the
existing ``make_image.py`` script at the repo root.
"""

from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Make a phased-sum image of a celestial source.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  casm-bf-image --source sun  --start 2026-01-31T10:00 --end 2026-01-31T14:00
  casm-bf-image --source casa --start 2026-01-31T03:00 --end 2026-01-31T06:00
""",
    )
    parser.add_argument(
        "--source", "-s",
        required=True,
        choices=["sun", "casa", "taua"],
        help="Source to image: sun, casa (Cas A), or taua (Tau A/Crab)",
    )
    parser.add_argument(
        "--start", "-t0", required=True,
        help="Start time in Pacific time (ISO format).",
    )
    parser.add_argument(
        "--end", "-t1", required=True,
        help="End time in Pacific time (ISO format).",
    )
    parser.add_argument(
        "--output", "-o", default="images",
        help="Output directory (default: images/).",
    )
    parser.add_argument(
        "--fov", type=float, default=15.0,
        help="Field of view half-width in degrees (default: 15).",
    )
    parser.add_argument(
        "--npix", type=int, default=101,
        help="Image resolution in pixels per side (default: 101).",
    )
    parser.add_argument(
        "--fast", action="store_true", default=True,
        help="Time-averaged fast mode (default).",
    )
    parser.add_argument(
        "--no-fast", action="store_false", dest="fast",
        help="Full beamformer (slower; better for long observations).",
    )
    parser.add_argument(
        "--no-snr", action="store_true",
        help="Skip SNR computation.",
    )
    parser.add_argument(
        "--fs-sign", default="-1", choices=["-1", "+1", "auto"],
        help="Fringe-stop sign: -1 (default), +1, or auto.",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Reduce output verbosity.",
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Lazy import: the imaging deps are heavy; only pull them in when
    # the CLI is actually invoked (not on `pip install` import-time).
    from casm_imaging.imaging import make_phased_sum_image

    fs_sign = args.fs_sign if args.fs_sign == "auto" else int(args.fs_sign)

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

    if not args.quiet:
        print()
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Source: {args.source.upper()}")
        print(f"Time range: {args.start} to {args.end} (Pacific)")
        print(f"Image size: {args.npix}x{args.npix} pixels, +/-{args.fov} deg FOV")
        if result.get("snr_info") is not None:
            print(f"Measured SNR: {result['snr_info']['snr']:.1f}")
        print(f"Output: {args.output}/")
    return result
