#!/usr/bin/env python3
"""Compute reference scale factors for ``--fixed_scale`` injection mode.

Given a reference filterbank, an SNR grid, and an FWHM grid, prints a
lookup table of scale factors to use with
``inject_frb_dedigitized.inject_into_file(..., fixed_scale=S)``.

The scale is computed analytically from the reference's measured noise
stats (``fb_std``) and the matched-filter peak for each (DM, FWHM) combo:

    scale = fb_std * SNR * sqrt(nchans) / mf_peak

It does **not** run a full iterative injection, so the result is accurate
to ~5%. For higher precision, run adaptive-mode injection directly and
read ``metadata["scale_factor"]``.
"""
from __future__ import annotations

import argparse

import numpy as np

from casm_io.filterbank import FilterbankFile
from casm_offline_frb_injector.inject_frb import GaussianPulse, SNRCalibrator
from casm_offline_frb_injector.inject_frb_dedigitized import (
    compute_filterbank_stats,
)


def compute_scale(
    fb_std: float,
    target_snr: float,
    fwhm_samples: float,
    dm: float,
    fch1: float,
    foff: float,
    nchans: int,
    tsamp: float,
    nsamples: int,
) -> tuple[float, float]:
    """Return ``(scale_factor, mf_peak)`` for the given pulse+target combo."""
    pulse = GaussianPulse(
        fwhm_samples=fwhm_samples, dm=dm, fch1=fch1, foff=foff,
        nchans=nchans, tsamp=tsamp, nsamples=nsamples,
    )
    calibrator = SNRCalibrator(pulse.dedisperse(), fwhm_samples, nchans)
    noise_std_float = calibrator.noise_std_for_snr(target_snr)
    return fb_std / noise_std_float, calibrator.matched_filter_peak


def compute_scale_table(
    input_path: str,
    snrs: list[float],
    fwhms: list[float],
    dm: float = 100.0,
) -> dict:
    """Return a dict with the scale table plus context.

    Returns
    -------
    dict with keys:
        fb_std : float
        fb_mean : float
        snrs, fwhms : lists
        scales : numpy.ndarray, shape ``(len(snrs), len(fwhms))``
        mf_peaks : numpy.ndarray, shape ``(len(fwhms),)``
    """
    fb = FilterbankFile(input_path, verbose=False)
    hdr = fb.header
    fb_mean, fb_std = compute_filterbank_stats(fb.data)

    scales = np.zeros((len(snrs), len(fwhms)), dtype=np.float64)
    mf_peaks = np.zeros(len(fwhms), dtype=np.float64)
    for j, fwhm in enumerate(fwhms):
        for i, snr in enumerate(snrs):
            s, mfp = compute_scale(
                fb_std=fb_std, target_snr=snr, fwhm_samples=fwhm, dm=dm,
                fch1=hdr["fch1"], foff=hdr["foff"], nchans=fb.nchans,
                tsamp=hdr["tsamp"], nsamples=fb.nsamples,
            )
            scales[i, j] = s
            mf_peaks[j] = mfp

    return {
        "input_path": input_path,
        "fb_mean": fb_mean,
        "fb_std": fb_std,
        "nchans": fb.nchans,
        "tsamp": hdr["tsamp"],
        "dm": dm,
        "snrs": snrs,
        "fwhms": fwhms,
        "scales": scales,
        "mf_peaks": mf_peaks,
    }


def print_table(table: dict) -> None:
    """Pretty-print a scale table to stdout."""
    tsamp_ms = table["tsamp"] * 1000
    print(f"Reference filterbank: {table['input_path']}")
    print(f"  fb_mean = {table['fb_mean']:.2f}, fb_std = {table['fb_std']:.3f}")
    print(f"  nchans = {table['nchans']}, tsamp = {tsamp_ms:.4f} ms")
    print(f"  DM = {table['dm']} pc/cm^3 (weakly affects result)")
    print()
    # Header row: FWHM in samples and ms
    header_line_1 = "  SNR  |"
    header_line_2 = "       |"
    for fwhm in table["fwhms"]:
        header_line_1 += f"  fwhm={fwhm:<4g}  "
        header_line_2 += f"  ({fwhm * tsamp_ms:5.2f} ms) "
    print(header_line_1)
    print(header_line_2)
    print("-" * len(header_line_1))
    for i, snr in enumerate(table["snrs"]):
        row = f"  {snr:4.1f} |"
        for j in range(len(table["fwhms"])):
            row += f"  {table['scales'][i, j]:9.3f}  "
        print(row)
    print()
    print("Use with: inject_into_file(..., fixed_scale=<value>)")
    print("Or CLI:   inject-frb-dedigitized --fixed_scale <value> ...")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute fixed-scale factors for a reference filterbank across "
            "an (SNR, FWHM) grid. Result is a lookup table users can plug "
            "into --fixed_scale mode."
        ),
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Reference filterbank (typically a 'clean' chunk)",
    )
    parser.add_argument(
        "--snrs", type=float, nargs="+",
        default=[8.0, 15.0, 20.0, 30.0, 50.0],
        help="SNR grid (default: 8 15 20 30 50)",
    )
    parser.add_argument(
        "--fwhms", type=float, nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
        help="FWHM grid in samples (default: powers of 2 from 1 to 64)",
    )
    parser.add_argument(
        "--dm", type=float, default=100.0,
        help="DM in pc/cm^3 (default: 100, result is weakly DM-dependent)",
    )
    args = parser.parse_args()

    table = compute_scale_table(
        input_path=args.input,
        snrs=list(args.snrs),
        fwhms=list(args.fwhms),
        dm=args.dm,
    )
    print_table(table)


if __name__ == "__main__":
    main()
