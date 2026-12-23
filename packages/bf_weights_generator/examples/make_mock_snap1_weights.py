#!/usr/bin/env python3
"""
Make a mock int8 weights file with all 12 ADC channels of SNAP board 1
populated, and every other input zeroed.

Source non-zero values (9 inputs from boards 0/2/4) are placed onto
SNAP 1 ADCs 0-8. ADCs 9-11 are filled by cycling the first 3 source
values; those three packets stay unmapped in array_config (snap_to_ant64
= -1) so the synthetic origin is obvious to inspect_snap_weights.py.

Usage:
    python examples/make_mock_snap1_weights.py SOURCE.h5 OUTPUT.h5
"""

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="Source int8 weights HDF5")
    ap.add_argument("output", help="Output mock HDF5")
    args = ap.parse_args()

    src = Path(args.source)
    dst = Path(args.output)
    if dst.exists():
        print(f"refusing to overwrite {dst}", file=sys.stderr)
        sys.exit(1)

    # Start by copying so we keep frequencies, pointings, attrs, etc.
    shutil.copy(src, dst)

    with h5py.File(dst, "r+") as f:
        w = f["weights_int8"][:]                     # (2, n_ch, 2, n_b, 64)
        snap_to_ant = f["array_config/snap_to_ant64"][:]
        ant_to_snap = f["array_config/ant64_to_snap"][:]

        src_packets = np.where((w != 0).any(axis=(0, 1, 2, 3)))[0]
        print(f"source non-zero packet indices: {src_packets.tolist()}")
        if len(src_packets) == 0:
            sys.exit("source has no non-zero weights")

        snap1_packets = np.arange(12, 24)            # SNAP 1, ADC 0..11

        new_w = np.zeros_like(w)
        for i, dst_pkt in enumerate(snap1_packets):
            src_pkt = src_packets[i % len(src_packets)]
            new_w[..., dst_pkt] = w[..., src_pkt]
            print(f"  pack {dst_pkt:>2d} (SNAP 1, ADC {dst_pkt-12:>2d})  "
                  f"<= source pack {src_pkt}")

        # Rewrite array_config: clear old packet→ant64 entries, set new ones
        # for the first 9 SNAP-1 packets that have a real ant64 behind them.
        new_snap_to_ant = np.full_like(snap_to_ant, -1)
        new_ant_to_snap = np.full_like(ant_to_snap, -1)
        for i, dst_pkt in enumerate(snap1_packets[: len(src_packets)]):
            src_pkt = src_packets[i]
            ant64 = snap_to_ant[src_pkt]
            new_snap_to_ant[dst_pkt] = ant64
            if ant64 >= 0:
                new_ant_to_snap[ant64] = dst_pkt

        f["weights_int8"][...] = new_w
        f["array_config/snap_to_ant64"][...] = new_snap_to_ant
        f["array_config/ant64_to_snap"][...] = new_ant_to_snap

    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
