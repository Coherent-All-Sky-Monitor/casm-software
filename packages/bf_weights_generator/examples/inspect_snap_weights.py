"""Inspect a SNAP int8 weights file before uploading to the F-engine.

Prints everything a human needs to sanity-check the file:

  - File dims, dtype, scale, freq axis, freq_config
  - Beam list (alt/az): full list if <= 16, summary otherwise
  - SNAP input map: board, ADC, antenna_id, ENU position, has_data
  - Active channel breakdown across the band (contiguous segments)
  - Per-beam non-zero channel counts (with --verbose)

Auto-dispatches on ``format_type`` attribute to handle CB
(``int8_snap_weights``) vs IB (``int8_incoh_bf_weights``).

Usage:
    python inspect_snap_weights.py weights.h5
    python inspect_snap_weights.py weights.h5 --layout /path/to/antennas.csv
    python inspect_snap_weights.py weights.h5 --beam 0 --verbose
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    from casm_io.constants import resolve_layout_path
except ImportError:
    resolve_layout_path = None

try:
    from bf_weights_generator.snap_weights import Array64Config
except ImportError:
    Array64Config = None


def _load_layout(layout_path):
    if Array64Config is None:
        return None
    return Array64Config.from_csv(str(layout_path))


def inspect_cb(path: Path, layout_path: Path, *, beam: int | None = None,
               verbose: bool = False):
    """Inspect a coherent-beam (CB) int8 weights file."""
    with h5py.File(path, 'r') as f:
        attrs = dict(f.attrs)
        w = f['weights_int8'][:]               # (real/imag, chan, pol, beam, slot)
        freqs_hz = f['frequencies_hz'][:]
        alt = f['pointings/alt_deg'][:]
        az  = f['pointings/az_deg'][:]
        names_json = f['pointings'].attrs.get('names', '[]')
        try:
            names = json.loads(names_json) if isinstance(names_json, (str, bytes)) else list(names_json)
        except (json.JSONDecodeError, TypeError):
            names = [f'beam_{i}' for i in range(len(alt))]
        am72 = f['array_config/active_mask'][:]
        positions_72 = f['array_config/positions_enu'][:]
        ant_ids_72 = f['array_config/antenna_ids'][:]
        freq_attrs = dict(f['freq_config'].attrs)

    n_re, n_chan, n_pol, n_beams, n_slot = w.shape
    scale = float(attrs.get('scale_factor', 127.0))

    print(f'\nCB int8 weights:  {path}')
    print('=' * 78)
    print(f'  format          : {attrs.get("format_type", "?")}  version {attrs.get("version", "?")}')
    print(f'  shape           : (real/imag={n_re}, chan={n_chan}, pol={n_pol}, '
          f'beams={n_beams}, slot={n_slot})')
    print(f'  dtype, scale    : {w.dtype}, scale_factor={scale}')
    print(f'  size on disk    : {path.stat().st_size/1e6:.1f} MB')
    print(f'  freq range      : {freqs_hz[0]/1e6:.3f} -> {freqs_hz[-1]/1e6:.3f} MHz '
          f'({(freqs_hz[-1]-freqs_hz[0])/(len(freqs_hz)-1)/1e3:+.3f} kHz/chan)')
    print(f'  freq_config     : freq_end_voltage = {freq_attrs.get("freq_end_voltage_mhz", "?")} MHz, '
          f'total_bw = {freq_attrs.get("total_bw_mhz", "?")} MHz, '
          f'total_n_chan = {freq_attrs.get("total_n_chan", "?")}')

    # -- Beams summary --
    alt_min, alt_max = float(np.min(alt)), float(np.max(alt))
    az_min,  az_max  = float(np.min(az)),  float(np.max(az))
    print(f'\nBeams ({n_beams}):')
    print(f'  alt range: {alt_min:.1f} -> {alt_max:.1f} deg')
    print(f'  az  range: {az_min:.1f} -> {az_max:.1f} deg')

    # Kind tally from beam names (production scripts use kind_NNN naming)
    kinds = {}
    for n in names:
        k = str(n).split('_')[0]
        kinds[k] = kinds.get(k, 0) + 1
    if kinds:
        print(f'  kinds (from names): ' + ', '.join(f'{k}={v}' for k, v in sorted(kinds.items())))
    if n_beams <= 16:
        print(f'  beam list:')
        for i, (n, a, z) in enumerate(zip(names, alt, az)):
            print(f'    [{i:>3d}] {str(n):<25s}  alt={a:6.2f}°  az={z:7.2f}°')
    else:
        print(f'  first 6 beams:')
        for i in range(6):
            print(f'    [{i:>3d}] {str(names[i]):<25s}  alt={alt[i]:6.2f}°  az={az[i]:7.2f}°')

    # -- SNAP input mapping --
    # Use layout if available; otherwise just use the array_config that's
    # bundled in the file.
    layout_cfg = _load_layout(layout_path) if layout_path is not None else None
    layout_label = str(layout_path) if layout_path else '(stored array_config only)'
    print(f'\nSNAP-input mapping ({layout_label}):')
    print(f'  {"SNAP":>5s}{"ADC":>4s}{"PktIdx":>8s}{"AntID":>6s}  '
          f'{"E (m)":>7s}{"N (m)":>7s}{"U (m)":>7s}  {"Nonzero?":>9s}')
    print('  ' + '-' * 76)
    n_nonzero_slots = 0
    for slot_idx in range(n_slot):
        snap_board = slot_idx // 12
        adc_ch = slot_idx % 12
        has_data = bool(np.any(w[:, :, 0, :, slot_idx] != 0))
        # Prefer external layout for antenna mapping (it's the SNAP->antenna
        # truth), fall back to bundled array_config.
        if layout_cfg is not None and slot_idx < len(layout_cfg.antenna_ids):
            aid = int(layout_cfg.antenna_ids[slot_idx])
            pos = layout_cfg.positions_enu[slot_idx]
            active_in_layout = bool(layout_cfg.active_mask[slot_idx])
        elif slot_idx < len(ant_ids_72):
            aid = int(ant_ids_72[slot_idx])
            pos = positions_72[slot_idx]
            active_in_layout = bool(am72[slot_idx])
        else:
            aid = -1
            pos = (0.0, 0.0, 0.0)
            active_in_layout = False
        if has_data:
            n_nonzero_slots += 1
            mark = 'YES'
        else:
            mark = '---' if active_in_layout else '   '
        # Only print rows with data OR active-in-layout (to keep output short)
        if has_data or active_in_layout:
            print(f'  {snap_board:>5d}{adc_ch:>4d}{slot_idx:>8d}{aid:>6d}  '
                  f'{pos[0]:>+7.2f}{pos[1]:>+7.2f}{pos[2]:>+7.2f}  {mark:>9s}')
    print('  ' + '-' * 76)
    print(f'  {n_nonzero_slots}/{n_slot} SNAP slots carry non-zero weights')

    # -- Active channel breakdown --
    # Use beam 0, pol 0, and OR over all slots to find channels with ANY data
    beam_for_chan_stats = beam if beam is not None and 0 <= beam < n_beams else 0
    nonzero_per_chan = np.any(w[:, :, 0, beam_for_chan_stats, :] != 0, axis=(0, 2))
    n_nz_chan = int(nonzero_per_chan.sum())
    print(f'\nActive channels (beam {beam_for_chan_stats}, pol 0, any slot non-zero):')
    print(f'  {n_nz_chan} / {n_chan} channels active ({100*n_nz_chan/n_chan:.1f}%)')
    # Frequency range of active channels
    if n_nz_chan:
        nz_idx = np.where(nonzero_per_chan)[0]
        active_freqs = freqs_hz[nz_idx] / 1e6
        # Contiguous segments
        gaps = np.where(np.diff(nz_idx) > 1)[0]
        segs = np.split(nz_idx, gaps + 1)
        print(f'  Active contiguous segments: {len(segs)}')
        for s in segs[:10]:
            f0 = freqs_hz[s[0]] / 1e6
            f1 = freqs_hz[s[-1]] / 1e6
            # freqs are descending, so f0 > f1
            print(f'    chans [{s[0]:>4d}..{s[-1]:>4d}]  '
                  f'{max(f0, f1):>7.2f} -> {min(f0, f1):>7.2f} MHz  ({len(s)} chans)')
        if len(segs) > 10:
            print(f'    ... and {len(segs) - 10} more segments')

    # -- Per-beam summary if --verbose --
    if verbose:
        print(f'\nPer-beam non-zero channel count (first slot with data):')
        # Find first slot with data for beam 0
        first_slot = next((s for s in range(n_slot) if np.any(w[:, :, 0, 0, s] != 0)), 0)
        for b in range(n_beams):
            mag2 = w[0, :, 0, b, first_slot].astype(np.int32) ** 2 + w[1, :, 0, b, first_slot].astype(np.int32) ** 2
            nz = int(np.sum(mag2 > 0))
            print(f'  beam [{b:>3d}] {str(names[b]):<25s}: {nz}/{n_chan} chans non-zero')

    print()


def inspect_ib(path: Path, layout_path: Path):
    """Inspect an incoherent-beam (IB) int8 weights file."""
    with h5py.File(path, 'r') as f:
        attrs = dict(f.attrs)
        w = f['weights_int8'][:]               # (chan, slot)
        freqs_hz = f['frequencies_hz'][:]
        flags = f['flags'][:].astype(bool) if 'flags' in f else None

    n_chan, n_slot = w.shape
    print(f'\nIB int8 weights:  {path}')
    print('=' * 78)
    print(f'  format          : {attrs.get("format_type", "?")}  version {attrs.get("version", "?")}')
    print(f'  shape           : (chan={n_chan}, slot={n_slot})  (binary mask, not real/imag)')
    print(f'  dtype           : {w.dtype}')
    print(f'  size on disk    : {path.stat().st_size/1e3:.1f} KB')
    print(f'  freq range      : {freqs_hz[0]/1e6:.3f} -> {freqs_hz[-1]/1e6:.3f} MHz')
    print(f'  DADA scale      : ib_dada_scale={attrs.get("ib_dada_scale", "?")}  '
          f'(CB scale={attrs.get("cb_int8_scale", "?")})')
    print(f'  bf_scale_factor : {attrs.get("bf_scale_factor", "?")}')
    print(f'  paired with     : {attrs.get("paired_with_cb", "?")}')
    print(f'  cal source      : {attrs.get("cal_source", "?")}')

    n_nz = int((w > 0).sum())
    print(f'\n  nonzero entries : {n_nz} / {w.size} ({100*n_nz/w.size:.1f}%)')
    # Per channel: how many slots have a 1?
    per_chan = (w > 0).sum(axis=1)
    n_chan_active = int((per_chan > 0).sum())
    print(f'  active channels : {n_chan_active}/{n_chan} ({100*n_chan_active/n_chan:.1f}%)')
    # Per slot: how many channels have a 1?
    per_slot = (w > 0).sum(axis=0)
    n_slots_active = int((per_slot > 0).sum())
    print(f'  active slots    : {n_slots_active}/{n_slot} ({100*n_slots_active/n_slot:.1f}%)')
    if n_slots_active:
        active_slot_idx = np.where(per_slot > 0)[0]
        print(f'  active slot indices: {active_slot_idx.tolist()[:30]}'
              + (' ...' if len(active_slot_idx) > 30 else ''))

    if flags is not None:
        print(f'\n  flags array     : {int(flags.sum())}/{len(flags)} channels marked good')
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Sanity-inspect a SNAP int8 weights file (CB or IB).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('weights', help='Path to int8 weights HDF5 file')
    parser.add_argument('--layout', '-l', default=None,
                        help='Antenna layout CSV (default: canonical via resolve_layout_path)')
    parser.add_argument('--beam', type=int, default=None,
                        help='Beam index for per-beam chan stats (default 0)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Also print per-beam non-zero channel counts')
    args = parser.parse_args(argv)

    path = Path(args.weights)
    if not path.exists():
        print(f'ERROR: file not found: {path}', file=sys.stderr)
        return 2

    if args.layout is not None:
        layout_path = Path(args.layout)
    elif resolve_layout_path is not None:
        try:
            layout_path = resolve_layout_path(None)
        except Exception:
            layout_path = None
    else:
        layout_path = None

    # Dispatch on format_type
    with h5py.File(path, 'r') as f:
        fmt = str(f.attrs.get('format_type', ''))
    if 'incoh' in fmt:
        inspect_ib(path, layout_path)
    else:
        inspect_cb(path, layout_path, beam=args.beam, verbose=args.verbose)

    return 0


if __name__ == '__main__':
    sys.exit(main())
