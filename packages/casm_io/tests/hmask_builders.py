"""Builders for synthetic hella record files, shared by the hella_mask and t3_event tests.

Small dimensions (24 channels, 128-sample gulps, 16-sample bins) keep the
tests fast; the format has no fixed sizes.
"""

from pathlib import Path

import numpy as np

from casm_io.candidates import hella_mask as hm

UTC = "2026-10-13-18:22:38"
NCHAN, GULP, MMIN, NBIN, NBEAM = 24, 128, 16, 8, 4


def make_header(**kw) -> hm.FileHeader:
    base = dict(utc_start=UTC, obs_offset=0, nbeam=NBEAM, beam0=0, nchan=NCHAN,
                gulp_len=GULP, st_mmin=MMIN, st_nbin=NBIN, st_mmax=512, flag1=0, flag2=3,
                process_start_unix=1.0e9, pid=42, cfg_text="INPUT DADA\nNBEAM 4\n")
    base.update(kw)
    return hm.FileHeader(**base)


def beam_flags(h: hm.FileHeader, beam: int, st=(), reasons=None, whole=()) -> hm.BeamFlags:
    """BeamFlags with `st` = [(chan, bin), ...] set, {chan: reason bits} and whole channels."""
    mask = np.zeros((h.nchan, h.st_nbin), bool)
    for c, b in st:
        mask[c, b] = True
    return hm.BeamFlags.from_dense(beam, st_mask=mask, reasons=reasons, whole=whole)


def gulp(h: hm.FileHeader, gulp_index: int, first_sample: int, per_beam=None, **kw) -> dict:
    """Keywords for encode_gulp_record; `per_beam` maps global beam -> beam_flags kwargs."""
    per_beam = per_beam or {}
    beams = [beam_flags(h, h.beam0 + i, **per_beam.get(h.beam0 + i, {}))
             for i in range(h.nbeam)]
    return dict(gulp_index=gulp_index, first_sample=first_sample, beams=beams, **kw)


def stream_dir(root, utc=UTC) -> Path:
    d = Path(root) / utc
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_chunk(root, h: hm.FileHeader, gulps, first_gulp=0, part=False) -> Path:
    """Write one chunk file in the stream directory; returns its path."""
    name = f"hmask_b{h.beam0:03d}_g{first_gulp:07d}.hmr" + (".part" if part else "")
    return hm.write_record_file(stream_dir(root, h.utc_start) / name, h, gulps)
