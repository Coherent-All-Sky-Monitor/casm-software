"""Hella RFI flag records: reader, per-event mask window, mask file, reference encoder.

Binary format and semantics: docs/hella_masks.md. Records hold hella's flag
decisions (what its flagging stage blanked), not the data hella searched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import mmap
import os
import re
import struct
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple, Optional, Sequence

import numpy as np

__all__ = [
    "BeamFlags", "FileHeader", "GulpRecord", "HmrFile", "HellaMaskWarning",
    "HmrFormatError", "MaskWindow", "WindowGulp",
    "read_file", "read_records", "window_mask", "summarize",
    "save_event_mask", "load_event_mask",
    "encode_file_header", "encode_beam_block", "encode_gulp_record",
    "write_record_file", "scrunch_could_fire", "parse_file_header",
]

FILE_MAGIC = b"HMR1"
GULP_MAGIC = b"GULP"
END_MAGIC = b"EOGR"
FORMAT_VERSION = 1
MASK_SCHEMA = 1

NCHAN = 3072
GULP_LEN = 8192             # samples per gulp
TSAMP_S = 1.048576e-3       # s, hella sample interval
FCH1_MHZ = 484.375          # channel 0 of the mask, descending band
FOFF_MHZ = -125.0 / 4096    # MHz per channel
SCRUNCH_FIRE_SIGMA = 1e5    # a SCRUNCH threshold below this can fire

# reason bits of channel_flags
REASON_BANDPASS_VAR = 1
REASON_SPEC_RULE = 2
REASON_ST_VAR = 4
REASON_BASELINE_VAR = 8
REASON_SCRUNCH_VAR = 16

_FILE_HDR = struct.Struct("<4sHI32sQQdIHHHHIHHHHffHHHdI32s64sI")
_FILE_HDR_FIXED = _FILE_HDR.size          # bytes before the cfg text
_REC_PREFIX = struct.Struct("<4sI")       # magic, payload_len
_REC_FIXED = struct.Struct("<IQB3sIHH")   # payload bytes before the beam blocks
_CHAN_FLAG = np.dtype([("chan", "<u2"), ("reason", "u1"), ("pad", "u1")])
_FILE_NAME = re.compile(r"^hmask_b(\d+)_g(\d+)(?:_p(\d+))?\.hmr(\.part)?$")


class HmrFormatError(ValueError):
    """A record file or header violates docs/hella_masks.md."""


class HellaMaskWarning(UserWarning):
    """A record file was partly unusable, or its cfg could fire a SCRUNCH stage."""


class _BadRecord(Exception):
    """A gulp record whose payload does not parse; carries the skip reason."""


# ---------------------------------------------------------------------------
# data classes
# ---------------------------------------------------------------------------

@dataclass
class FileHeader:
    """Record file header. Defaults are the deployed hella settings."""
    utc_start: str = ""
    obs_offset: int = 0              # bytes, DADA OBS_OFFSET
    picoseconds: int = 0
    tsamp: float = TSAMP_S           # s
    bytes_per_sample: int = 0        # 0: set to nbeam * nchan * 2
    beam0: int = 0
    nbeam: int = 64
    nchan: int = NCHAN
    gulp_len: int = GULP_LEN         # samples
    st_mmin: int = 16                # samples per SumThreshold bin
    st_nbin: int = 512               # bins per gulp, 0 when SumThreshold is off
    st_mmax: int = 512
    st_nb: int = 4
    st_chi1: float = 8.0
    st_rho: float = 1.5
    blank_cnt: int = 256
    flag1: int = 0
    flag2: int = 472                 # exclusive
    process_start_unix: float = 0.0
    pid: int = 0
    binary_md5: str = "0" * 32
    cfg_sha256: str = ""             # "": set to the sha256 of cfg_text
    cfg_text: Optional[str] = ""     # None when read back from a mask file
    version: int = FORMAT_VERSION
    header_len: int = 0              # bytes; set from cfg_text, or by decode
    path: Optional[str] = None       # set by read_file

    def __post_init__(self):
        if not self.bytes_per_sample:
            self.bytes_per_sample = self.nbeam * self.nchan * 2
        if self.cfg_text is not None:
            cfg = self.cfg_text.encode("latin-1")     # 1:1 with the bytes, ASCII in practice
            self.cfg_sha256 = self.cfg_sha256 or hashlib.sha256(cfg).hexdigest()
            self.header_len = _FILE_HDR_FIXED + len(cfg) + 4

    def encode(self) -> bytes:
        """The header as spec bytes (magic to header_crc)."""
        cfg = (self.cfg_text or "").encode("latin-1")
        strs = [(self.utc_start, 32), (self.binary_md5, 32), (self.cfg_sha256, 64)]
        for text, width in strs:
            if len(text.encode("ascii")) > width:
                raise ValueError(f"{text!r} is longer than its {width}-byte field")
        header_len = _FILE_HDR_FIXED + len(cfg) + 4
        fixed = _FILE_HDR.pack(
            FILE_MAGIC, FORMAT_VERSION, header_len,
            self.utc_start.encode("ascii"), self.obs_offset, self.picoseconds,
            self.tsamp, self.bytes_per_sample, self.beam0, self.nbeam, self.nchan, 0,
            self.gulp_len, self.st_mmin, self.st_nbin, self.st_mmax, self.st_nb,
            self.st_chi1, self.st_rho, self.blank_cnt, self.flag1, self.flag2,
            self.process_start_unix, self.pid, self.binary_md5.encode("ascii"),
            self.cfg_sha256.encode("ascii"), len(cfg))
        body = fixed + cfg
        return body + struct.pack("<I", zlib.crc32(body))

    def expected_first_sample(self, gulp_index: int) -> int:
        """first_sample of a gulp of an uninterrupted read of the transfer."""
        return self.obs_offset // self.bytes_per_sample + gulp_index * self.gulp_len

    def to_dict(self) -> dict:
        """JSON-able fields without the cfg text; `file` is the record file name."""
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
             if f.name not in ("cfg_text", "path")}
        d["file"] = Path(self.path).name if self.path else None
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "FileHeader":
        names = {f.name for f in dataclasses.fields(cls)} - {"cfg_text", "path"}
        h = cls(**{k: v for k, v in d.items() if k in names}, cfg_text=None)
        h.path = d.get("file")
        return h

    def content_key(self) -> tuple:
        """Identity of the header ignoring which file it was read from."""
        d = self.to_dict()
        d.pop("file")
        return tuple(sorted(d.items()))


@dataclass(eq=False)
class BeamFlags:
    """One beam's flag decisions for one gulp, in the compact decoded form."""
    beam: int                                   # global beam index
    chan: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    reason: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    whole: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    st_runs: Optional[np.ndarray] = None        # (n, 3) uint16 chan, start_bin, len_bins
    st_bitmap: Optional[np.ndarray] = None      # packed uint8, channel-major
    st_encoding: Optional[int] = None           # as read: 0 runs, 1 bitmap; None: choose on encode

    @classmethod
    def from_dense(cls, beam: int, *, st_mask: Optional[np.ndarray] = None,
                   reasons: Optional[Mapping[int, int]] = None,
                   whole: Iterable[int] = ()) -> "BeamFlags":
        """Build from a (nchan, st_nbin) bool mask, {channel: reason bits} and whole channels."""
        reasons = dict(reasons or {})
        chans = np.array(sorted(reasons), dtype=np.uint16)
        reas = np.array([reasons[c] for c in sorted(reasons)], dtype=np.uint8)
        runs = (_runs_from_dense(np.asarray(st_mask, bool)) if st_mask is not None
                else np.zeros((0, 3), np.uint16))
        return cls(beam, chans, reas, np.array(sorted(whole), dtype=np.uint16), runs, None, None)

    def st_dense(self, nchan: int, nbin: int) -> np.ndarray:
        """SumThreshold mask as bool (nchan, nbin)."""
        if self.st_bitmap is not None:
            return _unpack_bitmap(self.st_bitmap, nchan, nbin)
        if self.st_runs is None or len(self.st_runs) == 0 or nbin == 0:
            return np.zeros((nchan, nbin), bool)
        return _dense_from_runs(self.st_runs, nchan, nbin)


@dataclass(eq=False)
class GulpRecord:
    """One gulp record: the decoded beams (all, or the ones asked for)."""
    gulp_index: int
    first_sample: int               # absolute sample from UTC_START
    alignment_ok: int = 1
    n_dropped_before: int = 0
    n_beams_searched: int = 0
    beams: list = field(default_factory=list)   # BeamFlags, beam0 first
    header: Optional[FileHeader] = None

    def beam(self, beam: int) -> BeamFlags:
        for b in self.beams:
            if b.beam == beam:
                return b
        raise KeyError(f"beam {beam} not decoded in gulp {self.gulp_index}")


@dataclass(eq=False)
class HmrFile:
    """A record file: its header, the usable records and what was skipped."""
    path: Path
    header: FileHeader
    records: list
    skipped: dict       # crc, torn, torn_tail, malformed, misaligned counts


class WindowGulp(NamedTuple):
    """A gulp inside a window; window_start/stop are window sample indices."""
    gulp_index: int
    first_sample: int
    window_start: int
    window_stop: int


@dataclass(eq=False)
class MaskWindow:
    """Hella's flags for one beam over [sample0, sample0 + nsamp), full time resolution.

    True means flagged. Where `coverage` is False the flags are unknown and
    every component is False.
    """
    beam: int
    sample0: int
    tsamp: float
    fch1: float
    foff: float
    combined: np.ndarray            # (nchan, nsamp) bool
    static: np.ndarray
    channel_flags: np.ndarray
    sumthreshold: np.ndarray
    whole_channel: np.ndarray
    channel_reasons: np.ndarray     # (nchan, ngulp) uint8, one column per entry of gulps
    coverage: np.ndarray            # (nsamp,) bool, an aligned checksummed record covers it
    searched: np.ndarray            # (nsamp,) bool, hella searched this beam in that gulp
    gulps: list                     # WindowGulp, ascending first_sample
    headers: list                   # FileHeader, one per distinct header

    @property
    def nchan(self) -> int:
        return self.combined.shape[0]

    @property
    def nsamp(self) -> int:
        return self.combined.shape[1]

    def to_meta(self) -> dict:
        shas = list(dict.fromkeys(h.cfg_sha256 for h in self.headers))
        return {
            "schema": MASK_SCHEMA,
            "shape": [self.nchan, self.nsamp],
            "sample0": int(self.sample0),
            "tsamp": float(self.tsamp),
            "fch1": float(self.fch1),
            "foff": float(self.foff),
            "beam": int(self.beam),
            "gulps": [[int(g.gulp_index), int(g.first_sample), int(g.window_start),
                       int(g.window_stop)] for g in self.gulps],
            "headers": [h.to_dict() for h in self.headers],
            "cfg_sha256": shas[0] if shas else None,
            "cfg_sha256_all": shas,
        }


# ---------------------------------------------------------------------------
# mask packing helpers
# ---------------------------------------------------------------------------

def _runs_from_dense(mask: np.ndarray) -> np.ndarray:
    """(n, 3) uint16 runs (chan, start_bin, len_bins) of True bins, channel-major."""
    nchan, nbin = mask.shape
    if nchan == 0 or nbin == 0:
        return np.zeros((0, 3), np.uint16)
    pad = np.zeros((nchan, 1), np.int8)
    d = np.diff(np.concatenate([pad, mask.astype(np.int8), pad], axis=1), axis=1)
    c_s, b_s = np.nonzero(d == 1)
    _, b_e = np.nonzero(d == -1)
    return np.stack([c_s, b_s, b_e - b_s], axis=1).astype(np.uint16)


def _dense_from_runs(runs: np.ndarray, nchan: int, nbin: int) -> np.ndarray:
    runs = runs.astype(np.int64)
    width = nbin + 1
    delta = np.bincount(runs[:, 0] * width + runs[:, 1], minlength=nchan * width)
    delta = delta - np.bincount(runs[:, 0] * width + runs[:, 1] + runs[:, 2],
                                minlength=nchan * width)
    return (np.cumsum(delta.reshape(nchan, width), axis=1)[:, :nbin] > 0)


def _unpack_bitmap(packed: np.ndarray, nchan: int, nbin: int) -> np.ndarray:
    bits = np.unpackbits(packed, count=nchan * nbin, bitorder="little")
    return bits.reshape(nchan, nbin).astype(bool)


def _bitmap_bytes(nchan: int, nbin: int) -> int:
    return (nchan * nbin + 7) // 8


# ---------------------------------------------------------------------------
# header decode
# ---------------------------------------------------------------------------

def parse_file_header(buf, offset: int = 0, path: Optional[str] = None) -> FileHeader:
    """Decode and CRC-check a file header from `buf` at `offset`."""
    if len(buf) - offset < _FILE_HDR_FIXED + 4:
        raise HmrFormatError("truncated file header")
    (magic, version, header_len, utc, obs_offset, picoseconds, tsamp, bps, beam0, nbeam,
     nchan, _res, gulp_len, mmin, nbin, mmax, nb, chi1, rho, blank, flag1, flag2,
     pstart, pid, md5, sha, cfg_len) = _FILE_HDR.unpack_from(buf, offset)
    if magic != FILE_MAGIC:
        raise HmrFormatError(f"bad file magic {magic!r}")
    if version != FORMAT_VERSION:
        raise HmrFormatError(f"unsupported record version {version}")
    if header_len != _FILE_HDR_FIXED + cfg_len + 4:
        raise HmrFormatError(f"header_len {header_len} disagrees with cfg_len {cfg_len}")
    if len(buf) - offset < header_len:
        raise HmrFormatError("truncated file header")
    body = bytes(buf[offset:offset + header_len - 4])
    (crc,) = struct.unpack_from("<I", buf, offset + header_len - 4)
    if zlib.crc32(body) != crc:
        raise HmrFormatError("file header CRC mismatch")
    if nchan == 0 or nbeam == 0 or gulp_len == 0 or (nbin and mmin == 0):
        raise HmrFormatError("header has a zero nchan, nbeam, gulp_len or st_mmin")
    return FileHeader(
        utc_start=_cstr(utc), obs_offset=obs_offset, picoseconds=picoseconds, tsamp=tsamp,
        bytes_per_sample=bps, beam0=beam0, nbeam=nbeam, nchan=nchan, gulp_len=gulp_len,
        st_mmin=mmin, st_nbin=nbin, st_mmax=mmax, st_nb=nb, st_chi1=chi1, st_rho=rho,
        blank_cnt=blank, flag1=flag1, flag2=flag2, process_start_unix=pstart, pid=pid,
        binary_md5=_cstr(md5), cfg_sha256=_cstr(sha),
        cfg_text=body[_FILE_HDR_FIXED:].decode("latin-1"),
        version=version, header_len=header_len, path=path)


def _cstr(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("ascii", errors="replace")


def scrunch_could_fire(cfg_text: str, limit: float = SCRUNCH_FIRE_SIGMA) -> bool:
    """True when the cfg text has a SCRUNCH stage with a threshold below `limit` sigma.

    A stage that cannot be parsed counts as one that could fire.
    """
    lines = (cfg_text or "").splitlines()
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        i += 1
        if len(parts) < 2 or parts[0] != "SCRUNCH":
            continue
        try:
            n = int(parts[1])
        except ValueError:
            return True
        for _ in range(n):
            try:
                if float(lines[i].split()[2]) < limit:
                    return True
            except (IndexError, ValueError):
                return True
            i += 1
    return False


def _warn_header(header: FileHeader) -> None:
    if scrunch_could_fire(header.cfg_text):
        warnings.warn(
            f"{header.path}: the cfg has a SCRUNCH stage below {SCRUNCH_FIRE_SIGMA:g} sigma "
            "that could fire; hella does not record SCRUNCH, so these masks are incomplete",
            HellaMaskWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# gulp record decode
# ---------------------------------------------------------------------------

def _decode_beams(payload: bytes, off: int, header: FileHeader, wanted) -> list:
    """Walk the nbeam blocks of a payload; decode those in `wanted` (None: all)."""
    nchan, nbin = header.nchan, header.st_nbin
    bm_bytes = _bitmap_bytes(nchan, nbin)
    end = len(payload)
    out = []
    try:
        for i in range(header.nbeam):
            gbeam = header.beam0 + i
            take = wanted is None or gbeam in wanted
            enc, _res, n_cf = struct.unpack_from("<BBH", payload, off)
            off += 4
            if enc not in (0, 1) or off + 4 * n_cf > end:
                raise _BadRecord("malformed")
            cf = whole = runs = bitmap = None
            if take:
                cf = np.frombuffer(payload, _CHAN_FLAG, n_cf, off)
            off += 4 * n_cf
            (n_whole,) = struct.unpack_from("<H", payload, off)
            off += 2
            if off + 2 * n_whole > end:
                raise _BadRecord("malformed")
            if take:
                whole = np.frombuffer(payload, "<u2", n_whole, off)
            off += 2 * n_whole
            if enc == 0:
                (n_runs,) = struct.unpack_from("<I", payload, off)
                off += 4
                if off + 6 * n_runs > end:
                    raise _BadRecord("malformed")
                if take:
                    runs = np.frombuffer(payload, "<u2", 3 * n_runs, off).reshape(-1, 3)
                off += 6 * n_runs
            else:
                if off + bm_bytes > end:
                    raise _BadRecord("malformed")
                if take:
                    bitmap = np.frombuffer(payload, np.uint8, bm_bytes, off)
                off += bm_bytes
            if not take:
                continue
            if (len(cf) and int(cf["chan"].max()) >= nchan) or \
               (len(whole) and int(whole.max()) >= nchan):
                raise _BadRecord("malformed")
            if runs is not None and len(runs) and (
                    int(runs[:, 0].max()) >= nchan or
                    int((runs[:, 1].astype(np.int64) + runs[:, 2]).max()) > nbin):
                raise _BadRecord("malformed")
            out.append(BeamFlags(
                gbeam, cf["chan"].copy(), cf["reason"].copy(), whole.copy(),
                None if runs is None else runs.copy(),
                None if bitmap is None else bitmap.copy(), enc))
    except struct.error:
        raise _BadRecord("malformed")
    if off != end:
        raise _BadRecord("malformed")
    return out


def _walk(mm, pos: int, stats: dict):
    """Yield (record_pos, payload_len) of structurally complete records, resyncing on GULP."""
    n = len(mm)
    while pos + _REC_PREFIX.size <= n:
        magic, plen = _REC_PREFIX.unpack_from(mm, pos)
        end = pos + _REC_PREFIX.size + plen + 8
        if magic == GULP_MAGIC and plen >= _REC_FIXED.size and end <= n \
                and mm[end - 4:end] == END_MAGIC:
            yield pos, plen
            pos = end
            continue
        nxt = mm.find(GULP_MAGIC, pos + 1)
        if magic == GULP_MAGIC and end > n and nxt < 0:
            stats["torn_tail"] += 1
        else:
            stats["torn"] += 1
        if nxt < 0:
            return
        pos = nxt


def _scan_file(path: Path, wanted, sample_range, stats_only_header=False):
    """Read one record file: (header, records, skipped counts)."""
    skipped = {"crc": 0, "torn": 0, "torn_tail": 0, "malformed": 0, "misaligned": 0}
    with open(path, "rb") as fh:
        if os.fstat(fh.fileno()).st_size == 0:
            raise HmrFormatError("empty file")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        header = parse_file_header(mm, 0, str(path))
        if stats_only_header:
            return header, [], skipped
        records = []
        for pos, plen in _walk(mm, header.header_len, skipped):
            body = pos + _REC_PREFIX.size
            (gulp_index, first_sample, align, _r, n_drop, n_search, _r2) = \
                _REC_FIXED.unpack_from(mm, body)
            if sample_range is not None and not (
                    first_sample < sample_range[1] and
                    first_sample + header.gulp_len > sample_range[0]):
                continue
            payload = mm[body:body + plen]
            (crc,) = struct.unpack_from("<I", mm, body + plen)
            if zlib.crc32(payload) != crc:
                skipped["crc"] += 1
                continue
            if align != 1:
                skipped["misaligned"] += 1
                continue
            try:
                beams = _decode_beams(payload, _REC_FIXED.size, header, wanted)
            except _BadRecord:
                skipped["malformed"] += 1
                continue
            records.append(GulpRecord(gulp_index, first_sample, align, n_drop, n_search,
                                      beams, header))
        return header, records, skipped
    finally:
        mm.close()


def _as_beam_set(beams):
    if beams is None:
        return None
    if isinstance(beams, (int, np.integer)):
        return {int(beams)}
    return {int(b) for b in beams}


def _warn_skipped(path: Path, skipped: dict) -> None:
    bad = {k: v for k, v in skipped.items() if v and k != "torn_tail"}
    if bad:
        warnings.warn(f"{path}: skipped unusable records {bad}", HellaMaskWarning,
                      stacklevel=3)


def read_file(path, *, beams=None, sample_range=None) -> HmrFile:
    """Read one record file.

    `beams` is a global beam index or an iterable of them (None: every beam);
    `sample_range` is (start, stop) in absolute samples, stop exclusive, and
    keeps the gulps that overlap it. Records with a bad CRC, no end magic or
    alignment_ok != 1 are skipped and counted in `HmrFile.skipped`. A bad file
    header raises HmrFormatError.
    """
    path = Path(path)
    header, records, skipped = _scan_file(path, _as_beam_set(beams), sample_range)
    _warn_header(header)
    _warn_skipped(path, skipped)
    return HmrFile(path, header, records, skipped)


def _stream_files(root, utc_start: str, beam: int) -> list:
    """Record files, in gulp order, of the stream that contains `beam`."""
    if not Path(root).is_dir():
        raise FileNotFoundError(f"mask record root {root} is not a directory")
    d = Path(root) / utc_start
    if not d.is_dir():
        return []
    groups: dict = {}
    for p in sorted(d.iterdir()):
        m = _FILE_NAME.match(p.name)
        if m:
            groups.setdefault(int(m.group(1)), []).append(p)
    for beam0 in sorted(groups):
        for p in groups[beam0]:
            try:
                header, _, _ = _scan_file(p, None, None, stats_only_header=True)
            except (HmrFormatError, OSError):
                continue
            if header.beam0 <= beam < header.beam0 + header.nbeam:
                return groups[beam0]
            break
    return []


def _read_stream(root, utc_start: str, beam: int, sample_range):
    """(records of `beam`, first readable header of its stream or None)."""
    beam = int(beam)
    by_first: dict = {}
    first_header = None
    for p in _stream_files(root, utc_start, beam):
        try:
            try:
                header, records, skipped = _scan_file(p, {beam}, sample_range)
            except FileNotFoundError:
                if not p.name.endswith(".part"):
                    raise
                p = p.with_name(p.name[:-len(".part")])     # the chunk closed since the listing
                header, records, skipped = _scan_file(p, {beam}, sample_range)
        except (HmrFormatError, OSError) as exc:
            if not (p.name.endswith(".part") and isinstance(exc, HmrFormatError)
                    and ("empty" in str(exc) or "truncated" in str(exc))):
                warnings.warn(f"{p}: unreadable record file ({exc})", HellaMaskWarning,
                              stacklevel=3)
            continue
        first_header = first_header or header
        _warn_header(header)
        _warn_skipped(p, skipped)
        for rec in records:
            old = by_first.get(rec.first_sample)
            if old is None or header.process_start_unix >= old.header.process_start_unix:
                by_first[rec.first_sample] = rec
    return [by_first[k] for k in sorted(by_first)], first_header


def read_records(root, utc_start: str, beam: int, sample_range=None) -> list:
    """Usable gulp records of `beam`, ascending first_sample.

    Reads `<root>/<utc_start>/hmask_b<beam0:03d>_*.hmr` and `.hmr.part` of the
    stream that contains `beam` (from the file headers). `sample_range` is
    (start, stop), stop exclusive, in absolute samples. Each record's `beams`
    holds only this beam. A gulp present in two files (hella restarted) is
    taken from the file of the later process. Returns [] when nothing exists.
    """
    return _read_stream(root, utc_start, beam, sample_range)[0]


# ---------------------------------------------------------------------------
# window assembly
# ---------------------------------------------------------------------------

def window_mask(root, utc_start: str, beam: int, sample0: int, nsamp: int, *,
                fch1: float = FCH1_MHZ, foff: float = FOFF_MHZ) -> MaskWindow:
    """Hella's flags for `beam` over absolute samples [sample0, sample0 + nsamp).

    SumThreshold bins expand to st_mmin samples each, aligned to every gulp's
    first_sample. Samples no usable record covers get coverage False and False
    in every component (flags unknown). Where records overlap, flags are OR-ed.
    `fch1`, `foff` (MHz) label channel 0 and the channel step; hella records
    carry no frequency axis.
    """
    sample0, nsamp = int(sample0), int(nsamp)
    recs, stream_header = _read_stream(root, utc_start, beam, (sample0, sample0 + nsamp))
    nchans = {r.header.nchan for r in recs}
    if len(nchans) > 1:
        raise ValueError(f"record headers disagree on nchan: {sorted(nchans)}")
    ref = recs[0].header if recs else stream_header
    nchan, tsamp = (ref.nchan, ref.tsamp) if ref else (NCHAN, TSAMP_S)

    def blank():
        return np.zeros((nchan, nsamp), bool)

    static, chflag, st, whole = blank(), blank(), blank(), blank()
    coverage = np.zeros(nsamp, bool)
    searched = np.zeros(nsamp, bool)
    reasons = np.zeros((nchan, len(recs)), np.uint8)
    gulps, headers, seen = [], [], set()
    for gi, rec in enumerate(recs):
        h, bf = rec.header, rec.beams[0]
        lo_g = max(sample0 - rec.first_sample, 0)                  # gulp-relative overlap
        hi_g = min(sample0 + nsamp - rec.first_sample, h.gulp_len)
        w0 = rec.first_sample + lo_g - sample0
        w1 = w0 + (hi_g - lo_g)
        gulps.append(WindowGulp(rec.gulp_index, rec.first_sample, w0, w1))
        if h.content_key() not in seen:
            seen.add(h.content_key())
            headers.append(h)
        coverage[w0:w1] = True
        if bf.beam - h.beam0 < rec.n_beams_searched:
            searched[w0:w1] = True
        static[h.flag1:min(h.flag2, nchan), w0:w1] = True
        chflag[bf.chan, w0:w1] = True
        whole[bf.whole, w0:w1] = True
        np.bitwise_or.at(reasons[:, gi], bf.chan, bf.reason)
        if h.st_nbin and h.st_mmin:
            hi_s = min(hi_g, h.st_nbin * h.st_mmin)
            if hi_s > lo_g:
                b0, b1 = lo_g // h.st_mmin, -(-hi_s // h.st_mmin)
                rep = np.repeat(bf.st_dense(nchan, h.st_nbin)[:, b0:b1], h.st_mmin, axis=1)
                off = lo_g - b0 * h.st_mmin
                st[:, w0:w0 + hi_s - lo_g] |= rep[:, off:off + hi_s - lo_g]
    return MaskWindow(int(beam), sample0, float(tsamp), float(fch1), float(foff),
                      static | chflag | st | whole, static, chflag, st, whole, reasons,
                      coverage, searched, gulps, headers)


def summarize(win: MaskWindow) -> dict:
    """Window statistics for the event summary; None values when nothing is covered.

    `flagged_fraction` and `channels_fully_flagged` count only channels outside
    the static band and only covered samples.
    """
    cov = win.coverage
    out = {"coverage": float(cov.mean()) if cov.size else 0.0,
           "searched": float(win.searched.mean()) if cov.size else 0.0,
           "flagged_fraction": None, "channels_fully_flagged": None,
           "static_channels": int(win.static[:, cov].any(axis=1).sum()) if cov.any() else 0,
           "gulps": len(win.gulps)}
    if cov.any():
        dyn = ~win.static[:, cov].any(axis=1)
        comb = win.combined[:, cov][dyn]
        out["flagged_fraction"] = float(comb.mean()) if comb.size else 0.0
        out["channels_fully_flagged"] = int(comb.all(axis=1).sum()) if comb.size else 0
    return out


# ---------------------------------------------------------------------------
# per-event mask file
# ---------------------------------------------------------------------------

_PACKED = ("combined", "static", "channel_flags", "sumthreshold", "whole_channel")


def save_event_mask(path, win: MaskWindow) -> Path:
    """Write `win` as a mask.npz (docs/hella_masks.md); written to a temp name, then renamed."""
    path = Path(path)
    arrays = {k: np.packbits(getattr(win, k), axis=-1, bitorder="little") for k in _PACKED}
    arrays["channel_reasons"] = np.ascontiguousarray(win.channel_reasons, np.uint8)
    arrays["coverage"] = np.packbits(win.coverage, bitorder="little")
    arrays["searched"] = np.packbits(win.searched, bitorder="little")
    arrays["meta"] = np.array(json.dumps(win.to_meta()))
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)   # no partial file left behind
        raise
    return path


def load_event_mask(path) -> MaskWindow:
    """Read a mask.npz written by `save_event_mask`; arrays come back as bool."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("schema") != MASK_SCHEMA:
            raise ValueError(f"{path}: unsupported mask schema {meta.get('schema')!r}")
        nchan, nsamp = meta["shape"]

        def unpack(key):
            return np.unpackbits(z[key], axis=-1, count=nsamp, bitorder="little").astype(bool)

        comps = {k: unpack(k) for k in _PACKED}
        cov, srch = unpack("coverage"), unpack("searched")
        reasons = z["channel_reasons"].astype(np.uint8)
    return MaskWindow(
        beam=meta["beam"], sample0=meta["sample0"], tsamp=meta["tsamp"], fch1=meta["fch1"],
        foff=meta["foff"], channel_reasons=reasons, coverage=cov, searched=srch,
        gulps=[WindowGulp(*g) for g in meta["gulps"]],
        headers=[FileHeader.from_dict(h) for h in meta["headers"]], **comps)


# ---------------------------------------------------------------------------
# reference encoder
# ---------------------------------------------------------------------------

def encode_file_header(utc_start: str, *, obs_offset: int = 0, picoseconds: int = 0,
                       tsamp: float = TSAMP_S, bytes_per_sample: int = 0, beam0: int = 0,
                       nbeam: int = 64, nchan: int = NCHAN, gulp_len: int = GULP_LEN,
                       st_mmin: int = 16, st_nbin: int = 512, st_mmax: int = 512,
                       st_nb: int = 4, st_chi1: float = 8.0, st_rho: float = 1.5,
                       blank_cnt: int = 256, flag1: int = 0, flag2: int = 472,
                       process_start_unix: float = 0.0, pid: int = 0,
                       binary_md5: str = "0" * 32, cfg_text: str = "",
                       cfg_sha256: str = "") -> bytes:
    """File header bytes per the spec. bytes_per_sample 0 means nbeam * nchan * 2; an empty
    cfg_sha256 means the sha256 of cfg_text."""
    return FileHeader(
        utc_start, obs_offset, picoseconds, tsamp, bytes_per_sample, beam0, nbeam, nchan,
        gulp_len, st_mmin, st_nbin, st_mmax, st_nb, st_chi1, st_rho, blank_cnt, flag1, flag2,
        process_start_unix, pid, binary_md5, cfg_sha256, cfg_text).encode()


def encode_beam_block(flags: BeamFlags, nchan: int, st_nbin: int, encoding="auto") -> bytes:
    """One per-beam block. encoding: 0 runs, 1 bitmap, "auto" the smaller (runs on a tie)."""
    chan = np.asarray(flags.chan, np.uint16)
    cf = np.zeros(len(chan), _CHAN_FLAG)
    cf["chan"], cf["reason"] = chan, np.asarray(flags.reason, np.uint8)
    whole = np.asarray(flags.whole, "<u2")
    if flags.st_runs is not None:
        runs = np.asarray(flags.st_runs, np.uint16).reshape(-1, 3)
    else:
        runs = _runs_from_dense(flags.st_dense(nchan, st_nbin))
    if encoding == "auto":
        bitmap = 4 + 6 * len(runs) > _bitmap_bytes(nchan, st_nbin)
    elif encoding in (0, 1):
        bitmap = encoding == 1
    else:
        raise ValueError(f"encoding must be 0, 1 or 'auto', got {encoding!r}")
    parts = [struct.pack("<BBH", int(bitmap), 0, len(cf)), cf.tobytes(),
             struct.pack("<H", len(whole)), whole.tobytes()]
    if bitmap:
        dense = flags.st_dense(nchan, st_nbin)
        parts.append(np.packbits(dense.ravel(), bitorder="little").tobytes())
    else:
        parts += [struct.pack("<I", len(runs)), runs.astype("<u2").tobytes()]
    return b"".join(parts)


def encode_gulp_record(header: FileHeader, gulp_index: int, first_sample: int, beams: Sequence,
                       *, alignment_ok: int = 1, n_dropped_before: int = 0,
                       n_beams_searched: Optional[int] = None, encoding="auto") -> bytes:
    """One gulp record (GULP magic to EOGR). `beams`: header.nbeam BeamFlags, beam0 first."""
    if len(beams) != header.nbeam:
        raise ValueError(f"need {header.nbeam} beam blocks, got {len(beams)}")
    if n_beams_searched is None:
        n_beams_searched = header.nbeam
    payload = _REC_FIXED.pack(gulp_index, first_sample, alignment_ok, b"\0\0\0",
                              n_dropped_before, n_beams_searched, 0)
    payload += b"".join(encode_beam_block(b, header.nchan, header.st_nbin, encoding)
                        for b in beams)
    return (_REC_PREFIX.pack(GULP_MAGIC, len(payload)) + payload +
            struct.pack("<I", zlib.crc32(payload)) + END_MAGIC)


def write_record_file(path, header: FileHeader, records: Iterable) -> Path:
    """Write header and records to `path` (name it .hmr, or .hmr.part for an open chunk).

    `records` holds GulpRecord objects or dicts of encode_gulp_record keywords
    (gulp_index, first_sample, beams, ...).
    """
    path = Path(path)
    with open(path, "wb") as fh:
        fh.write(header.encode())
        for r in records:
            if isinstance(r, GulpRecord):
                r = dict(gulp_index=r.gulp_index, first_sample=r.first_sample,
                         beams=r.beams, alignment_ok=r.alignment_ok,
                         n_dropped_before=r.n_dropped_before,
                         n_beams_searched=r.n_beams_searched)
            fh.write(encode_gulp_record(header, **r))
    return path
