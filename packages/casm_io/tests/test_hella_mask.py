"""Tests for casm_io.candidates.hella_mask: record format, reader, window, mask.npz."""

import hashlib
import json
import struct
import warnings
import zlib

import numpy as np
import pytest

from casm_io.candidates import hella_mask as hm
from tests.hmask_builders import (GULP, MMIN, NBEAM, NBIN, NCHAN, UTC, gulp, make_header,
                                  stream_dir, write_chunk)

FS0 = 5003      # first_sample of gulp 0, not a multiple of the bin or gulp size


def contiguous(h, n, per_beam_of=lambda g: None, **kw):
    return [gulp(h, g, FS0 + g * GULP, per_beam_of(g), **kw) for g in range(n)]


def record_spans(h, gulps):
    """(start, length) of every record in a file made by write_record_file."""
    pos, spans = len(h.encode()), []
    for g in gulps:
        n = len(hm.encode_gulp_record(h, **g))
        spans.append((pos, n))
        pos += n
    return spans


# ---------------------------------------------------------------------------
# bytes match the spec
# ---------------------------------------------------------------------------

def test_file_header_bytes_match_spec():
    cfg = b"INPUT DADA\nNBEAM 64\n"
    sha = hashlib.sha256(cfg).hexdigest().encode()
    h = make_header(obs_offset=123456789, picoseconds=7, beam0=64, nbeam=64, nchan=3072,
                    gulp_len=8192, st_mmin=16, st_nbin=512, st_chi1=8.0, st_rho=1.5, st_nb=4, blank_cnt=256,
                    flag1=0, flag2=472, process_start_unix=1.7e9, pid=4242,
                    binary_md5="ab" * 16, cfg_text=cfg.decode())
    sizes = [4, 2, 4, 32, 8, 8, 8, 4, 2, 2, 2, 2, 4, 2, 2, 2, 2, 4, 4, 2, 2, 2, 8, 4, 32, 64, 4]
    header_len = sum(sizes) + len(cfg) + 4
    exp = (b"HMR1" + struct.pack("<H", 1) + struct.pack("<I", header_len)
           + UTC.encode().ljust(32, b"\0") + struct.pack("<Q", 123456789) + struct.pack("<Q", 7)
           + struct.pack("<d", h.tsamp) + struct.pack("<I", 64 * 3072 * 2)
           + struct.pack("<HHHH", 64, 64, 3072, 0) + struct.pack("<I", 8192)
           + struct.pack("<HHHH", 16, 512, 512, 4) + struct.pack("<ff", 8.0, 1.5)
           + struct.pack("<H", 256) + struct.pack("<HH", 0, 472) + struct.pack("<d", 1.7e9)
           + struct.pack("<I", 4242) + b"ab" * 16 + sha + struct.pack("<I", len(cfg)) + cfg)
    exp += struct.pack("<I", zlib.crc32(exp))
    got = h.encode()
    assert got == exp
    assert hm.encode_file_header(
        UTC, obs_offset=123456789, picoseconds=7, beam0=64, nbeam=64, nchan=3072, gulp_len=8192,
        tsamp=h.tsamp, flag2=472, process_start_unix=1.7e9, pid=4242, binary_md5="ab" * 16,
        cfg_text=cfg.decode()) == exp
    assert len(got) == header_len


def test_gulp_record_bytes_match_spec_runs_and_bitmap():
    h = make_header(nbeam=1, nchan=64, st_nbin=64, gulp_len=1024)
    mask = np.zeros((64, 64), bool)
    mask[0, 1:3] = True
    mask[3, 0] = True
    sparse = hm.BeamFlags.from_dense(0, st_mask=mask, reasons={2: 5}, whole=[1])
    blk = (struct.pack("<BBH", 0, 0, 1) + struct.pack("<HBB", 2, 5, 0) + struct.pack("<H", 1)
           + struct.pack("<H", 1) + struct.pack("<I", 2) + struct.pack("<HHH", 0, 1, 2)
           + struct.pack("<HHH", 3, 0, 1))
    payload = struct.pack("<IQB3sIHH", 9, 4_000_000_000, 1, b"\0" * 3, 2, 1, 0) + blk
    exp = (b"GULP" + struct.pack("<I", len(payload)) + payload
           + struct.pack("<I", zlib.crc32(payload)) + b"EOGR")
    assert hm.encode_gulp_record(h, 9, 4_000_000_000, [sparse], n_dropped_before=2) == exp

    dense = np.random.default_rng(0).random((64, 64)) < 0.5
    bm = hm.encode_beam_block(hm.BeamFlags.from_dense(0, st_mask=dense), 64, 64)
    assert bm[0] == 1
    assert len(bm) == 4 + 2 + (64 * 64) // 8            # header, n_whole, bitmap
    assert bm[-512:] == np.packbits(dense.ravel(), bitorder="little").tobytes()
    one = np.zeros((64, 64), bool)
    one[0, 3] = one[1, 0] = True
    raw = hm.encode_beam_block(hm.BeamFlags.from_dense(0, st_mask=one), 64, 64, encoding=1)
    body = raw[4 + 2:]
    assert body[0] == 0x08 and body[8] == 0x01          # chan 0 bin 3, chan 1 bin 0
    assert sum(body) == 0x09


@pytest.mark.parametrize("n_runs,encoding", [(10, 0), (11, 1)])
def test_auto_encoding_picks_bitmap_when_runs_are_longer(n_runs, encoding):
    nchan, nbin = 64, 8                                  # bitmap 64 B; runs 4 + 6n B
    mask = np.zeros((nchan, nbin), bool)
    mask[:n_runs, 0] = True
    blk = hm.encode_beam_block(hm.BeamFlags.from_dense(0, st_mask=mask), nchan, nbin)
    assert blk[0] == encoding
    for enc in (0, 1):
        forced = hm.encode_beam_block(hm.BeamFlags.from_dense(0, st_mask=mask), nchan, nbin, enc)
        assert forced[0] == enc


def test_encoding_argument_validated():
    with pytest.raises(ValueError):
        hm.encode_beam_block(hm.BeamFlags(0), 4, 8, encoding=2)
    h = make_header()
    with pytest.raises(ValueError, match="beam blocks"):
        hm.encode_gulp_record(h, 0, 0, [hm.BeamFlags(0)])


# ---------------------------------------------------------------------------
# round trips
# ---------------------------------------------------------------------------

def test_roundtrip_runs_and_bitmap_all_beams(tmp_path):
    h = make_header()
    rng = np.random.default_rng(3)
    dens = [0.0, 0.01, 0.2, 0.6]            # empty and sparse take runs, the others the bitmap
    truth, gulps = {}, []
    for g in range(3):
        per = {}
        for i in range(NBEAM):
            m = rng.random((NCHAN, NBIN)) < dens[i]
            reasons = {int(c): int(rng.integers(1, 16)) for c in rng.choice(NCHAN, 4, False)}
            whole = sorted(int(c) for c in rng.choice(NCHAN, 2, False))
            truth[(g, i)] = (m, reasons, whole)
            per[i] = dict(st=list(zip(*np.nonzero(m))), reasons=reasons, whole=whole)
        gulps.append(gulp(h, g, FS0 + g * GULP, per, n_dropped_before=g, n_beams_searched=NBEAM - g))
    path = write_chunk(tmp_path, h, gulps)
    f = hm.read_file(path)
    assert f.skipped == dict(crc=0, torn=0, torn_tail=0, malformed=0, misaligned=0)
    assert [r.gulp_index for r in f.records] == [0, 1, 2]
    assert f.header.to_dict() == h.to_dict() | {"file": path.name}
    enc_seen = set()
    for rec in f.records:
        assert rec.first_sample == FS0 + rec.gulp_index * GULP
        assert rec.n_dropped_before == rec.gulp_index
        assert rec.n_beams_searched == NBEAM - rec.gulp_index
        assert [b.beam for b in rec.beams] == list(range(NBEAM))
        for i, b in enumerate(rec.beams):
            m, reasons, whole = truth[(rec.gulp_index, i)]
            np.testing.assert_array_equal(b.st_dense(NCHAN, NBIN), m)
            assert dict(zip(b.chan.tolist(), b.reason.tolist())) == reasons
            assert b.whole.tolist() == whole
            enc_seen.add((i, b.st_encoding))
    assert {e for i, e in enc_seen if i in (0, 1)} == {0}
    assert {e for i, e in enc_seen if i == 3} == {1}
    # a decoded file encodes back to the same bytes
    again = hm.write_record_file(tmp_path / "again.hmr", f.header, f.records)
    assert again.read_bytes() == path.read_bytes()


def test_read_file_selects_beams_and_checks_header_fields(tmp_path):
    h = make_header(beam0=8, process_start_unix=1.5e9, pid=77, binary_md5="c" * 32,
                    flag1=2, flag2=5, blank_cnt=100)
    path = write_chunk(tmp_path, h, contiguous(h, 2, lambda g: {9: dict(whole=[4])}))
    f = hm.read_file(path, beams=9)
    assert all([b.beam for b in r.beams] == [9] for r in f.records)
    assert f.records[0].beam(9).whole.tolist() == [4]
    with pytest.raises(KeyError):
        f.records[0].beam(10)
    got = f.header
    assert (got.beam0, got.nbeam, got.nchan, got.gulp_len) == (8, NBEAM, NCHAN, GULP)
    assert (got.flag1, got.flag2, got.blank_cnt, got.pid) == (2, 5, 100, 77)
    assert got.binary_md5 == "c" * 32 and got.cfg_text == h.cfg_text
    assert got.cfg_sha256 == h.cfg_sha256 and len(got.cfg_sha256) == 64
    assert got.expected_first_sample(3) == h.obs_offset // got.bytes_per_sample + 3 * GULP


def test_sumthreshold_off_header(tmp_path):
    h = make_header(st_mmin=0, st_nbin=0, st_mmax=0, st_nb=0, st_chi1=0.0, st_rho=0.0)
    path = write_chunk(tmp_path, h, [gulp(h, 0, FS0, {1: dict(reasons={5: 1}, whole=[6])})])
    win = hm.window_mask(tmp_path, UTC, 1, FS0, 64)
    assert not win.sumthreshold.any()
    assert win.channel_flags[5].all() and win.whole_channel[6].all()
    assert hm.read_file(path).records[0].beams[1].st_dense(NCHAN, 0).shape == (NCHAN, 0)


# ---------------------------------------------------------------------------
# damaged records
# ---------------------------------------------------------------------------

def damaged(tmp_path, mutate, n=4, **kw):
    """Write n gulps, apply mutate(data, spans) to the file bytes and read it back."""
    h = make_header()
    gulps = contiguous(h, n, lambda g: {0: dict(whole=[g + 1])}, **kw)
    path = write_chunk(tmp_path, h, gulps)
    data = bytearray(path.read_bytes())
    mutate(data, record_spans(h, gulps))
    path.write_bytes(bytes(data))
    return path


def test_bad_crc_record_is_skipped(tmp_path):
    def flip(data, spans):
        data[spans[1][0] + 8 + 30] ^= 0xFF

    path = damaged(tmp_path, flip)
    with pytest.warns(hm.HellaMaskWarning, match="skipped"):
        f = hm.read_file(path)
    assert [r.gulp_index for r in f.records] == [0, 2, 3]
    assert f.skipped["crc"] == 1 and f.skipped["torn"] == 0


def test_stored_crc_wrong_is_skipped(tmp_path):
    def smash(data, spans):
        start, n = spans[2]
        data[start + n - 8:start + n - 4] = b"\0\0\0\0"

    f = pytest.warns(hm.HellaMaskWarning, hm.read_file, damaged(tmp_path, smash))
    assert [r.gulp_index for r in f.records] == [0, 1, 3]


def test_torn_tail_is_skipped_without_warning(tmp_path):
    def cut(data, spans):
        del data[spans[3][0] + spans[3][1] // 2:]

    path = damaged(tmp_path, cut)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = hm.read_file(path)
    assert [r.gulp_index for r in f.records] == [0, 1, 2]
    assert f.skipped["torn_tail"] == 1


def test_missing_end_magic_mid_file_is_skipped(tmp_path):
    def kill(data, spans):
        start, n = spans[1]
        data[start + n - 4:start + n] = b"XXXX"

    f = pytest.warns(hm.HellaMaskWarning, hm.read_file, damaged(tmp_path, kill))
    assert [r.gulp_index for r in f.records] == [0, 2, 3]
    assert f.skipped["torn"] == 1


def test_corrupt_length_resyncs_on_next_record(tmp_path):
    def huge(data, spans):
        data[spans[1][0] + 4:spans[1][0] + 8] = struct.pack("<I", 0xFFFFFF00)

    f = pytest.warns(hm.HellaMaskWarning, hm.read_file, damaged(tmp_path, huge))
    assert [r.gulp_index for r in f.records] == [0, 2, 3]


def test_alignment_ok_zero_is_skipped(tmp_path):
    h = make_header()
    gulps = [gulp(h, 0, FS0), gulp(h, 1, FS0 + GULP, alignment_ok=0),
             gulp(h, 2, FS0 + 2 * GULP, alignment_ok=0)]
    f = pytest.warns(hm.HellaMaskWarning, hm.read_file, write_chunk(tmp_path, h, gulps))
    assert [r.gulp_index for r in f.records] == [0]
    assert f.skipped["misaligned"] == 2
    with pytest.warns(hm.HellaMaskWarning):
        win = hm.window_mask(tmp_path, UTC, 0, FS0, 3 * GULP)
    assert win.coverage[:GULP].all() and not win.coverage[GULP:].any()


def test_malformed_payload_with_valid_crc_is_skipped(tmp_path):
    h = make_header(nbeam=1)
    good = gulp(h, 0, FS0)
    payload = struct.pack("<IQB3sIHH", 1, FS0 + GULP, 1, b"\0" * 3, 0, 1, 0) + b"\x07\0\0\0"
    bad = (b"GULP" + struct.pack("<I", len(payload)) + payload
           + struct.pack("<I", zlib.crc32(payload)) + b"EOGR")        # encoding byte 7
    path = write_chunk(tmp_path, h, [good])
    path.write_bytes(path.read_bytes() + bad)
    f = pytest.warns(hm.HellaMaskWarning, hm.read_file, path)
    assert [r.gulp_index for r in f.records] == [0] and f.skipped["malformed"] == 1


def test_bad_header_crc_raises_and_read_records_skips_the_file(tmp_path):
    h = make_header()
    path = write_chunk(tmp_path, h, contiguous(h, 1))
    data = bytearray(path.read_bytes())
    data[50] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(hm.HmrFormatError, match="CRC"):
        hm.read_file(path)
    assert hm.read_records(tmp_path, UTC, 0) == []
    path.write_bytes(b"")
    with pytest.raises(hm.HmrFormatError):
        hm.read_file(path)


def test_cfg_text_outside_ascii_does_not_break_the_reader(tmp_path):
    h = make_header(cfg_text="INPUT DADA\n# caf\xe9\n")
    path = write_chunk(tmp_path, h, contiguous(h, 1))
    got = hm.read_file(path).header
    assert got.cfg_text == h.cfg_text and got.header_len == len(h.encode())
    assert got.encode() == h.encode()


def test_header_validation_errors(tmp_path):
    for mutate, msg in [(lambda d: d.__setitem__(slice(0, 4), b"NOPE"), "magic"),
                        (lambda d: d.__setitem__(slice(4, 6), struct.pack("<H", 2)), "version")]:
        data = bytearray(make_header().encode())
        mutate(data)
        with pytest.raises(hm.HmrFormatError, match=msg):
            hm.parse_file_header(bytes(data))
    with pytest.raises(hm.HmrFormatError, match="truncated"):
        hm.parse_file_header(make_header().encode()[:100])


# ---------------------------------------------------------------------------
# window assembly
# ---------------------------------------------------------------------------

def three_gulp_root(tmp_path):
    """Gulps 0-2: channel 10 flagged in gulps 0 and 2 only, assorted bins and whole rows."""
    h = make_header()
    per = {
        0: {1: dict(reasons={10: hm.REASON_BANDPASS_VAR}, st=[(7, 6), (6, 7)])},
        1: {1: dict(st=[(5, 3)], whole=[4])},
        2: {1: dict(reasons={10: hm.REASON_ST_VAR | hm.REASON_SPEC_RULE}, st=[(8, 0)])},
    }
    write_chunk(tmp_path, h, contiguous(h, 3, lambda g: per[g]))
    return h


def test_window_spans_three_gulps_with_changing_channel_state(tmp_path):
    three_gulp_root(tmp_path)
    s0, n = FS0 + 100, 28 + GULP + 50      # last 28 samples of gulp 0, all of 1, first 50 of 2
    win = hm.window_mask(tmp_path, UTC, 1, s0, n)
    assert win.combined.shape == (NCHAN, n) and win.combined.dtype == bool
    assert [tuple(g) for g in win.gulps] == [(0, FS0, 0, 28), (1, FS0 + GULP, 28, 28 + GULP),
                                             (2, FS0 + 2 * GULP, 28 + GULP, n)]
    expect10 = np.zeros(n, bool)
    expect10[:28] = expect10[28 + GULP:] = True
    np.testing.assert_array_equal(win.channel_flags[10], expect10)
    assert win.channel_flags.sum() == expect10.sum()
    np.testing.assert_array_equal(win.channel_reasons[10], [1, 0, 6])
    assert win.channel_reasons.shape == (NCHAN, 3) and win.channel_reasons.dtype == np.uint8
    # whole row only in gulp 1
    assert win.whole_channel[4].tolist() == [False] * 28 + [True] * GULP + [False] * 50
    assert win.whole_channel.sum() == GULP
    # static band [0, 3) everywhere
    assert win.static[:3].all() and not win.static[3:].any()
    # bins expand to MMIN samples from each gulp's first sample, clipped at the window edge
    st = win.sumthreshold
    idx = (FS0 + GULP + 3 * MMIN) - s0          # gulp 1, bin 3 of channel 5
    assert idx == 28 + 48
    row5 = np.zeros(n, bool)
    row5[idx:idx + MMIN] = True
    np.testing.assert_array_equal(st[5], row5)
    row7 = np.zeros(n, bool)                    # gulp 0 bin 6 = rel 96..112, window starts at rel 100
    row7[:12] = True
    np.testing.assert_array_equal(st[7], row7)
    row6 = np.zeros(n, bool)                    # gulp 0 bin 7 = rel 112..128
    row6[12:28] = True
    np.testing.assert_array_equal(st[6], row6)
    row8 = np.zeros(n, bool)                    # gulp 2 bin 0 = rel 0..16, abs FS0 + 256
    row8[28 + GULP:28 + GULP + MMIN] = True
    np.testing.assert_array_equal(st[8], row8)
    np.testing.assert_array_equal(
        win.combined, win.static | win.channel_flags | win.sumthreshold | win.whole_channel)
    assert win.coverage.all() and win.searched.all()
    assert (win.beam, win.sample0, win.nchan, win.nsamp) == (1, s0, NCHAN, n)
    assert win.tsamp == pytest.approx(1.048576e-3)
    assert (win.fch1, win.foff) == (484.375, -125.0 / 4096)
    assert len(win.headers) == 1 and win.headers[0].cfg_text == "INPUT DADA\nNBEAM 4\n"


def test_window_edges_and_coverage_gaps(tmp_path):
    h = make_header()
    gulps = [gulp(h, 0, FS0, {0: dict(reasons={9: 1})}),
             gulp(h, 1, FS0 + GULP, {0: dict(reasons={9: 1})}),
             # gulp 2 dropped by the writer; the next record says so
             gulp(h, 3, FS0 + 3 * GULP, {0: dict(reasons={9: 1})}, n_dropped_before=1)]
    write_chunk(tmp_path, h, gulps)
    recs = hm.read_records(tmp_path, UTC, 0)
    assert [(r.gulp_index, r.n_dropped_before) for r in recs] == [(0, 0), (1, 0), (3, 1)]
    s0, n = FS0 - 10, 10 + 4 * GULP + 7        # starts before the first gulp, ends after the last
    win = hm.window_mask(tmp_path, UTC, 0, s0, n)
    covered = np.zeros(n, bool)
    covered[10:10 + 2 * GULP] = True
    covered[10 + 3 * GULP:10 + 4 * GULP] = True
    np.testing.assert_array_equal(win.coverage, covered)
    np.testing.assert_array_equal(win.searched, covered)
    for comp in (win.combined, win.static, win.channel_flags, win.sumthreshold,
                 win.whole_channel):
        assert not comp[:, ~covered].any()        # flags unknown there, never set
    np.testing.assert_array_equal(win.channel_flags[9], covered)
    assert [g.gulp_index for g in win.gulps] == [0, 1, 3]
    assert win.channel_reasons.shape == (NCHAN, 3)
    s = hm.summarize(win)
    assert s["coverage"] == pytest.approx(covered.mean()) and s["gulps"] == 3


def test_window_with_no_records(tmp_path):
    h = make_header()
    write_chunk(tmp_path, h, contiguous(h, 1))
    far = hm.window_mask(tmp_path, UTC, 0, FS0 + 50 * GULP, 40)
    assert far.combined.shape == (NCHAN, 40) and not far.coverage.any() and far.gulps == []
    assert far.channel_reasons.shape == (NCHAN, 0)
    assert hm.window_mask(tmp_path, UTC, 77, FS0, 40).coverage.sum() == 0     # no such beam
    assert hm.window_mask(tmp_path, "2026-01-01-00:00:00", 0, FS0, 40).coverage.sum() == 0
    assert hm.summarize(far)["flagged_fraction"] is None
    with pytest.raises(FileNotFoundError):
        hm.window_mask(tmp_path / "missing", UTC, 0, FS0, 40)


def test_sample_range_is_half_open_and_keeps_overlapping_gulps(tmp_path):
    h = make_header()
    write_chunk(tmp_path, h, contiguous(h, 3))
    idx = lambda lo, hi: [r.gulp_index for r in hm.read_records(tmp_path, UTC, 0, (lo, hi))]
    assert idx(FS0 + GULP, FS0 + 2 * GULP) == [1]
    assert idx(FS0 + GULP - 1, FS0 + 2 * GULP + 1) == [0, 1, 2]
    assert idx(FS0 + GULP - 1, FS0 + GULP) == [0]
    assert idx(FS0 + 3 * GULP, FS0 + 4 * GULP) == []
    assert idx(0, 10**9) == [0, 1, 2]
    assert [r.gulp_index for r in hm.read_records(tmp_path, UTC, 0)] == [0, 1, 2]


def test_n_beams_searched_gives_the_searched_mask(tmp_path):
    h = make_header(beam0=4)
    write_chunk(tmp_path, h, [gulp(h, 0, FS0, n_beams_searched=2),
                              gulp(h, 1, FS0 + GULP, n_beams_searched=NBEAM)])
    for beam, first in [(4, True), (5, True), (6, False), (7, False)]:
        win = hm.window_mask(tmp_path, UTC, beam, FS0, 2 * GULP)
        assert win.coverage.all()
        assert win.searched[:GULP].all() == first and win.searched[GULP:].all()


def test_streams_and_open_chunks(tmp_path):
    a = make_header(beam0=0)
    b = make_header(beam0=4)
    write_chunk(tmp_path, a, contiguous(a, 4, lambda g: {2: dict(whole=[1])}))
    # closed chunk of gulps 0-1, open .part chunk of gulps 2-3 with a torn last record
    gl = contiguous(b, 4, lambda g: {6: dict(whole=[2]), 4: dict(whole=[5])})
    write_chunk(tmp_path, b, gl[:2], first_gulp=0)
    part = write_chunk(tmp_path, b, gl[2:], first_gulp=2, part=True)
    part.write_bytes(part.read_bytes()[:-40])
    win = hm.window_mask(tmp_path, UTC, 6, FS0, 4 * GULP)
    assert win.whole_channel[2, :3 * GULP].all() and not win.whole_channel[1].any()
    assert not win.whole_channel[5].any()               # beam 4's row is not beam 6's
    assert win.coverage[:3 * GULP].all() and not win.coverage[3 * GULP:].any()
    win2 = hm.window_mask(tmp_path, UTC, 2, FS0, 4 * GULP)
    assert win2.whole_channel[1].all() and win2.coverage.all()
    assert hm.window_mask(tmp_path, UTC, 8, FS0, GULP).coverage.sum() == 0


def test_chunk_closed_between_listing_and_reading(tmp_path, monkeypatch):
    h = make_header()
    closed = write_chunk(tmp_path, h, contiguous(h, 2))
    ghost = closed.with_name(closed.name + ".part")           # listed as open, renamed since
    monkeypatch.setattr(hm, "_stream_files", lambda *a: [ghost])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert [r.gulp_index for r in hm.read_records(tmp_path, UTC, 0)] == [0, 1]


def test_open_chunk_with_unfinished_header_is_ignored_quietly(tmp_path):
    h = make_header()
    write_chunk(tmp_path, h, contiguous(h, 1), first_gulp=0)
    part = stream_dir(tmp_path) / "hmask_b000_g0000001.hmr.part"
    part.write_bytes(h.encode()[:60])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert [r.gulp_index for r in hm.read_records(tmp_path, UTC, 0)] == [0]
    closed_bad = stream_dir(tmp_path) / "hmask_b000_g0000002.hmr"
    closed_bad.write_bytes(h.encode()[:60])
    with pytest.warns(hm.HellaMaskWarning, match="unreadable"):
        hm.read_records(tmp_path, UTC, 0)


def test_gulp_in_two_files_comes_from_the_later_process(tmp_path):
    old = make_header(process_start_unix=100.0)
    new = make_header(process_start_unix=200.0)
    write_chunk(tmp_path, old, [gulp(old, 0, FS0, {0: dict(whole=[3])})], first_gulp=0)
    write_chunk(tmp_path, new, [gulp(new, 0, FS0, {0: dict(whole=[4])})], first_gulp=1)
    (rec,) = hm.read_records(tmp_path, UTC, 0)
    assert rec.beam(0).whole.tolist() == [4]


def test_overlapping_records_or_their_flags(tmp_path):
    h1, h2 = make_header(process_start_unix=1.0), make_header(process_start_unix=2.0)
    write_chunk(tmp_path, h1, [gulp(h1, 0, FS0, {0: dict(whole=[3])})], first_gulp=0)
    write_chunk(tmp_path, h2, [gulp(h2, 0, FS0 + 64, {0: dict(whole=[4])})], first_gulp=1)
    win = hm.window_mask(tmp_path, UTC, 0, FS0, GULP + 64)
    assert win.whole_channel[3, :GULP].all() and not win.whole_channel[3, GULP:].any()
    assert win.whole_channel[4, 64:].all() and not win.whole_channel[4, :64].any()
    assert win.coverage.all() and len(win.gulps) == 2


# ---------------------------------------------------------------------------
# mask.npz
# ---------------------------------------------------------------------------

def test_event_mask_npz_roundtrip(tmp_path):
    three_gulp_root(tmp_path)
    s0, n = FS0 + 100, 28 + GULP + 50
    win = hm.window_mask(tmp_path, UTC, 1, s0, n)
    out = tmp_path / "ev.mask.npz"
    assert hm.save_event_mask(out, win) == out
    assert not list(tmp_path.glob("*.tmp"))
    with np.load(out, allow_pickle=False) as z:
        assert set(z.files) == {"combined", "static", "channel_flags", "sumthreshold",
                                "whole_channel", "channel_reasons", "coverage", "searched",
                                "meta"}
        assert z["combined"].dtype == np.uint8 and z["combined"].shape == (NCHAN, -(-n // 8))
        np.testing.assert_array_equal(
            np.unpackbits(z["combined"], axis=-1, count=n, bitorder="little").astype(bool),
            win.combined)
        assert z["coverage"].shape == (-(-n // 8),)
        assert z["channel_reasons"].dtype == np.uint8 and z["channel_reasons"].shape == (NCHAN, 3)
        meta = json.loads(str(z["meta"]))
    assert meta["schema"] == 1 and meta["shape"] == [NCHAN, n]
    assert (meta["sample0"], meta["beam"]) == (s0, 1)
    assert meta["fch1"] == 484.375 and meta["foff"] == -125.0 / 4096
    assert meta["tsamp"] == pytest.approx(1.048576e-3)
    assert meta["gulps"] == [[0, FS0, 0, 28], [1, FS0 + GULP, 28, 28 + GULP],
                             [2, FS0 + 2 * GULP, 28 + GULP, n]]
    (hd,) = meta["headers"]
    assert "cfg_text" not in hd and hd["cfg_sha256"] == win.headers[0].cfg_sha256
    assert hd["file"].endswith(".hmr") and hd["beam0"] == 0 and hd["nbeam"] == NBEAM
    assert meta["cfg_sha256"] == win.headers[0].cfg_sha256

    back = hm.load_event_mask(out)
    for k in ("combined", "static", "channel_flags", "sumthreshold", "whole_channel",
              "channel_reasons", "coverage", "searched"):
        a, b = getattr(win, k), getattr(back, k)
        assert a.dtype == b.dtype and a.shape == b.shape, k
        np.testing.assert_array_equal(a, b, err_msg=k)
    assert back.gulps == win.gulps and (back.beam, back.sample0) == (1, s0)
    assert back.headers[0].cfg_text is None
    assert back.headers[0].cfg_sha256 == win.headers[0].cfg_sha256
    assert back.headers[0].to_dict() == win.headers[0].to_dict()
    assert (back.tsamp, back.fch1, back.foff) == (win.tsamp, win.fch1, win.foff)


def test_event_mask_roundtrip_with_gaps_and_unaligned_length(tmp_path):
    h = make_header()
    write_chunk(tmp_path, h, [gulp(h, 0, FS0, {0: dict(st=[(4, 1)])}),
                              gulp(h, 2, FS0 + 2 * GULP, {0: dict(st=[(4, 2)])})])
    win = hm.window_mask(tmp_path, UTC, 0, FS0 - 3, 3 * GULP + 5)       # 389 samples
    hm.save_event_mask(tmp_path / "g.npz", win)
    back = hm.load_event_mask(tmp_path / "g.npz")
    np.testing.assert_array_equal(back.combined, win.combined)
    np.testing.assert_array_equal(back.coverage, win.coverage)
    assert not back.coverage[3 + GULP:3 + 2 * GULP].any()


def test_load_event_mask_rejects_unknown_schema(tmp_path):
    three_gulp_root(tmp_path)
    win = hm.window_mask(tmp_path, UTC, 1, FS0, 64)
    out = hm.save_event_mask(tmp_path / "x.npz", win)
    with np.load(out) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    meta["schema"] = 9
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="schema"):
        hm.load_event_mask(tmp_path / "bad.npz")


def test_summarize_excludes_static_band_and_uncovered_samples(tmp_path):
    h = make_header()
    per = {0: dict(whole=[5], reasons={6: 1})}
    write_chunk(tmp_path, h, [gulp(h, 0, FS0, per)])
    win = hm.window_mask(tmp_path, UTC, 0, FS0, 2 * GULP)     # second gulp has no record
    s = hm.summarize(win)
    assert s["coverage"] == 0.5 and s["searched"] == 0.5 and s["gulps"] == 1
    assert s["static_channels"] == 3 and s["channels_fully_flagged"] == 2
    assert s["flagged_fraction"] == pytest.approx(2 / (NCHAN - 3))


# ---------------------------------------------------------------------------
# SCRUNCH detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg,fires", [
    ("INPUT DADA\n", False),
    ("SCRUNCH 1\n1 1 1e6 1\n", False),
    ("SCRUNCH 2\n1 1 1e6 1\n2 2 99999 1\n", True),
    ("SCRUNCH 1\n4 8 6.5 2\n", True),
    ("SCRUNCH 2\n1 1 1e6 1\n", True),            # stage missing
    ("SCRUNCH x\n", True),
    ("SCRUNCH 0\nNBEAM 4\n", False),
])
def test_scrunch_could_fire(cfg, fires):
    assert hm.scrunch_could_fire(cfg) is fires


def test_read_warns_when_cfg_has_firing_scrunch(tmp_path):
    quiet = make_header(cfg_text="SCRUNCH 1\n1 1 1e6 1\n")
    path = write_chunk(tmp_path, quiet, contiguous(quiet, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hm.read_file(path)
    loud = make_header(cfg_text="SCRUNCH 1\n8 4 6.0 1\n", utc_start="2026-10-14-00:00:00")
    write_chunk(tmp_path, loud, contiguous(loud, 1))
    with pytest.warns(hm.HellaMaskWarning, match="SCRUNCH"):
        hm.window_mask(tmp_path, "2026-10-14-00:00:00", 0, FS0, 64)


# ---------------------------------------------------------------------------
# deployed dimensions
# ---------------------------------------------------------------------------

def test_deployed_dimensions_roundtrip(tmp_path):
    h = hm.FileHeader(utc_start=UTC, beam0=128, nbeam=2, obs_offset=2 * 3072 * 2 * 8192 * 10,
                      cfg_text="FLAG1 0\nFLAG2 472\n")
    assert (h.nchan, h.gulp_len, h.st_nbin, h.st_mmin, h.flag2) == (3072, 8192, 512, 16, 472)
    rng = np.random.default_rng(5)
    sparse = rng.random((3072, 512)) < 0.0038
    dense = rng.random((3072, 512)) < 0.5
    fs = h.expected_first_sample(0)
    assert fs == 8192 * 10
    g = dict(gulp_index=0, first_sample=fs, beams=[
        hm.BeamFlags.from_dense(128, st_mask=sparse, reasons={480: 1, 481: 1}, whole=[600]),
        hm.BeamFlags.from_dense(129, st_mask=dense)])
    rec = hm.encode_gulp_record(h, **g)
    assert len(rec) < 12.7e6 and len(rec) > 196608          # one bitmap beam plus a small run list
    path = write_chunk(tmp_path, h, [g])
    win = hm.window_mask(tmp_path, UTC, 128, fs + 4000, 9728)
    assert win.combined.shape == (3072, 9728)
    in_gulp = slice(0, 8192 - 4000)
    expect = np.repeat(sparse, 16, axis=1)[:, 4000:]
    np.testing.assert_array_equal(win.sumthreshold[:, in_gulp], expect)
    assert not win.coverage[8192 - 4000:].any()
    assert win.static[:472, in_gulp].all() and not win.static[472:].any()
    assert win.channel_reasons[480, 0] == 1 and win.whole_channel[600, in_gulp].all()
    win1 = hm.window_mask(tmp_path, UTC, 129, fs, 8192)
    np.testing.assert_array_equal(win1.sumthreshold, np.repeat(dense, 16, axis=1))
    f = hm.read_file(path, beams=129)
    assert f.records[0].beams[0].st_encoding == 1 and f.skipped["crc"] == 0


def _write_mask_file(root, *, suffix=True):
    h = make_header(beam0=4)
    path = write_chunk(root, h, contiguous(h, 2))
    if suffix:
        path.rename(path.with_name(f"{path.stem}_p1234.hmr"))


def test_reads_writer_named_file(tmp_path):
    _write_mask_file(tmp_path)
    recs = hm.read_records(tmp_path, UTC, beam=5, sample_range=(FS0, FS0 + 2 * GULP))
    assert [r.first_sample for r in recs] == [FS0, FS0 + GULP]
    win = hm.window_mask(tmp_path, UTC, beam=5, sample0=FS0 + 8, nsamp=GULP)
    assert win.coverage.all()
    assert win.combined[:3].all()
    assert len(win.gulps) == 2


def test_reads_unsuffixed_file_name(tmp_path):
    _write_mask_file(tmp_path, suffix=False)
    recs = hm.read_records(tmp_path, UTC, beam=5)
    assert len(recs) == 2


def test_save_event_mask_leaves_no_temp_file_on_failure(tmp_path, monkeypatch):
    import os
    _write_mask_file(tmp_path)
    win = hm.window_mask(tmp_path, UTC, beam=5, sample0=FS0, nsamp=GULP)
    out = tmp_path / "ev.mask.npz"
    def boom(src, dst):
        raise OSError("rename failed")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        hm.save_event_mask(out, win)
    assert not out.exists()
    assert not (tmp_path / "ev.mask.npz.tmp").exists()
