"""convert_beam_dump on a small synthetic block dump: full output, beam subset and sample range."""
import numpy as np
import pytest

from casm_io.filterbank.beam_dump import HDR_SIZE, convert_beam_dump, open_dump_part
from casm_io.filterbank.header import read_sigproc_header

NCHAN, NINNER, NDUMP, BEAMS = 4, 3, 5, [65, 70]    # two requested beams in block 64-127
TSAMP_US = 1048.576


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    """Run in tmp_path and give relative output directories: filtool needs output
    paths under 80 characters, and an absolute tmp_path can be longer than that."""
    monkeypatch.chdir(tmp_path)


def write_parts(tmp_path, nparts=2):
    """Part k holds samples k*NDUMP*NINNER ...; value = 1000*beam_row + sample + chan/10."""
    paths = []
    for k in range(nparts):
        hdr = {"UTC_START": "2026-10-28-14:00:00", "PICOSECONDS": 0, "TSAMP": TSAMP_US,
               "NCHAN": NCHAN, "FREQ_START": 484.375, "CHANBW": -0.030517578125,
               "BEAM_DUMP_LIST": "3,65,70,200", "FIRST_BEAM": 64, "LAST_BEAM": 127,
               "BEAM_DUMP_SAMPS_PER_DUMP": NINNER, "BEAM_DUMP_DOWNSAMP": 1}
        raw = ("\n".join(f"{a} {b}" for a, b in hdr.items()) + "\n").encode().ljust(HDR_SIZE, b"\0")
        d = np.zeros((NDUMP, len(BEAMS), NCHAN, NINNER), np.float32)
        for i in range(NDUMP):
            for r in range(len(BEAMS)):
                for c in range(NCHAN):
                    d[i, r, c] = 1000 * r + (k * NDUMP + i) * NINNER + np.arange(NINNER) + c / 10
        p = tmp_path / f"beam_64-127_2026-10-28-14:00:00.dat.{k}"
        p.write_bytes(raw + d.tobytes())
        paths.append(str(p))
    return paths


def read_fil(path):
    hdr, hsize = read_sigproc_header(path)
    data = np.fromfile(path, np.float32, offset=hsize).reshape(-1, hdr["nchans"])
    return hdr, data


def expected(row, start, stop):
    t = np.arange(start, stop)[:, None]
    return (1000 * row + t + np.arange(NCHAN)[None, :] / 10).astype(np.float32)


def test_full_conversion_unchanged(tmp_path):
    out = convert_beam_dump(write_parts(tmp_path), "o", verbose=False)
    assert len(out) == 2
    for row, path in enumerate(out):
        hdr, data = read_fil(path)
        assert hdr["nbeams"] == 1 and hdr["ibeam"] == BEAMS[row] and hdr["nbits"] == 32
        np.testing.assert_array_equal(data, expected(row, 0, 2 * NDUMP * NINNER))


def test_beam_subset_and_sample_range_across_parts(tmp_path):
    full = convert_beam_dump(write_parts(tmp_path), "f", verbose=False)
    start, stop = 7, 23                                  # spans the part boundary at sample 15
    out = convert_beam_dump(write_parts(tmp_path), "w", beams=[70],
                            sample_range=(start, stop), verbose=False)
    assert len(out) == 1
    hdr, data = read_fil(out[0])
    np.testing.assert_array_equal(data, expected(1, start, stop))
    t0 = read_fil(full[1])[0]["tstart"]
    assert abs((hdr["tstart"] - t0) * 86400 - start * TSAMP_US * 1e-6) < 1e-6


def test_range_past_the_data_raises(tmp_path):
    with pytest.raises(ValueError, match="before the requested stop"):
        convert_beam_dump(write_parts(tmp_path), "x", beams=[65],
                          sample_range=(0, 2 * NDUMP * NINNER + 1), verbose=False)
    with pytest.raises(ValueError, match="not all in"):
        convert_beam_dump(write_parts(tmp_path), "y", beams=[66], verbose=False)


def test_long_output_path_refused(tmp_path):
    with pytest.raises(ValueError, match="Shorten it"):
        convert_beam_dump(write_parts(tmp_path), "d" * 80, verbose=False)


def test_open_dump_part_maps_the_layout(tmp_path):
    part = open_dump_part(write_parts(tmp_path, nparts=1)[0])
    assert part["beams"] == BEAMS and part["data"].shape == (NDUMP, len(BEAMS), NCHAN, NINNER)
    assert abs(part["tsamp"] - TSAMP_US * 1e-6) < 1e-12 and part["fch1"] == 484.375
    # beam row 1 (beam 70), channel 2, dump 3, sample 1 -> 1000 + (3*NINNER + 1) + 0.2
    assert np.isclose(part["data"][3, 1, 2, 1], 1000 + 3 * NINNER + 1 + 0.2)

