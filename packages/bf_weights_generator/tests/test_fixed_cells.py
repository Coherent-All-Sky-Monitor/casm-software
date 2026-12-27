"""Fixed-cell insertion in the canonical driver, on a tiny synthetic array.

Covers the three things the factorial beam set relies on
(casm-wiki b0329-factorial-2026-09-04.md):

* index placement: only the targeted beam changes, and it changes to the
  cell's pointing and cal;
* zeroing: every CB slot outside a cell's antenna list is EXACTLY zero, even
  though the cell's cal file only carries a subset of the array's ant_ids;
* the beam manifest: one row per beam, grid rows labelled "grid", cell rows
  carrying their own label, cal and antenna list.

The same-pointing phase check is exercised in both branches: two cells on the
same cal must agree to the int8 floor, two cells on different cals are only
reported.
"""
from __future__ import annotations

import csv as _csv
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from casm_io.correlator.mapping import AntennaMapping
from bf_weights_generator.snap_weights import (
    Array64Config,
    generate_combined_weights,
    load_calibration_weights,
)
from bf_weights_generator.weights import StationaryPointing
from bf_weights_generator.io import save_int8_weights_hdf5
from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.make_cal_and_weights import (
    FIXED_CELL_PHASE_TOL_DEG,
    N_CB_SLOTS,
    RecipeParams,
    apply_fixed_cells,
    fixed_cell_section,
    normalise_fixed_cells,
    validate_params,
    verify_fixed_cells,
    write_beam_manifest,
)

ANTS = [1, 7, 9, 10, 14]


def _write_csv(tmp_path: Path) -> Path:
    """Five antennas on sparse snap slots, all in the beamforming set."""
    df = pd.DataFrame({
        "antenna_id":   ANTS,
        "snap_id":      [0, 0, 0, 0, 1],
        "adc":          [0, 6, 8, 9, 1],
        "packet_index": [0, 6, 8, 9, 13],
        "x_m":          [1.0, 2.0, 3.0, 4.0, 5.0],
        "y_m":          [10.0, 20.0, 30.0, 40.0, 50.0],
        "z_m":          [0.1, 0.2, 0.3, 0.4, 0.5],
        "functional":             [1, 1, 1, 1, 1],
        "include_in_beamforming": [1, 1, 1, 1, 1],
    })
    csv = tmp_path / "tiny_layout.csv"
    df.to_csv(csv, index=False)
    return csv


def _write_cal(path: Path, ant_ids, seed: int) -> Path:
    """Phase-only unit-amplitude cal h5 in casm_calibrator's on-disk format."""
    freq_cfg = FrequencyConfig.layout_64ant()
    n_chan = freq_cfg.n_chan
    rng = np.random.default_rng(seed)
    w = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(len(ant_ids), n_chan)))
    freqs_hz = np.sort(freq_cfg.get_frequencies_hz())
    with h5py.File(path, "w") as f:
        f.create_dataset("weights", data=w.astype(np.complex64))
        f.create_dataset("flags", data=np.ones(n_chan, dtype=bool))
        f.create_dataset("ant_ids", data=np.asarray(ant_ids, dtype=int))
        # ascending, so the loader has to flip it the way a real cal is flipped
        f.create_dataset("freqs_hz", data=freqs_hz)
        # read by the driver's subband check
        f.create_dataset("gains", data=np.conj(w).astype(np.complex64))
        f.create_dataset("freqs_mhz", data=freqs_hz / 1e6)
        f.attrs["ref_ant_id"] = int(ant_ids[0])
        f.attrs["source"] = "test"
    return path


def _build_grid_file(tmp_path: Path, csv: Path, cal: Path, n_beams: int) -> Path:
    """A miniature stand-in for the driver's grid product."""
    arr = Array64Config.from_antenna_mapping(AntennaMapping.load(str(csv)))
    grid = [StationaryPointing(alt_deg=40.0 + 5.0 * i, az_deg=10.0 * i,
                               name=f"grid{i}") for i in range(n_beams)]
    comb = generate_combined_weights(
        grid, arr, cal_weights=load_calibration_weights(str(cal)),
        freq_config=FrequencyConfig.layout_64ant(), freq_order="descending")
    w8 = comb.to_int8(scale_factor=127.0)
    w8.weights_int8 = w8.weights_int8[..., :N_CB_SLOTS]
    out = tmp_path / "weights_tiny.h5"
    save_int8_weights_hdf5(w8, out)
    return out


@pytest.fixture
def tiny(tmp_path):
    csv = _write_csv(tmp_path)
    cal_all = _write_cal(tmp_path / "cal_all.h5", ANTS, seed=1)
    cal_sub = _write_cal(tmp_path / "cal_sub.h5", [1, 9, 14], seed=2)
    weights = _build_grid_file(tmp_path, csv, cal_all, n_beams=5)
    params = RecipeParams(out_dir=str(tmp_path), tag="tiny",
                          layout_csv=str(csv), antennas=tuple(ANTS),
                          cal_path=str(cal_all), n_beams=5)
    return dict(tmp_path=tmp_path, csv=csv, cal_all=cal_all, cal_sub=cal_sub,
                weights=weights, params=params,
                mapping=AntennaMapping.load(str(csv)))


def test_fixed_cell_zeroing_placement_and_manifest(tiny):
    params, weights = tiny["params"], tiny["weights"]
    with h5py.File(weights, "r") as f:
        before = f["weights_int8"][...]

    # Beam 2: subset cal, subset antennas. Beam 3: same cal, same pointing,
    # one antenna more. Beam 4: different cal, same pointing.
    cells = normalise_fixed_cells([
        dict(beam=2, alt_deg=72.6, az_deg=0.2, cal_path=str(tiny["cal_sub"]),
             antennas=[1, 9], label="sub_two"),
        dict(beam=3, alt_deg=72.6, az_deg=0.2, cal_path=str(tiny["cal_sub"]),
             antennas=[1, 9, 14], label="sub_three"),
        dict(beam=4, alt_deg=72.6, az_deg=0.2, cal_path=str(tiny["cal_all"]),
             antennas=[1, 9, 14], label="all_three"),
    ])
    report = {}
    rows = apply_fixed_cells(params, tiny["mapping"], str(weights), cells,
                             report)
    assert [r["beam"] for r in rows] == [2, 3, 4]
    assert [r["label"] for r in rows] == ["sub_two", "sub_three", "all_three"]

    with h5py.File(weights, "r") as f:
        after = f["weights_int8"][...]

    # index placement: beams 0 and 1 are byte-identical, the cells are not
    assert np.array_equal(before[:, :, :, 0, :], after[:, :, :, 0, :])
    assert np.array_equal(before[:, :, :, 1, :], after[:, :, :, 1, :])
    for b in (2, 3, 4):
        assert not np.array_equal(before[:, :, :, b, :], after[:, :, :, b, :])

    # zeroing: packet_index 0 -> ant 1, 8 -> ant 9, 13 -> ant 14
    keep = {2: {0, 8}, 3: {0, 8, 13}, 4: {0, 8, 13}}
    for b, ks in keep.items():
        blk = after[:, :, :, b, :]
        live = {p for p in range(N_CB_SLOTS) if np.any(blk[..., p] != 0)}
        assert live == ks, f"beam {b} populated {sorted(live)}, want {sorted(ks)}"
        outside = [p for p in range(N_CB_SLOTS) if p not in ks]
        assert np.all(blk[..., outside] == 0)

    # uniform amplitude survives the insertion
    for b in (2, 3, 4):
        mag = np.hypot(after[0, :, 0, b, :].astype(float),
                       after[1, :, 0, b, :].astype(float))
        assert np.allclose(mag[:, sorted(keep[b])], 127.0, atol=1.0)

    # stated pointings are untouched by the insertion (the driver sets them
    # before the build); the rows report what the file says
    for r in rows:
        assert r["stated_alt"] == pytest.approx(40.0 + 5.0 * r["beam"])

    manifest = write_beam_manifest(params, str(weights), rows)
    with open(manifest) as fh:
        table = list(_csv.DictReader(fh))
    assert Path(manifest).name == "BEAM_MANIFEST_tiny.csv"
    assert [r["beam"] for r in table] == ["0", "1", "2", "3", "4"]
    assert table[0]["label"] == "grid"
    assert table[0]["cal_path"] == str(tiny["cal_all"])
    assert table[0]["antennas"] == "1 7 9 10 14"
    assert table[2]["label"] == "sub_two"
    assert table[2]["cal_path"] == str(tiny["cal_sub"])
    assert table[2]["n_ant"] == "2"
    assert table[2]["antennas"] == "1 9"
    assert table[3]["antennas"] == "1 9 14"

    # phase check: 2 vs 3 share a cal at the same pointing -> int8 floor;
    # 2 vs 4 and 3 vs 4 use different cals -> reported, not asserted
    pairs = verify_fixed_cells(str(weights), rows, report)
    assert len(pairs) == 3
    same = [p for p in pairs if p["same_cal"]]
    assert len(same) == 1
    assert same[0]["n_shared_slots"] == 2
    assert same[0]["pass"] is True
    assert same[0]["max_abs_deg"] <= 1.75
    diff = [p for p in pairs if not p["same_cal"]]
    assert all(p["pass"] is None for p in diff)
    assert all(p["per_slot"] for p in diff)
    assert report["fixed_cell_zeroing"][0]["nonzero_outside_cell"] == []


def test_fixed_cell_rejects_antenna_outside_its_cal(tiny):
    """A cell may not ask for an antenna its own cal never solved."""
    cells = normalise_fixed_cells([
        dict(beam=2, alt_deg=72.6, az_deg=0.2, cal_path=str(tiny["cal_sub"]),
             antennas=[1, 7, 9], label="bad"),
    ])
    with pytest.raises(ValueError, match="not found in cal weights"):
        apply_fixed_cells(tiny["params"], tiny["mapping"],
                          str(tiny["weights"]), cells, {})


def test_normalise_fixed_cells_rejects_duplicate_beams():
    with pytest.raises(ValueError, match="more than once"):
        normalise_fixed_cells([
            dict(beam=7, alt_deg=1.0, az_deg=2.0, cal_path="a", antennas=[1],
                 label="x"),
            dict(beam=7, alt_deg=1.0, az_deg=2.0, cal_path="a", antennas=[1],
                 label="y"),
        ])


# ---------------------------------------------------------------------------
# Per-pol cells, through run() with a reused cal
# ---------------------------------------------------------------------------

needs_dualpol = pytest.mark.skipif(
    not hasattr(AntennaMapping, "for_pol"),
    reason="installed casm_io has no dual-pol AntennaMapping")

# Beams 2, 3 and 4 sit at one sky position, as the pol-ratio test beams do.
CELL_POINTING = dict(alt_deg=72.6, az_deg=0.2)

# sha256 of weights_int8 and of the pointing table (alt, az, names) from the
# driver before cells took a pols key, for cells without one. Before that
# change a fixed cell on a dual-pol layout raised in active_antennas(); "dual"
# is the build with only that fixed.
DIGESTS_BEFORE_POLS = {
    "single": (
        "07fc157a4dbc571a25049fe0e6a0384f0e2db707e783cd714facaaec00b351c6",
        "aedd4c0313eb1dc5cc35b5cd315f0786781b8b8b750050b69bfd7669632b8c4e"),
    "dual": (
        "d419bfa567186260abb34fe05d220900a82742287db12a7794e5436ab067c606",
        "aedd4c0313eb1dc5cc35b5cd315f0786781b8b8b750050b69bfd7669632b8c4e"),
    "dual_no_cells": (
        "b9c1a583fee7ced8a104f2fe8b35f1a981f01328b46d96eed5a48468b1bbb039",
        "0d22119c55480f155eb1129393b11a1350a60233a35fe2d3179c5fabbd245eca"),
}


def _write_dualpol_csv(tmp_path: Path) -> Path:
    """The five antennas of the tiny layout with both pols each.

    Antenna k sits on ADCs 2k (pol 0) and 2k+1 (pol 1) of board 0, so its CB
    slot is k.
    """
    rows = []
    for k, ant in enumerate(ANTS):
        for p in (0, 1):
            adc = 2 * k + p
            rows.append(dict(antenna=ant, x=1.0 + k, y=10.0 * (k + 1),
                             z=0.1 * (k + 1), snap=0, adc=adc, packet_idx=adc,
                             pol=p, vis_index=adc, cb_ant=adc // 2,
                             functional=1, include_in_beamforming=1))
    csv = tmp_path / "tiny_dualpol.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


def _layout(tmp_path: Path, kind: str):
    """(layout csv, cal_path) for a single-pol or dual-pol run."""
    if kind == "single":
        return _write_csv(tmp_path), str(_write_cal(tmp_path / "cal.h5",
                                                    ANTS, seed=1))
    for p in (0, 1):
        _write_cal(tmp_path / f"cal_pol{p}.h5", ANTS, seed=11 + p)
    return _write_dualpol_csv(tmp_path), str(tmp_path / "cal_pol{pol}.h5")


def _cells(cal_path, pols=None):
    """Three cells at one position; ``pols`` maps a beam to its pols key."""
    cells = []
    for b, label in ((2, "both"), (3, "pol0"), (4, "pol1")):
        c = dict(beam=b, cal_path=cal_path, antennas=[1, 9, 14], label=label,
                 **CELL_POINTING)
        if pols and b in pols:
            c["pols"] = pols[b]
        cells.append(c)
    return cells


def _params(tmp_path: Path, kind: str, pols=None, cells=True, tag="run",
            verify_pointing=False):
    csv, cal_path = _layout(tmp_path, kind)
    return RecipeParams(out_dir=str(tmp_path / tag), tag=tag,
                        layout_csv=str(csv), antennas=tuple(ANTS), ref_ant=1,
                        cal_path=cal_path, n_beams=8, verify_beams=(0, 3, 4),
                        verify_pointing=verify_pointing,
                        fixed_cells=_cells(cal_path, pols) if cells else (),
                        diagnostics=False, notebook=False)


def _run(tmp_path: Path, kind: str, **kw):
    from bf_weights_generator.make_cal_and_weights import run
    return run(_params(tmp_path, kind, **kw))


def _digests(weights_file):
    import hashlib
    with h5py.File(weights_file, "r") as f:
        w8 = f["weights_int8"][...]
        pt = hashlib.sha256()
        pt.update(f["pointings/alt_deg"][...].tobytes())
        pt.update(f["pointings/az_deg"][...].tobytes())
        pt.update(str(f["pointings"].attrs["names"]).encode())
    return hashlib.sha256(w8.tobytes()).hexdigest(), pt.hexdigest()


@pytest.mark.parametrize("kind, cells", [
    ("single", True),
    pytest.param("dual", True, marks=needs_dualpol),
    pytest.param("dual", False, marks=needs_dualpol)])
def test_cells_without_pols_match_the_product_before_pols(tmp_path, kind,
                                                          cells):
    out = _run(tmp_path, kind, cells=cells)
    key = kind if cells else f"{kind}_no_cells"
    assert _digests(out["weights_file"]) == DIGESTS_BEFORE_POLS[key]


@needs_dualpol
def test_recipe_gives_each_pol_its_own_cal(tmp_path):
    out = _run(tmp_path, "dual", cells=False)
    cals = [load_calibration_weights(str(tmp_path / f"cal_pol{p}.h5"))
            for p in (0, 1)]
    with h5py.File(out["weights_file"], "r") as f:
        w8 = f["weights_int8"][...].astype(float)
        order = np.argsort(f["frequencies_hz"][...])
    w = w8[0] + 1j * w8[1]                  # (chan, pol, beam, slot)
    # Both pols of an antenna share one position, so the steering phase cancels
    # in this product and only the difference of the two cals is left.
    diff = (w[:, 0] * w[:, 1].conj())[order]
    want = cals[0].weights * np.conj(cals[1].weights)   # (ant, ascending chan)
    for k in range(len(ANTS)):
        for beam in range(w.shape[2]):
            err = np.angle(diff[:, beam, k] * np.conj(want[k]), deg=True)
            assert np.all(np.abs(diff[:, beam, k]) > 0)
            assert np.max(np.abs(err)) < 2 * FIXED_CELL_PHASE_TOL_DEG


@needs_dualpol
def test_one_pol_cells_zero_the_other_pol(tmp_path):
    base = _run(tmp_path, "dual", tag="base")
    out = _run(tmp_path, "dual", pols={3: [0], 4: [1]}, tag="pols",
               verify_pointing=True)
    with h5py.File(base["weights_file"], "r") as f:
        before = f["weights_int8"][...]
    with h5py.File(out["weights_file"], "r") as f:
        after = f["weights_int8"][...]

    # beam 3 is pol 0 only, beam 4 pol 1 only: the other pol is exactly 0,
    # the kept pol equals that pol of the same cell with both pols
    for b, kept, dropped in ((3, 0, 1), (4, 1, 0)):
        assert not np.any(after[:, :, dropped, b, :])
        assert np.array_equal(after[:, :, kept, b, :], before[:, :, kept, b, :])
        assert np.array_equal(after[:, :, kept, b, :], after[:, :, kept, 2, :])
    # CB slots of antennas 1, 9, 14 carry the kept pol
    live = {p for p in range(N_CB_SLOTS) if np.any(after[:, :, 0, 3, p])}
    assert live == {0, 2, 4}

    others = [b for b in range(after.shape[3]) if b not in (3, 4)]
    assert np.array_equal(after[:, :, :, others], before[:, :, :, others])

    rep = out["report"]
    assert [c["pols"] for c in rep["fixed_cells"]] == [[0, 1], [0], [1]]
    assert [r["pols"] for r in rep["fixed_cell_zeroing"]] == [[0, 1], [0], [1]]
    assert all(r["nonzero_dropped_pols"] == []
               for r in rep["fixed_cell_zeroing"])

    # the pointing fit skips the zeroed pol instead of raising on it
    assert rep["pointing_fit_skipped"] == [dict(pol=0, beam=4),
                                           dict(pol=1, beam=3)]
    assert sorted((r["pol"], r["beam"]) for r in rep["pointing_fit"]) == [
        (0, 0), (0, 3), (1, 0), (1, 4)]
    # cells 3 and 4 leave out two of the five antennas: the fit uses the other three
    for r in rep["pointing_fit"]:
        assert r["coh_stated"] > 0.99 and r["coh_fit"] > 0.99
        assert r["nant"] == (5 if r["beam"] == 0 else 3)

    # same-cal pairs compare on the pol they share; 3 and 4 share none
    pairs = {(r["beam_a"], r["beam_b"]): r
             for r in rep["fixed_cell_phase_pairs"]}
    assert pairs[(2, 3)]["shared_pols"] == [0]
    assert pairs[(2, 4)]["shared_pols"] == [1]
    assert pairs[(2, 3)]["pass"] is True and pairs[(2, 4)]["pass"] is True
    assert pairs[(3, 4)]["shared_pols"] == []
    assert pairs[(3, 4)]["pass"] is None
    assert pairs[(3, 4)]["n_shared_slots"] == 0

    with open(out["beam_manifest"]) as fh:
        table = list(_csv.DictReader(fh))
    assert [r["pols"] for r in table[:5]] == ["0 1", "0 1", "0 1", "0", "1"]

    _, text, _ = fixed_cell_section(rep["fixed_cells"], out["beam_manifest"],
                                    rep)
    assert "| 3 | pol0 | 72.60 | 0.20 | 0 |" in text
    assert "| 4 | pol1 | 72.60 | 0.20 | 1 |" in text
    assert "n/a (no shared pol)" in text


def test_normalise_fixed_cells_pols():
    cell = dict(beam=7, alt_deg=1.0, az_deg=2.0, cal_path="a", antennas=[1],
                label="x")
    assert normalise_fixed_cells([cell])[0]["pols"] == [0, 1]
    assert normalise_fixed_cells([dict(cell, pols=[1, 0])])[0]["pols"] == [0, 1]
    assert normalise_fixed_cells([dict(cell, pols=(1,))])[0]["pols"] == [1]
    for bad in ([], [2], [0, 0], [-1], ["0"], 0, None):
        with pytest.raises(ValueError, match=r"use \[0\], \[1\] or \[0, 1\]"):
            normalise_fixed_cells([dict(cell, pols=bad)])


def test_normalise_fixed_cells_rejects_unknown_keys():
    cell = dict(beam=7, alt_deg=1.0, az_deg=2.0, cal_path="a", antennas=[1],
                label="x")
    with pytest.raises(ValueError, match=r"unknown keys \['pol'\]"):
        normalise_fixed_cells([dict(cell, pol=[0])])


def test_one_pol_cell_needs_a_pol_column(tiny):
    cells = normalise_fixed_cells([
        dict(beam=2, alt_deg=72.6, az_deg=0.2, cal_path=str(tiny["cal_all"]),
             antennas=[1, 9], label="pol0", pols=[0]),
    ])
    with pytest.raises(ValueError, match="has no pol column"):
        apply_fixed_cells(tiny["params"], tiny["mapping"],
                          str(tiny["weights"]), cells, {})

    params = RecipeParams(out_dir=str(tiny["tmp_path"]), tag="tiny",
                          layout_csv=str(tiny["csv"]), antennas=tuple(ANTS),
                          ref_ant=1, cal_path=str(tiny["cal_all"]), n_beams=5,
                          fixed_cells=cells)
    with pytest.raises(ValueError, match="has no pol column"):
        validate_params(params, ANTS, [None])
