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
    N_CB_SLOTS,
    RecipeParams,
    apply_fixed_cells,
    normalise_fixed_cells,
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
    with h5py.File(path, "w") as f:
        f.create_dataset("weights", data=w.astype(np.complex64))
        f.create_dataset("flags", data=np.ones(n_chan, dtype=bool))
        f.create_dataset("ant_ids", data=np.asarray(ant_ids, dtype=int))
        # ascending, so the loader has to flip it the way a real cal is flipped
        f.create_dataset("freqs_hz",
                         data=np.sort(freq_cfg.get_frequencies_hz()))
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
