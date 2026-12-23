"""Dual-pol layouts: CB placement by (pol, cb_ant) and one cal per pol."""

import h5py
import numpy as np
import pandas as pd
import pytest

from casm_io.correlator.mapping import AntennaMapping

from bf_weights_generator.weights import GeometricBeamformer, PhaseCenter, StationaryPointing
from bf_weights_generator.io import load_int8_weights_hdf5, save_int8_weights_hdf5, save_weights_hdf5
from bf_weights_generator.read_cli import _detect_format, _is_tracking
from bf_weights_generator import make_cal_and_weights as mcw
from bf_weights_generator import recipe_verify as rv
from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.snap_weights import (
    Array64Config, CalibrationWeights, _to_cb_antenna_axis, generate_combined_weights,
)

pytestmark = pytest.mark.skipif(
    not hasattr(AntennaMapping, "for_pol"),
    reason="installed casm_io has no dual-pol AntennaMapping")

FREQ = FrequencyConfig.layout_64ant()


def _vis(s):
    return s if s < 64 else s - 2


@pytest.fixture
def dualpol_csv(tmp_path):
    """F-IDs 0 and 6, three antennas each on ADC pairs (2,3), (0,1), (4,5)."""
    rows = []
    for fid, plank in ((0, 0), (6, 1)):
        for j, a0 in enumerate((2, 0, 4)):
            ant = 3 * plank + j + 1
            for p in (0, 1):
                adc = a0 + p
                s = 12 * fid + adc
                rows.append(dict(antenna=ant, x=0.4 * j + 0.05 * plank,
                                 y=-0.5 * plank, z=0.0, snap=fid, adc=adc,
                                 packet_idx=s, pol=p, vis_index=_vis(s),
                                 cb_ant=6 * fid + adc // 2, functional=1,
                                 include_in_beamforming=1))
    path = tmp_path / "dualpol.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _cal(ant_ids, phase_rad, source="SYN"):
    """Cal with the given per-antenna phase (scalar or (n_ant,)) on every channel."""
    f = FREQ.get_frequencies_hz()[::-1].copy()          # ascending
    ph = np.broadcast_to(np.atleast_1d(phase_rad), (len(ant_ids),))
    w = np.repeat(np.exp(1j * ph)[:, None], len(f), axis=1).astype(np.complex64)
    return CalibrationWeights(weights=w, flags=np.ones(len(f), bool),
                              frequencies_hz=f, ant_ids=np.asarray(ant_ids),
                              ref_ant_id=int(ant_ids[0]), source=source)


def _phase_deg(w8, pol, beam, cb):
    re = w8[0, :, pol, beam, cb].astype(float)
    im = w8[1, :, pol, beam, cb].astype(float)
    return np.rad2deg(np.angle(np.mean(re + 1j * im)))


class TestSlotMaps:
    def test_array_config_carries_pol_and_cb_slot(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        assert len(arr.antenna_ids) == 84             # snap_id 6 -> 7 x 12 slots
        assert arr.active_pols == [0, 1]
        assert arr.n_active == 12
        for s in np.where(arr.antenna_ids >= 0)[0]:
            fid, adc = divmod(int(s), 12)
            assert arr.pol[s] == adc % 2
            assert arr.cb_slots[s] == 6 * fid + adc // 2
            assert arr.packet_idx[s] == s
        assert arr.cb_slots[72] == 36 and arr.cb_slots[73] == 36

    def test_layout_without_pol_keeps_packet_index(self, tmp_path):
        path = tmp_path / "single.csv"
        pd.DataFrame([dict(antenna=a, x=0.4 * a, y=0.0, z=0.0, snap=0, adc=a,
                           packet_idx=a, functional=1,
                           include_in_beamforming=1) for a in range(1, 5)]
                     ).to_csv(path, index=False)
        arr = Array64Config.from_csv(str(path))
        assert arr.pol is None and arr.active_pols == []
        assert list(arr.cb_slots[1:5]) == [1, 2, 3, 4]

    def test_placement_by_pol_and_cb(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        n_slots = len(arr.antenna_ids)
        w = np.zeros((2, n_slots, 3), np.complex64)
        live = np.where(arr.active_mask)[0]
        w[:, live, :] = (live + 1)[None, :, None]
        out = _to_cb_antenna_axis(w, arr.cb_slots, arr.pol)
        assert out.shape == (2, 2, 64, 3)
        for s in live:
            assert np.all(out[:, arr.pol[s], arr.cb_slots[s], :] == s + 1)
        assert np.count_nonzero(out[0, :, :, 0]) == len(live)

    def test_collision_raises(self):
        w = np.ones((1, 2, 1), np.complex64)
        with pytest.raises(ValueError, match="two SNAP slots"):
            _to_cb_antenna_axis(w, np.array([5, 5]), np.array([1, 1]))

    def test_single_pol_layout_duplicates_pols(self):
        w = np.ones((1, 2, 1), np.complex64)
        out = _to_cb_antenna_axis(w, np.array([3, 4]), None)
        assert np.all(out[0, :, [3, 4], 0] == 1)


class TestPerPolCal:
    def test_single_cal_rejected_on_dual_pol(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        with pytest.raises(ValueError, match="one cal per pol"):
            generate_combined_weights(
                StationaryPointing(alt_deg=90.0, az_deg=0.0), arr,
                cal_weights=_cal(range(1, 7), 0.0), freq_config=FREQ)

    def test_missing_pol_rejected(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        with pytest.raises(ValueError, match="layout needs"):
            generate_combined_weights(
                StationaryPointing(alt_deg=90.0, az_deg=0.0), arr,
                cal_weights={0: _cal(range(1, 7), 0.0)}, freq_config=FREQ)

    def test_each_pol_takes_its_own_cal(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        cals = {0: _cal(range(1, 7), np.deg2rad(60.0)),
                1: _cal(range(1, 7), np.deg2rad(-100.0))}
        # Zenith on a z = 0 array: geometric phase 0, so the int8 phase is the cal.
        comb = generate_combined_weights(
            StationaryPointing(alt_deg=90.0, az_deg=0.0), arr,
            cal_weights=cals, freq_config=FREQ)
        w8 = comb.to_int8().weights_int8
        assert w8.shape == (2, 3072, 2, 1, 64)
        used = sorted(set(int(c) for c in arr.cb_slots[arr.active_mask]))
        assert used == [0, 1, 2, 36, 37, 38]
        for cb in used:
            assert _phase_deg(w8, 0, 0, cb) == pytest.approx(60.0, abs=1.0)
            assert _phase_deg(w8, 1, 0, cb) == pytest.approx(-100.0, abs=1.0)
        idle = [c for c in range(64) if c not in used]
        assert not np.any(w8[..., idle])

    def test_single_pol_view_fills_one_pol(self, dualpol_csv):
        arr = Array64Config.from_antenna_mapping(
            AntennaMapping.load(dualpol_csv, pol=1))
        comb = generate_combined_weights(
            StationaryPointing(alt_deg=90.0, az_deg=0.0), arr,
            cal_weights=_cal(range(1, 7), 0.0), freq_config=FREQ)
        w8 = comb.to_int8().weights_int8
        assert not np.any(w8[:, :, 0])
        assert np.count_nonzero(w8[0, 100, 1, 0]) == 6

    def test_h5_roundtrip_keeps_slot_maps(self, dualpol_csv, tmp_path):
        arr = Array64Config.from_csv(dualpol_csv)
        cals = {p: _cal(range(1, 7), 0.0) for p in (0, 1)}
        w8 = generate_combined_weights(
            StationaryPointing(alt_deg=70.0, az_deg=30.0), arr,
            cal_weights=cals, freq_config=FREQ).to_int8()
        path = tmp_path / "w.h5"
        save_int8_weights_hdf5(w8, path)
        back = load_int8_weights_hdf5(path).array_config
        np.testing.assert_array_equal(back.cb_idx, arr.cb_idx)
        np.testing.assert_array_equal(back.pol, arr.pol)
        np.testing.assert_array_equal(back.packet_idx, arr.packet_idx)

    def test_pointing_fit_uses_each_pols_cal(self, dualpol_csv, tmp_path):
        arr = Array64Config.from_csv(dualpol_csv)
        rng = np.random.default_rng(3)
        cals = {p: _cal(range(1, 7), rng.uniform(-np.pi, np.pi, 6))
                for p in (0, 1)}
        w8 = generate_combined_weights(
            [StationaryPointing(alt_deg=60.0, az_deg=120.0)], arr,
            cal_weights=cals, freq_config=FREQ).to_int8()
        path = tmp_path / "w.h5"
        save_int8_weights_hdf5(w8, path)
        meta = rv.load_file(path)
        for p in (0, 1):
            r = rv.fit_beam(path, 0, meta, cals[p], pol=p)
            assert r["coh_stated"] > 0.99
            wrong = rv.fit_beam(path, 0, meta, cals[1 - p], pol=p)
            assert wrong["coh_stated"] < 0.9


class TestRecipeHelpers:
    def test_pol_path(self):
        assert mcw.pol_path("/x/cal_t_pol{pol}.h5", 1) == "/x/cal_t_pol1.h5"
        assert mcw.pol_path("/x/cal_t.h5", None) == "/x/cal_t.h5"
        with pytest.raises(ValueError, match="placeholder"):
            mcw.pol_path("/x/cal_t.h5", 0)

    def test_layout_pols(self, dualpol_csv):
        assert mcw.layout_pols(AntennaMapping.load(dualpol_csv)) == [0, 1]
        assert mcw.layout_pols(AntennaMapping.load(dualpol_csv, pol=0)) == [0]

    def test_cb_indices_share_one_slot_per_antenna(self, dualpol_csv):
        arr = Array64Config.from_csv(dualpol_csv)
        assert mcw._cb_indices(arr, [1, 2, 4]) == [0, 1, 37]


def test_rebuilt_core_layout_cb_slots(tmp_path):
    rows = []
    for fid in (0, 1, 2, 3, 4, 6):
        for adc in range(12):
            slot = 12 * fid + adc
            cb = slot // 2
            rows.append(dict(antenna=cb + 1, x=adc // 2, y=fid, z=0, snap=fid,
                             adc=adc, packet_idx=slot, pol=adc % 2, vis_index=_vis(slot),
                             cb_ant=cb, functional=1, include_in_beamforming=1))
    path = tmp_path / "core.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    arr = Array64Config.from_csv(str(path))
    act = np.where(arr.active_mask)[0]
    assert len(act) == 72 and arr.active_pols == [0, 1]
    pairs = {(int(arr.pol[s]), int(arr.cb_slots[s])) for s in act}
    assert len(pairs) == 72
    cbs = sorted({c for _, c in pairs})
    assert cbs == list(range(30)) + list(range(36, 42))


@pytest.mark.parametrize("mode", ["coherent", "incoherent"])
@pytest.mark.parametrize("drop_input", [False, True])
def test_tracking_dualpol(dualpol_csv, tmp_path, mode, drop_input):
    layout = Array64Config.from_csv(dualpol_csv)
    if drop_input:
        layout.active_mask[1] = False  # Detect swapped or duplicated polarizations.
    n_inputs = 11 if drop_input else 12
    bf = GeometricBeamformer(layout.to_array_config(), FrequencyConfig(n_chan=4),
                             use_astropy=False)
    times = np.array([1700000000., 1700000600., 1700001200.])
    centers = [PhaseCenter(35., 20.), PhaseCenter(80., 15.)]
    result = bf.compute_tracking_weights(centers, times, mode=mode, n_beams=2)
    assert result.shape == (2, 3, n_inputs, 4)
    if mode == "coherent":
        for beam, center in enumerate(centers):
            delays = bf.compute_tracking_delays(center, times)
            assert delays.shape == (3, n_inputs)
            assert np.any(delays[0] != delays[-1])
            phases = bf.compute_tracking_phases(center, times)
            np.testing.assert_allclose(phases, 2 * np.pi * delays[..., None] * result.frequencies_hz)
            np.testing.assert_allclose(result.weights[beam], np.exp(-1j * phases), atol=1e-7)
    else:
        np.testing.assert_array_equal(result.weights, 1)

    cb = result.to_cb(layout)
    assert cb.shape == (2, 3, 2, 64, 4)
    for i, slot in enumerate(layout.active_indices):
        np.testing.assert_array_equal(cb[:, :, slot % 2, slot // 2], result.weights[:, :, i])
    assert np.count_nonzero(cb) == result.weights.size
    path = tmp_path / "tracking.h5"
    save_weights_hdf5(result, path)
    with h5py.File(path) as f:
        assert _is_tracking(f, _detect_format(f))


def test_recipe_layout_precedence(tmp_path, monkeypatch, dualpol_csv):
    current = tmp_path / "current"
    current.symlink_to(dualpol_csv)
    monkeypatch.setenv("CASM_LAYOUT_DIR", str(tmp_path))
    monkeypatch.delenv("CASM_LAYOUT_CSV", raising=False)
    assert mcw.RecipeParams().resolved().layout_csv == str(current)
    monkeypatch.setenv("CASM_LAYOUT_CSV", dualpol_csv)
    assert mcw.RecipeParams().resolved().layout_csv == dualpol_csv
    assert mcw.RecipeParams(layout_csv=str(current)).resolved().layout_csv == str(current)
