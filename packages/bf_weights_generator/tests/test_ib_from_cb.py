import h5py
import numpy as np
import pandas as pd
import pytest

from bf_weights_generator.config import FrequencyConfig
from bf_weights_generator.ib_from_cb import N_SIG_SLOTS, main
from bf_weights_generator.io import save_int8_weights_hdf5
from bf_weights_generator.snap_weights import Array64Config, CalibrationWeights, generate_combined_weights
from bf_weights_generator.weights import StationaryPointing
from bf_weights_generator.weights_dada import load_ib_weights


def write_cb(path, active_inputs, n_slots=120, n_chan=8):
    active = np.zeros(n_slots, dtype=bool)
    active[active_inputs] = True
    with h5py.File(path, "w") as f:
        f.create_dataset("weights_int8", data=np.zeros((2, n_chan, 2, 4, 64), dtype=np.int8))
        f.create_dataset("frequencies_hz", data=np.linspace(484e6, 390e6, n_chan))
        f.attrs["n_channels"] = n_chan
        config = f.create_group("array_config")
        config.create_dataset("active_mask", data=active)
        config.create_dataset("packet_idx", data=np.arange(n_slots, dtype=np.int32))
        f.create_group("freq_config")


def test_mask_covers_every_active_input_including_slots_above_63(tmp_path):
    # SNAPs A-E (feng 0-4) and F (feng 6): inputs 0-59 and 72-83.
    active = list(range(60)) + list(range(72, 84))
    write_cb(tmp_path / "cb.h5", active)
    main(tmp_path / "cb.h5", tmp_path / "ib.h5")
    with h5py.File(tmp_path / "ib.h5") as f:
        mask = f["weights_int8"][:]
        assert f.attrs["format_type"] == "int8_incoh_bf_weights"
    assert mask.shape == (8, N_SIG_SLOTS) and mask.dtype == np.uint8
    for row in mask:
        assert np.flatnonzero(row).tolist() == active


def test_inputs_out_of_range_raise(tmp_path):
    write_cb(tmp_path / "cb.h5", [5, 140], n_slots=150)
    with pytest.raises(ValueError):
        main(tmp_path / "cb.h5", tmp_path / "ib.h5")


def test_mask_follows_the_inputs_of_a_dual_pol_layout(tmp_path):
    # Three antennas on two boards, both pols each. Input 73 sits above the 64
    # CB slots, and CB slots differ from inputs.
    rows = [dict(antenna=ant, x=float(ant), y=0.0, z=0.0, snap=snap, adc=adc + pol,
                 packet_idx=12 * snap + adc + pol, pol=pol, vis_index=12 * snap + adc + pol - 2 * (snap > 5),
                 cb_ant=6 * snap + adc // 2, functional=1, include_in_beamforming=1)
            for ant, snap, adc in ((1, 0, 2), (2, 0, 10), (3, 6, 0)) for pol in (0, 1)]
    layout = tmp_path / "layout.csv"
    pd.DataFrame(rows).to_csv(layout, index=False)
    array = Array64Config.from_csv(str(layout))
    freq = FrequencyConfig.layout_64ant()
    cals = {pol: CalibrationWeights(weights=np.ones((3, freq.n_chan), np.complex64),
                                    flags=np.ones(freq.n_chan, bool),
                                    frequencies_hz=np.sort(freq.get_frequencies_hz()),
                                    ant_ids=np.array([1, 2, 3]), ref_ant_id=1, source="test")
            for pol in (0, 1)}
    weights = generate_combined_weights(StationaryPointing(alt_deg=90.0, az_deg=0.0), array,
                                        cal_weights=cals, freq_config=freq).to_int8()
    save_int8_weights_hdf5(weights, tmp_path / "cb.h5")
    assert main(tmp_path / "cb.h5", tmp_path / "ib.h5").tolist() == [2, 3, 10, 11, 72, 73]
    assert load_ib_weights(tmp_path / "ib.h5", expected_n_chan=3072).sum(axis=1).tolist() == [6] * 3072
