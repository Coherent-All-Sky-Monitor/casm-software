import h5py
import numpy as np
import pytest

from bf_weights_generator.ib_from_cb import N_SIG_SLOTS, main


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
