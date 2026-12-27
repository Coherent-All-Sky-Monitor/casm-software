"""Incoherent-beam (IB) mask paired to a CB int8 weights file.

The IB kernel adds the power of every raw SNAP input (12 * feng + adc, 132 per
channel) times its mask value; it does not split pols. The mask is 1 on every
input the CB file marks active, on all channels, and 0 elsewhere. Inputs come
from the CB file's own ``array_config``, so the two files always agree.

    python -m bf_weights_generator.ib_from_cb CB_H5 OUT_H5 [BF_SCALE] [IB_DADA_SCALE]
"""
import sys
from pathlib import Path

import h5py
import numpy as np

N_SIG_SLOTS = 132       # raw SNAP inputs per channel, as the IB kernel indexes them
BF_SCALE_FACTOR = 8     # live BFCORR_BF_SCALE_FACTOR; metadata only
IB_DADA_SCALE = 32      # SCALE header the IB upload uses (CB 8064 at bf 8); metadata only


def active_inputs(cb_h5):
    """Raw input numbers (12 * feng + adc) of the active CB inputs."""
    with h5py.File(cb_h5, "r") as f:
        config = f["array_config"]
        active = config["active_mask"][:].astype(bool)
        if "packet_idx" in config:
            inputs = config["packet_idx"][:][active]
        else:
            inputs = np.flatnonzero(active)  # slot index is the raw input
    inputs = np.sort(inputs.astype(int))
    if inputs.size == 0 or inputs.min() < 0 or inputs.max() >= N_SIG_SLOTS:
        raise ValueError(f"active inputs out of range 0..{N_SIG_SLOTS - 1}: {inputs.tolist()}")
    return inputs


def main(cb_h5, out_h5, bf_scale=BF_SCALE_FACTOR, ib_dada_scale=IB_DADA_SCALE):
    inputs = active_inputs(cb_h5)
    with h5py.File(cb_h5, "r") as cb:
        n_chan = int(cb.attrs["n_channels"])
        freqs_hz = cb["frequencies_hz"][:]

    mask = np.zeros((n_chan, N_SIG_SLOTS), dtype=np.uint8)
    mask[:, inputs] = 1

    Path(out_h5).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("weights_int8", data=mask)
        f.create_dataset("frequencies_hz", data=freqs_hz)
        f.create_dataset("flags", data=np.ones(n_chan, dtype=bool))
        with h5py.File(cb_h5, "r") as cb:
            cb.copy("array_config", f, name="array_config")
            cb.copy("freq_config", f, name="freq_config")
        f.attrs["format_type"] = "int8_incoh_bf_weights"
        f.attrs["version"] = "1.0"
        f.attrs["n_channels"] = n_chan
        f.attrs["n_inputs"] = N_SIG_SLOTS
        f.attrs["scale_factor"] = 1.0
        f.attrs["ib_dada_scale"] = int(ib_dada_scale)
        f.attrs["bf_scale_factor"] = int(bf_scale)
        f.attrs["paired_with_cb"] = Path(cb_h5).name
        f.attrs["active_inputs"] = inputs
    print(f"{out_h5}: {len(inputs)} inputs on, {n_chan} channels, paired with {Path(cb_h5).name}")
    print(f"inputs: {inputs.tolist()}")
    return inputs


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4, 5):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:]))
