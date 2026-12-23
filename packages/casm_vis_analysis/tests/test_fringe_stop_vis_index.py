"""fringe_stop slices the full triangle by visibility index."""

import numpy as np
import pandas as pd
import pytest

from casm_io.correlator.baselines import triu_flat_index
from casm_io.correlator.mapping import AntennaMapping

from casm_vis_analysis.fringe_stop import fringe_stop

pytestmark = pytest.mark.skipif(not hasattr(AntennaMapping, "vis_index"),
                                reason="casm_io without vis_index")


def _layout(tmp_path):
    """F-IDs 0 and 6; vis_index = packet_index - 2 above 65, as on the rebuilt array."""
    rows = []
    for fid, plank in ((0, 0), (6, 1)):
        for j, a0 in enumerate((2, 0)):
            for p in (0, 1):
                adc = a0 + p
                s = 12 * fid + adc
                rows.append(dict(antenna=2 * plank + j + 1, x=0.4 * j, y=-0.5 * plank,
                                 z=0.0, snap=fid, adc=adc, packet_idx=s, pol=p,
                                 vis_index=s if s < 64 else s - 2,
                                 functional=1, include_in_beamforming=1))
    path = tmp_path / "dualpol.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize("pol", [0, 1])
def test_ref_target_slice_uses_vis_index(tmp_path, pol):
    n_inputs = 80
    vis = np.zeros((2, 3, n_inputs * (n_inputs + 1) // 2), np.complex64)
    for i in range(n_inputs):
        for j in range(i, n_inputs):
            vis[:, :, triu_flat_index(n_inputs, i, j)] = i + 1j * j
    data = dict(vis=vis, freq_mhz=np.array([440.0, 441.0, 442.0]),
                time_unix=np.array([1.7666e9, 1.7666e9 + 10.0]))
    ant = AntennaMapping.load(_layout(tmp_path), pol=pol)
    ref = 2
    fs = fringe_stop(data, ant, ref_ant=ref, source="sun", min_alt_deg=-90.0)
    vr = ant.vis_index(ref)
    for k, a in enumerate(fs["target_aids"]):
        va = ant.vis_index(a)
        lo, hi = sorted((vr, va))
        want = lo + 1j * hi
        if va < vr:
            want = np.conj(want)
        assert fs["vis"][0, 0, k] == pytest.approx(want)
