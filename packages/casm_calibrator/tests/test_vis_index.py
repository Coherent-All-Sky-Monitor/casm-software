"""The solve matrix reads each antenna at its visibility index."""

import numpy as np
import pandas as pd
import pytest

from casm_io.correlator.baselines import triu_flat_index
from casm_io.correlator.mapping import AntennaMapping

from casm_calibrator import _build_hermitian_matrix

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


def _coded_triangle(n_inputs):
    """V[i, j] = i + 1j * j on the stored upper triangle (i <= j)."""
    vis = np.zeros((1, 1, n_inputs * (n_inputs + 1) // 2), np.complex64)
    for i in range(n_inputs):
        for j in range(i, n_inputs):
            vis[0, 0, triu_flat_index(n_inputs, i, j)] = i + 1j * j
    return vis


@pytest.mark.parametrize("pol", [0, 1])
def test_matrix_uses_vis_index(tmp_path, pol):
    ant = AntennaMapping.load(_layout(tmp_path), pol=pol)
    mat = _build_hermitian_matrix(_coded_triangle(80), ant)
    active = sorted(ant.active_antennas())
    v = [ant.vis_index(a) for a in active]
    assert max(v) > 64                      # SNAP F-ID 6 rows are shifted
    for i, a in enumerate(active):
        for k, b in enumerate(active):
            if i == k:
                continue
            lo, hi = sorted((v[i], v[k]))
            want = lo + 1j * hi
            if v[i] > v[k]:
                want = np.conj(want)
            assert mat[0, i, k] == pytest.approx(want)
