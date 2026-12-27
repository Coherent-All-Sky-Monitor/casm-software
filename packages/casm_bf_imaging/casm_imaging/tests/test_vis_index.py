"""The imagers read each antenna's visibility input, not its packet input.

The two numbers differ on a layout with gaps in the packet inputs. An imager
that uses the packet input then reads another antenna's data, and the image of
a point source loses part of its peak without any error.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import casm_io.correlator as correlator
from casm_io.correlator import AntennaMapping
from casm_io.correlator.baselines import triu_flat_index
from casm_vis_analysis.sources import source_altaz

from casm_imaging.imaging.allsky import make_allsky_image, altaz_to_lm
from casm_imaging.imaging.calvis import BaselineSet
from casm_imaging.imaging.pipeline import image_around_source
from casm_imaging.utils.constants import C_LIGHT
from casm_imaging.utils.coordinates import altaz_to_enu

N_INPUTS = 84
FREQ_HZ = np.linspace(400e6, 470e6, 8)
FMT = SimpleNamespace(nsig=N_INPUTS, nchan=FREQ_HZ.size)
# The Sun is high at the array at this time.
TIMES = 1.78207e9 + 137.4 * np.arange(2)


@pytest.fixture
def ant(tmp_path):
    """F-engines 0 and 6; vis_index is packet_idx - 2 above input 65."""
    rows = []
    for fid in (0, 6):
        for adc in range(12):
            s = 12 * fid + adc
            k = adc // 2
            rows.append(dict(antenna=6 * (fid // 6) + k + 1, x=0.4 * k + 0.13 * k * k,
                             y=-2.1 * (fid // 6) - 0.5 * (k % 3), z=0.0, snap=fid,
                             adc=adc, packet_idx=s, pol=adc % 2,
                             vis_index=s if s < 64 else s - 2,
                             functional=1, include_in_beamforming=1))
    path = tmp_path / "layout.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return AntennaMapping.load(str(path), pol=0)


def _point_source(ant, alt_rad, az_rad):
    """Full triangle (T, F, n_bl) with a unit source seen by the listed antennas only."""
    df = ant.dataframe
    pos = np.zeros((N_INPUTS, 3))
    on = np.zeros(N_INPUTS, bool)
    for a in ant.active_antennas():
        i = ant.vis_index(a)
        pos[i] = df.loc[df["antenna_id"] == a, ["x_m", "y_m", "z_m"]].values[0]
        on[i] = True
    s = np.stack(altaz_to_enu(np.atleast_1d(alt_rad), np.atleast_1d(az_rad)), axis=1)
    vis = np.zeros((len(s), FREQ_HZ.size, N_INPUTS * (N_INPUTS + 1) // 2), np.complex64)
    for i in np.flatnonzero(on):
        for j in np.flatnonzero(on):
            if i < j:
                tau = s @ (pos[j] - pos[i]) / C_LIGHT
                vis[:, :, triu_flat_index(N_INPUTS, i, j)] = np.exp(
                    2j * np.pi * tau[:, None] * FREQ_HZ)
    return vis


def test_baseline_set_point_source_peaks_at_one(ant):
    alt, az = 55.0, 150.0
    vis = _point_source(ant, np.deg2rad(alt), np.deg2rad(az))
    bs = BaselineSet.build(ant=ant, fmt=FMT)
    out, freq_hz = bs.extract(dict(vis=vis, freq_mhz=FREQ_HZ / 1e6))
    image, l_axis, m_axis = make_allsky_image(out[0], freq_hz, bs.baselines_enu, npix=201)
    l0, m0 = altaz_to_lm(alt, az)
    at_source = image[np.argmin(abs(m_axis - m0)), np.argmin(abs(l_axis - l0))]
    assert at_source > 0.97


def test_image_around_source_peaks_at_one(ant, monkeypatch):
    alt, az = source_altaz("sun", TIMES)
    assert np.min(alt) > 20.0
    vis = _point_source(ant, np.deg2rad(alt), np.deg2rad(az))
    monkeypatch.setattr(correlator, "read_visibilities", lambda **kw: dict(
        vis=vis, freq_mhz=FREQ_HZ / 1e6, time_unix=TIMES))

    from bf_weights_generator import CalibrationWeights
    ids = sorted(ant.active_antennas())
    cal = CalibrationWeights.__new__(CalibrationWeights)
    cal.weights = np.ones((len(ids), FREQ_HZ.size), np.complex64)
    cal.frequencies_hz = FREQ_HZ
    cal.ant_ids = np.array(ids)
    cal.flags = np.ones(FREQ_HZ.size, bool)

    res = image_around_source("sun", cal_h5=cal, time_start="", time_end="", ant=ant,
                              fmt=FMT, rfi_mask_version=None, ang_max_deg=4.0, npix=9,
                              grid="lm", show=False, verbose=False)
    assert res["image"][4, 4] == pytest.approx(1.0, abs=1e-3)
