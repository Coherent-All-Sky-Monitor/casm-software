"""Tests for the all-sky imager and the BaselineSet extraction layer.

make_allsky_image is pure geometry, tested against a synthetic point
source. BaselineSet uses a synthetic layout.
"""

import numpy as np
import pytest

from casm_imaging.imaging.allsky import make_allsky_image, altaz_to_lm
from casm_imaging.imaging.calvis import BaselineSet, condition
from casm_imaging.utils.constants import C_LIGHT
from casm_imaging.utils.coordinates import altaz_to_enu

BASELINES = np.array([
    [5.0, 0.0, 0.0],
    [0.0, 8.5, 0.0],
    [3.0, 10.5, 0.1],
    [-2.0, 21.0, 0.0],
])
FREQ_HZ = np.linspace(391e6, 484e6, 48)


def _point_source_vis(alt_deg, az_deg):
    sE, sN, sU = altaz_to_enu(np.deg2rad(alt_deg), np.deg2rad(az_deg))
    b_dot_s = BASELINES @ np.array([sE, sN, sU])
    phase = 2 * np.pi * FREQ_HZ[:, None] * b_dot_s[None, :] / C_LIGHT
    return np.exp(1j * phase).astype(np.complex64)


def test_altaz_to_lm_landmarks():
    l, m = altaz_to_lm(90.0, 0.0)          # zenith
    assert abs(l) < 1e-12 and abs(m) < 1e-12
    l, m = altaz_to_lm(0.0, 90.0)          # east horizon
    assert l == pytest.approx(1.0) and m == pytest.approx(0.0, abs=1e-12)
    l, m = altaz_to_lm(0.0, 0.0)           # north horizon
    assert l == pytest.approx(0.0, abs=1e-12) and m == pytest.approx(1.0)


def test_allsky_point_source_lands_on_its_marker():
    alt, az = 47.0, 132.0
    vis = _point_source_vis(alt, az)
    image, l_axis, m_axis = make_allsky_image(vis, FREQ_HZ, BASELINES, npix=201)
    i_m, i_l = np.unravel_index(np.nanargmax(image), image.shape)
    l_exp, m_exp = altaz_to_lm(alt, az)
    pix = l_axis[1] - l_axis[0]
    assert abs(l_axis[i_l] - l_exp) <= pix
    assert abs(m_axis[i_m] - m_exp) <= pix
    # peak slightly below 1.0 only because the source is not exactly on
    # a grid node
    assert np.nanmax(image) > 0.97


def test_allsky_masks_below_horizon():
    vis = _point_source_vis(60.0, 0.0)
    image, l_axis, m_axis = make_allsky_image(vis, FREQ_HZ, BASELINES, npix=61)
    ll, mm = np.meshgrid(l_axis, m_axis)
    assert np.all(np.isnan(image[ll ** 2 + mm ** 2 > 1.0]))
    assert np.all(np.isfinite(image[ll ** 2 + mm ** 2 <= 1.0]))


def test_allsky_time_axis_is_averaged():
    vis = _point_source_vis(60.0, 200.0)
    stack = np.stack([vis, vis, vis])       # (T, F, B), identical frames
    img1, _, _ = make_allsky_image(vis, FREQ_HZ, BASELINES, npix=41)
    img3, _, _ = make_allsky_image(stack, FREQ_HZ, BASELINES, npix=41)
    np.testing.assert_allclose(img1, img3, rtol=1e-6)


def test_allsky_real_estimator_is_linear_dirty_image():
    """estimator='real' gives the signed linear dirty image: same peak
    as abs at the source, negative sidelobes elsewhere, linear in V."""
    vis = _point_source_vis(47.0, 132.0)
    img_abs, _, _ = make_allsky_image(vis, FREQ_HZ, BASELINES, npix=101)
    img_re, _, _ = make_allsky_image(vis, FREQ_HZ, BASELINES, npix=101,
                                     estimator="real")
    # Re{sum} <= |sum| everywhere, and near-equal at the source (the
    # small deficit is the residual phase of an off-grid-node source).
    assert np.all(img_re[np.isfinite(img_re)] <=
                  img_abs[np.isfinite(img_abs)] + 1e-9)
    assert np.nanmax(img_re) > 0.85 * np.nanmax(img_abs)
    assert np.nanmin(img_re) < -0.05          # negative sidelobes exist
    # linearity: doubling V doubles the image everywhere
    img_2x, _, _ = make_allsky_image(2 * vis, FREQ_HZ, BASELINES, npix=101,
                                     estimator="real")
    np.testing.assert_allclose(img_2x, 2 * img_re, rtol=1e-5)
    with pytest.raises(ValueError):
        make_allsky_image(vis, FREQ_HZ, BASELINES, npix=41, estimator="log")


def test_lm_image_point_source_near_zenith():
    """The tangent-plane imager keeps a transit-window source at the
    center, where the plate-carree alt/az grid would degenerate."""
    from casm_imaging.imaging.beamformer import make_lm_image

    # 3-sample track through alt 86 deg with the azimuth slewing fast,
    # like Cyg A at OVRO transit.
    alt = np.deg2rad(np.array([84.0, 86.4, 84.5]))
    az = np.deg2rad(np.array([54.0, 352.0, 305.0]))
    sE, sN, sU = altaz_to_enu(alt, az)
    b_dot_s = np.stack([sE, sN, sU], axis=1) @ BASELINES.T      # (T, B)
    phase = 2 * np.pi * FREQ_HZ[None, :, None] * b_dot_s[:, None, :] / C_LIGHT
    vis = np.exp(1j * phase).astype(np.complex64)               # unit source

    img, dl_deg, dm_deg = make_lm_image(
        vis, FREQ_HZ, BASELINES, alt, az,
        ang_max_deg=10.0, npix=81, verbose=False)
    i_m, i_l = np.unravel_index(np.nanargmax(img), img.shape)
    assert abs(dl_deg[i_l]) <= dl_deg[1] - dl_deg[0]            # peak at center
    assert abs(dm_deg[i_m]) <= dm_deg[1] - dm_deg[0]
    assert img.max() > 0.97                                     # coherent track
    assert img.min() < 0                                        # signed image


def test_lm_image_abs_matches_altaz_peak():
    """At moderate altitude, lm and altaz imagers agree on the peak."""
    from casm_imaging.imaging.beamformer import make_lm_image, make_altaz_image

    alt = np.deg2rad(np.array([50.0]))
    az = np.deg2rad(np.array([120.0]))
    sE, sN, sU = altaz_to_enu(alt, az)
    b_dot_s = np.stack([sE, sN, sU], axis=1) @ BASELINES.T
    phase = 2 * np.pi * FREQ_HZ[None, :, None] * b_dot_s[:, None, :] / C_LIGHT
    vis = np.exp(1j * phase).astype(np.complex64)

    img_lm, _, _ = make_lm_image(vis, FREQ_HZ, BASELINES, alt, az,
                                 ang_max_deg=5.0, npix=41,
                                 estimator="abs", verbose=False)
    img_aa, _, _ = make_altaz_image(vis, FREQ_HZ, BASELINES, alt, az,
                                    ang_max_deg=5.0, npix=41, verbose=False)
    assert img_lm.max() == pytest.approx(1.0, abs=1e-6)
    assert img_aa.max() == pytest.approx(1.0, abs=1e-6)


def test_baseline_set_from_canonical_layout(tmp_path, monkeypatch):
    layout = tmp_path / "array.csv"
    layout.write_text(
        "antenna_id,snap_id,adc,packet_index,x_m,y_m,z_m\n"
        "1,0,0,0,0,0,0\n"
        "2,0,1,1,2,0,0\n"
        "3,0,2,2,0,8,0\n"
    )
    monkeypatch.setenv("CASM_LAYOUT_CSV", str(layout))
    bs = BaselineSet.build(min_baseline_m=5.0)
    n_ant = len(bs.antenna_ids)
    assert len(bs.pairs) < n_ant * (n_ant - 1) // 2      # cut removed some
    assert np.all(np.linalg.norm(bs.baselines_enu, axis=1) >= 5.0)
    # unit cal when no cal file is given
    assert np.all(bs.cal_pair == 1.0 + 0j)
    assert len(bs.flat_index) == len(bs.pairs) == len(bs.conjugate)
    assert len(np.unique(bs.flat_index)) == len(bs.flat_index)


def test_condition_freq_avg_means():
    rng = np.random.default_rng(3)
    vis = (rng.standard_normal((4, 32, 5)) +
           1j * rng.standard_normal((4, 32, 5))).astype(np.complex64)
    freq = np.linspace(400e6, 431e6, 32)
    out, f_out = condition(vis, freq, freq_avg=8)
    assert out.shape == (4, 4, 5)
    np.testing.assert_allclose(f_out, freq.reshape(4, 8).mean(axis=1))
    np.testing.assert_allclose(out[0, 0], vis[0, :8].mean(axis=0), rtol=1e-5)


def test_condition_bandpass_norm_unit_median():
    rng = np.random.default_rng(4)
    vis = (rng.standard_normal((16, 8, 3)) +
           1j * rng.standard_normal((16, 8, 3))).astype(np.complex64) * 37.0
    out, _ = condition(vis, np.linspace(400e6, 407e6, 8),
                       normalize_bandpass=True)
    med = np.median(np.abs(out), axis=0)
    np.testing.assert_allclose(med, 1.0, rtol=1e-5)


def test_allsky_norm_is_shared_linear():
    """allsky_norm gives one plain linear scale for the whole stack."""
    from matplotlib.colors import Normalize
    from casm_imaging.imaging.allsky import allsky_norm

    snaps = [{"image": np.full((8, 8), 0.01)},
             {"image": np.full((8, 8), 1.0)}]
    n = allsky_norm(snaps, percentile_scale=100.0)
    assert type(n) is Normalize                 # no nonlinear stretch
    assert n.vmin == 0 and n.vmax == pytest.approx(1.0)
    assert float(n(0.5)) == pytest.approx(0.5)  # linear response


def test_plot_frame_defaults_to_per_frame_scale():
    """Without a norm, each frame autoscales to its own maximum, so a
    faint night frame renders with full contrast."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from casm_imaging.imaging.allsky import plot_allsky_frame

    faint = {"image": np.full((8, 8), 0.01), "time_unix": 1.75e9,
             "sources": {}}
    fig, ax = plt.subplots()
    im = plot_allsky_frame(ax, faint)
    assert im.get_clim() == pytest.approx((0.0, 0.01))
    plt.close(fig)
