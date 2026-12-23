"""Tests for the PSF simulator and the parallel/vectorized pixel loop.

The vectorized make_altaz_image must reproduce the original per-time
Python loop bit-for-bit (same operations, reordered), and workers>1
must match workers=1. simulate_psf_image must peak at exactly 1.0 at
the image center for any geometry.
"""

import numpy as np
import pytest

from casm_imaging.imaging.beamformer import make_altaz_image
from casm_imaging.imaging.psf import simulate_psf_image
from casm_imaging.utils.constants import C_LIGHT
from casm_imaging.utils.coordinates import altaz_to_enu

RNG = np.random.default_rng(42)

BASELINES = np.array([
    [5.0, 0.0, 0.0],
    [0.0, 8.5, 0.0],
    [3.0, 10.5, 0.1],
    [-2.0, 21.0, 0.0],
])
FREQ_HZ = np.linspace(391e6, 434e6, 24)
ALT = np.deg2rad(np.linspace(55.0, 71.0, 7))
AZ = np.deg2rad(np.linspace(288.0, 290.0, 7))


def _reference_image(vis, freq_hz, baselines, alt, az, ang_max_deg, npix, fs_sign):
    """The original algorithm: explicit per-pixel per-time loops."""
    ang = np.deg2rad(ang_max_deg)
    dalt = np.linspace(-ang, ang, npix)
    daz = np.linspace(-ang, ang, npix)
    image = np.zeros((npix, npix))
    n_time, n_freq, n_bl = vis.shape
    for i in range(npix):
        for j in range(npix):
            acc = 0.0 + 0.0j
            for t in range(n_time):
                sE, sN, sU = altaz_to_enu(alt[t] + dalt[i], az[t] + daz[j])
                tau = (baselines[:, 0] * sE + baselines[:, 1] * sN +
                       baselines[:, 2] * sU) / C_LIGHT
                phase = 2 * np.pi * freq_hz[:, None] * tau[None, :]
                acc += np.sum(vis[t] * np.exp(fs_sign * 1j * phase))
            image[i, j] = np.abs(acc) / (n_time * n_freq * n_bl)
    return image


def test_vectorized_matches_reference_loop():
    vis = (RNG.standard_normal((7, 24, 4)) +
           1j * RNG.standard_normal((7, 24, 4))).astype(np.complex64)
    ref = _reference_image(vis, FREQ_HZ, BASELINES, ALT, AZ,
                           ang_max_deg=10.0, npix=9, fs_sign=-1)
    img, _, _ = make_altaz_image(
        vis=vis, freq_hz=FREQ_HZ, baselines_enu=BASELINES,
        target_alt_rad=ALT, target_az_rad=AZ,
        ang_max_deg=10.0, npix=9, fs_sign=-1, verbose=False)
    np.testing.assert_allclose(img, ref, rtol=1e-10)


def test_parallel_matches_serial():
    vis = (RNG.standard_normal((7, 24, 4)) +
           1j * RNG.standard_normal((7, 24, 4))).astype(np.complex64)
    kwargs = dict(vis=vis, freq_hz=FREQ_HZ, baselines_enu=BASELINES,
                  target_alt_rad=ALT, target_az_rad=AZ,
                  ang_max_deg=10.0, npix=11, fs_sign=-1, verbose=False)
    serial, daz1, dalt1 = make_altaz_image(workers=1, **kwargs)
    parallel, daz2, dalt2 = make_altaz_image(workers=3, **kwargs)
    np.testing.assert_array_equal(serial, parallel)
    np.testing.assert_array_equal(daz1, daz2)
    np.testing.assert_array_equal(dalt1, dalt2)


def test_psf_peaks_at_unity_at_center():
    img, daz, dalt = simulate_psf_image(
        BASELINES, FREQ_HZ, ALT, AZ,
        ang_max_deg=15.0, npix=21, verbose=False)
    center = np.argmin(np.abs(dalt)), np.argmin(np.abs(daz))
    assert img[center] == pytest.approx(1.0, abs=1e-6)
    assert np.unravel_index(np.argmax(img), img.shape) == center
    # Everything off-source is sidelobe, strictly below the peak.
    off = img.copy()
    off[center] = 0.0
    assert off.max() < 1.0


def test_psf_conjugate_source_convention():
    """A source vis built with the OPPOSITE sign must NOT focus at center.

    Guards the exp(+i 2 pi f tau) point-source convention in
    simulate_psf_image against a silent sign flip (which would still
    produce a plausible-looking image via the mirror source).
    """
    alt = np.deg2rad(np.full(5, 60.0) + np.linspace(0, 2, 5))
    az = np.deg2rad(np.full(5, 120.0) + np.linspace(0, 3, 5))
    sE, sN, sU = altaz_to_enu(alt, az)
    s = np.stack([sE, sN, sU], axis=1)
    phase = (2 * np.pi / C_LIGHT) * FREQ_HZ[None, :, None] * (s @ BASELINES.T)[:, None, :]
    vis_wrong = np.exp(-1j * phase).astype(np.complex64)      # conjugated source
    img, daz, dalt = make_altaz_image(
        vis=vis_wrong, freq_hz=FREQ_HZ, baselines_enu=BASELINES,
        target_alt_rad=alt, target_az_rad=az,
        ang_max_deg=15.0, npix=21, fs_sign=-1, verbose=False)
    center = np.argmin(np.abs(dalt)), np.argmin(np.abs(daz))
    assert img[center] < 0.9
