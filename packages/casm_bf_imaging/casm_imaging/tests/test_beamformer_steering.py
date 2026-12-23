"""Steering-convention tests for the alt-az imagers.

These pin down the contract that caused the historical "fringes instead
of a point source" bug:

- ``make_altaz_image`` / ``make_altaz_image_fast`` apply ABSOLUTE
  steering and expect raw (not fringe-stopped) visibilities.
- ``make_altaz_image_real`` / ``make_altaz_image_real_fast`` apply
  DIFFERENTIAL steering and expect fringe-stopped visibilities.

``make_phased_sum_image`` fringe-stops in its calibration step, so it
must use the differential variants.
"""

import numpy as np
import pytest

from casm_imaging.imaging.beamformer import (
    make_altaz_image,
    make_altaz_image_real,
    make_altaz_image_real_fast,
)
from casm_imaging.utils.constants import C_LIGHT
from casm_imaging.utils.coordinates import altaz_to_enu

N_TIME = 3
FREQ_HZ = np.linspace(430e6, 460e6, 5)
ALT_RAD = np.deg2rad(60.0)
AZ_RAD = np.deg2rad(180.0)

# Four antennas, baselines up to ~50 m: many wavelengths at 450 MHz, so
# a wrong steering convention decoheres visibly across the image.
_ANTS = np.array([
    [0.0, 0.0, 0.0],
    [30.0, 0.0, 0.0],
    [0.0, 40.0, 0.0],
    [25.0, 35.0, 0.0],
])
BASELINES_ENU = np.array([
    _ANTS[j] - _ANTS[i]
    for i in range(len(_ANTS))
    for j in range(i + 1, len(_ANTS))
])


def _point_source_vis() -> np.ndarray:
    """Raw visibilities of a unit point source at (ALT_RAD, AZ_RAD).

    V[t, f, b] = exp(+i 2 pi f (b . s) / c), the phase that
    fringe-stopping with sign=-1 removes.
    """
    sE, sN, sU = altaz_to_enu(ALT_RAD, AZ_RAD)
    b_dot_s = BASELINES_ENU @ np.array([sE, sN, sU])
    phase = 2 * np.pi * FREQ_HZ[:, None] * b_dot_s[None, :] / C_LIGHT
    vis = np.exp(1j * phase)  # (n_freq, n_baseline)
    return np.broadcast_to(vis, (N_TIME,) + vis.shape).copy()


def _fringe_stopped_vis() -> np.ndarray:
    """Perfectly fringe-stopped point source: flat unit visibilities."""
    return np.ones((N_TIME, len(FREQ_HZ), len(BASELINES_ENU)), dtype=complex)


def _target_tracks():
    alt = np.full(N_TIME, ALT_RAD)
    az = np.full(N_TIME, AZ_RAD)
    return alt, az


@pytest.mark.parametrize("imager", [make_altaz_image_real, make_altaz_image_real_fast])
def test_differential_imagers_peak_on_fringe_stopped_source(imager):
    alt, az = _target_tracks()
    image, _, _ = imager(
        vis=_fringe_stopped_vis(),
        freq_hz=FREQ_HZ,
        baselines_enu=BASELINES_ENU,
        target_alt_rad=alt,
        target_az_rad=az,
        ang_max_deg=10.0,
        npix=41,
        fs_sign=-1,
        verbose=False,
    )
    center = (41 // 2, 41 // 2)
    assert np.unravel_index(np.argmax(image), image.shape) == center
    # Coherent unit-amplitude sum: the center pixel is exactly the mean.
    assert image[center] == pytest.approx(1.0, abs=1e-10)


def test_absolute_imager_peaks_on_raw_source():
    alt, az = _target_tracks()
    image, _, _ = make_altaz_image(
        vis=_point_source_vis(),
        freq_hz=FREQ_HZ,
        baselines_enu=BASELINES_ENU,
        target_alt_rad=alt,
        target_az_rad=az,
        ang_max_deg=10.0,
        npix=41,
        fs_sign=-1,
        verbose=False,
    )
    center = (41 // 2, 41 // 2)
    assert np.unravel_index(np.argmax(image), image.shape) == center
    assert image[center] == pytest.approx(1.0, abs=1e-10)


def test_absolute_imager_on_fringe_stopped_data_does_not_focus():
    """The historical make_phased_sum_image bug, kept as a tripwire.

    Feeding fringe-stopped data to the absolute-steering imager applies
    the geometric phase twice; the source must NOT reconstruct at the
    image center with full coherence.
    """
    alt, az = _target_tracks()
    image, _, _ = make_altaz_image(
        vis=_fringe_stopped_vis(),
        freq_hz=FREQ_HZ,
        baselines_enu=BASELINES_ENU,
        target_alt_rad=alt,
        target_az_rad=az,
        ang_max_deg=10.0,
        npix=41,
        fs_sign=-1,
        verbose=False,
    )
    center = (41 // 2, 41 // 2)
    assert image[center] < 0.9
