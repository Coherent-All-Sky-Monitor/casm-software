"""First-principles PSF (dirty beam) for the CASM imaging pipeline.

A beamformed image of a point source is the source convolved with the
array's point-spread function, plus noise and residual sky. The PSF is
set entirely by which (baseline, frequency, time) samples went into the
sum: antenna positions, the baseline cut, the RFI mask, and how far
the source rotated across the sky during the window. The dipole primary
beam does not enter: it varies smoothly over the imaged field and
rescales the whole image rather than shaping the sidelobes.

``simulate_psf_image`` pushes a perfect, noise-free unit point source

    V[t, f, b] = exp(+i * 2*pi * f * (b . s_target(t)) / c)

through :func:`make_altaz_image` with the exact geometry of a real
observation. The result answers two commissioning questions:

* Where should the sidelobes be, given the current layout? Compare the
  simulated and measured images feature by feature, matching sidelobe
  ridges mean the measured structure is the array geometry, not a
  calibration or position error.
* What is the best image SNR this geometry can produce? The simulated
  image's peak / annulus-sidelobe-RMS is a hard ceiling: thermal noise
  is far below the sidelobe floor for a source like Cyg A, so a real
  observation cannot beat it, only approach it.

The convenient entry point after :func:`image_around_source` is
:func:`psf_for_result`, which replays the geometry recorded in the
result dict.
"""

import numpy as np

from ..utils.constants import C_LIGHT
from ..utils.coordinates import altaz_to_enu
from .beamformer import make_altaz_image, make_lm_image


def simulate_psf_image(
    baselines_enu: np.ndarray,
    freq_hz: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    *,
    ang_max_deg: float,
    npix: int,
    fs_sign: int = -1,
    grid: str = "altaz",
    estimator: str | None = None,
    workers: int = 1,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image a perfect unit point source through the given geometry.

    Parameters
    ----------
    baselines_enu : ndarray, shape (n_baseline, 3)
        ENU baseline vectors after any baseline-length cut, so the
        PSF reflects the baselines actually imaged.
    freq_hz : ndarray, shape (n_freq,)
        Frequency axis actually imaged (after RFI masking).
    target_alt_rad, target_az_rad : ndarray, shape (n_time,)
        The source track over the observation window. Rotation
        synthesis is part of the PSF: a longer window smears the
        sidelobes and sharpens the core.
    ang_max_deg, npix, fs_sign, workers, verbose
        Forwarded to the imager.
    grid, estimator
        ``"altaz"`` (default) replays through :func:`make_altaz_image`;
        ``"lm"`` through :func:`make_lm_image` (``estimator`` then
        selects ``"real"``/``"abs"``, defaulting to ``"real"``). Match
        whatever the imaged result used (see
        ``result["geometry"]["grid"]``).

    Returns
    -------
    (image, daz_deg, dalt_deg)
        Same convention as :func:`make_altaz_image`. The peak is 1.0 at
        offset (0, 0) by construction; everything else is sidelobe.
    """
    alt = np.asarray(target_alt_rad, dtype=np.float64)
    az = np.asarray(target_az_rad, dtype=np.float64)
    sE, sN, sU = altaz_to_enu(alt, az)
    s_enu = np.stack([sE, sN, sU], axis=1)                    # (T, 3)
    b_dot_s = s_enu @ np.asarray(baselines_enu).T             # (T, B)
    # Point-source visibility, CONVENTIONS.md sign: exp(+i 2 pi f tau).
    phase = (2 * np.pi / C_LIGHT) * \
        np.asarray(freq_hz)[None, :, None] * b_dot_s[:, None, :]
    vis = np.exp(1j * phase).astype(np.complex64)

    if grid == "lm":
        return make_lm_image(
            vis=vis, freq_hz=freq_hz, baselines_enu=baselines_enu,
            target_alt_rad=alt, target_az_rad=az,
            ang_max_deg=ang_max_deg, npix=npix, fs_sign=fs_sign,
            estimator=estimator or "real",
            workers=workers, verbose=verbose,
        )
    return make_altaz_image(
        vis=vis, freq_hz=freq_hz, baselines_enu=baselines_enu,
        target_alt_rad=alt, target_az_rad=az,
        ang_max_deg=ang_max_deg, npix=npix, fs_sign=fs_sign,
        workers=workers, verbose=verbose,
    )


def psf_for_result(result: dict, *, workers: int = 1,
                   verbose: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PSF matching an :func:`image_around_source` result.

    Replays the geometry the imager recorded in its result dict
    (baselines after the length cut, RFI-surviving frequencies, the
    source track, grid size), so ``psf`` and ``result['image']`` are
    directly comparable pixel for pixel.
    """
    geo = result["geometry"]
    return simulate_psf_image(
        baselines_enu=result["baselines"]["baselines_enu"],
        freq_hz=geo["freq_hz"],
        target_alt_rad=np.deg2rad(geo["target_alt_deg"]),
        target_az_rad=np.deg2rad(geo["target_az_deg"]),
        ang_max_deg=geo["ang_max_deg"],
        npix=geo["npix"],
        fs_sign=geo["fs_sign"],
        grid=geo.get("grid", "altaz"),
        estimator=geo.get("estimator"),
        workers=workers,
        verbose=verbose,
    )
