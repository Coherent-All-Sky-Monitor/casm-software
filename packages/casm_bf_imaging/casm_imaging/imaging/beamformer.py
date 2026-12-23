"""
Alt-Az beamformer for CASM phased sum imaging.

Implements coherent phased array beamforming in altitude-azimuth coordinates.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from ..utils.constants import C_LIGHT
from ..utils.coordinates import altaz_to_enu

# Per-worker state for the parallel pixel loop. Populated once per worker
# process by _pixel_worker_init, read by _pixel_block. Arrays are sent to
# each worker at pool startup (a few tens of MB for a typical image), not
# once per pixel block.
_PIX = {}


def _pixel_worker_init(vis, freq_hz, baselines_enu, target_alt_rad,
                       target_az_rad, dalt_rad, daz_rad, npix, fs_sign):
    _PIX.update(
        vis=vis, freq_hz=freq_hz, baselines_enu=baselines_enu,
        target_alt_rad=target_alt_rad, target_az_rad=target_az_rad,
        dalt_rad=dalt_rad, daz_rad=daz_rad, npix=npix, fs_sign=fs_sign,
    )


def _pixel_block(pix_indices):
    """abs-of-coherent-sum for a block of flat pixel indices (unnormalized)."""
    p = _PIX
    two_pi_f_over_c = 2 * np.pi * p["freq_hz"] / C_LIGHT      # (F,)
    out = np.empty(len(pix_indices), dtype=np.float64)
    for n, pix in enumerate(pix_indices):
        i_alt, i_az = divmod(int(pix), p["npix"])
        alt = p["target_alt_rad"] + p["dalt_rad"][i_alt]       # (T,)
        az = p["target_az_rad"] + p["daz_rad"][i_az]
        sE, sN, sU = altaz_to_enu(alt, az)
        s_enu = np.stack([sE, sN, sU], axis=1)                 # (T, 3)
        b_dot_s = s_enu @ p["baselines_enu"].T                 # (T, B)
        phase = two_pi_f_over_c[None, :, None] * b_dot_s[:, None, :]
        out[n] = np.abs(np.sum(p["vis"] * np.exp(p["fs_sign"] * 1j * phase)))
    return out


# Per-worker state for the tangent-plane (l,m) pixel loop, same
# pattern as _PIX above, separate dict because the steering math differs.
_LM = {}


def _lm_worker_init(vis, freq_hz, baselines_enu, s0, e_l, e_m,
                    l_axis, m_axis, npix, fs_sign, estimator):
    _LM.update(vis=vis, freq_hz=freq_hz, baselines_enu=baselines_enu,
               s0=s0, e_l=e_l, e_m=e_m, l_axis=l_axis, m_axis=m_axis,
               npix=npix, fs_sign=fs_sign, estimator=estimator)


def _lm_block(pix_indices):
    """Dirty-image value for a block of flat pixel indices (unnormalized)."""
    p = _LM
    two_pi_f_over_c = 2 * np.pi * p["freq_hz"] / C_LIGHT      # (F,)
    out = np.empty(len(pix_indices), dtype=np.float64)
    for n, pix in enumerate(pix_indices):
        i_m, i_l = divmod(int(pix), p["npix"])
        l, m = p["l_axis"][i_l], p["m_axis"][i_m]
        n0 = np.sqrt(max(0.0, 1.0 - l * l - m * m))
        # Pixel direction per time: SIN projection on the tangent plane
        # that tracks the source (s0, e_l, e_m are orthonormal per time).
        s_pix = n0 * p["s0"] + l * p["e_l"] + m * p["e_m"]     # (T, 3)
        b_dot_s = s_pix @ p["baselines_enu"].T                 # (T, B)
        phase = two_pi_f_over_c[None, :, None] * b_dot_s[:, None, :]
        tot = np.sum(p["vis"] * np.exp(p["fs_sign"] * 1j * phase))
        out[n] = tot.real if p["estimator"] == "real" else np.abs(tot)
    return out


def make_lm_image(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int = -1,
    estimator: str = "real",
    workers: int = 1,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard dirty image on a source-tracking tangent-plane (l,m) grid.

    This is the linear estimator the interferometry community calls the
    dirty image, evaluated by direct DFT (no gridding, exact w-term):

        I(l, m) = Re{ sum over t,f,b of V * exp(fs_sign*i*2*pi*f*(b.s)/c) }
                  / (T*F*B)

    The real part of the half-plane baseline sum equals half the
    Hermitian-completed sum, so the image is signed and linear in V.
    A point source appears as the array PSF with its negative sidelobes.
    :func:`make_altaz_image` returns |sum| (non-negative and nonlinear).

    The pixel grid is a proper tangent-plane (SIN) projection re-anchored
    to the source's instantaneous alt/az at every integration: l runs
    along increasing azimuth (east on the sky at the source), m along
    increasing altitude. Pixel offsets are true sky angles at every
    altitude, including during zenith transit. The plate-carree (dalt, daz)
    grid's azimuth axis compresses by cos(alt) and crosses the pole near
    zenith.

    Args:
        vis: Visibility array, shape (n_time, n_freq, n_baseline),
             calibrated (one triangle of baselines, no conjugates)
        freq_hz: Frequency array in Hz, shape (n_freq,)
        baselines_enu: Baseline vectors, shape (n_baseline, 3), ENU meters
        target_alt_rad: Source altitude in radians, shape (n_time,)
        target_az_rad: Source azimuth in radians, shape (n_time,)
        ang_max_deg: Half-width of the image in true sky degrees
        npix: Pixels per side
        fs_sign: Steering sign convention (-1 default, matches the stack)
        estimator: "real" (default, linear dirty image) or "abs"
                   (magnitude, matches make_altaz_image's estimator)
        workers: Pixel-loop process count (identical results to serial)
        verbose: Show progress bar

    Returns:
        Tuple of:
            - image: shape (npix, npix); image[i_m, i_l]
            - dl_deg: l offset axis in true sky degrees, shape (npix,)
            - dm_deg: m offset axis in true sky degrees, shape (npix,)
    """
    if estimator not in ("abs", "real"):
        raise ValueError(f"estimator must be 'abs' or 'real', got {estimator!r}")
    n_time, n_freq, n_baseline = vis.shape

    # Uniform grid in true offset angle; direction cosines l = sin(theta).
    theta = np.deg2rad(np.linspace(-ang_max_deg, ang_max_deg, npix))
    l_axis = np.sin(theta)
    m_axis = np.sin(theta)
    d_deg = np.rad2deg(theta)

    alt = np.asarray(target_alt_rad, dtype=np.float64)
    az = np.asarray(target_az_rad, dtype=np.float64)
    sE, sN, sU = altaz_to_enu(alt, az)
    s0 = np.stack([sE, sN, sU], axis=1)                        # (T, 3)
    # Orthonormal tangent basis at the source, per time:
    # e_l = d(s)/d(az)/cos(alt) (increasing azimuth), e_m = d(s)/d(alt).
    e_l = np.stack([np.cos(az), -np.sin(az), np.zeros_like(az)], axis=1)
    e_m = np.stack([-np.sin(alt) * np.sin(az),
                    -np.sin(alt) * np.cos(az),
                    np.cos(alt)], axis=1)

    if verbose:
        print(f"Generating {npix}×{npix} l,m dirty image ({estimator})...")
        print(f"  Time samples: {n_time}")
        print(f"  Frequencies: {n_freq}")
        print(f"  Baselines: {n_baseline}")
        if workers > 1:
            print(f"  Workers: {workers}")

    init_args = (np.asarray(vis), np.asarray(freq_hz, dtype=np.float64),
                 np.asarray(baselines_enu, dtype=np.float64),
                 s0, e_l, e_m, l_axis, m_axis, npix, fs_sign, estimator)

    all_pix = np.arange(npix * npix)
    if workers <= 1:
        _lm_worker_init(*init_args)
        try:
            blocks = np.array_split(all_pix, max(npix, 1))
            if verbose:
                blocks = tqdm(blocks, desc="  Pixel rows", ncols=80)
            flat = np.concatenate([_lm_block(b) for b in blocks])
        finally:
            _LM.clear()
    else:
        blocks = np.array_split(all_pix, npix)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_lm_worker_init, initargs=init_args,
        ) as pool:
            results = pool.map(_lm_block, blocks)
            if verbose:
                results = tqdm(results, total=len(blocks),
                               desc="  Pixel rows", ncols=80)
            flat = np.concatenate(list(results))

    image = flat.reshape(npix, npix) / (n_time * n_freq * n_baseline)

    if verbose:
        print(f"  Image range: {image.min():.3e} to {image.max():.3e}")

    return image, d_deg, d_deg


def make_altaz_image(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int = -1,
    include_conjugates: bool = False,
    workers: int = 1,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Alt-Az beamformer image.

    Args:
        vis: Visibility array, shape (n_time, n_freq, n_baseline)
             Should be fringe-stopped and delay-corrected
        freq_hz: Frequency array in Hz, shape (n_freq,)
        baselines_enu: Baseline vectors, shape (n_baseline, 3) as [E, N, U] meters
        target_alt_rad: Target altitude in radians, shape (n_time,)
        target_az_rad: Target azimuth in radians, shape (n_time,)
        ang_max_deg: Half-width of image in degrees
        npix: Number of pixels per side
        fs_sign: Sign for fringe-stop phase (-1 default)
        include_conjugates: Whether to include conjugate baselines
        workers: Pixel-loop process count. 1 (default) stays in-process;
                 the pixel grid is embarrassingly parallel, so on a
                 many-core machine values of 16-32 give near-linear
                 speedup. Results are identical to workers=1.
        verbose: Show progress bar

    Returns:
        Tuple of:
            - image: Beam response, shape (npix, npix)
            - daz_deg: Azimuth offset axis in degrees, shape (npix,)
            - dalt_deg: Altitude offset axis in degrees, shape (npix,)
    """
    n_time, n_freq, n_baseline = vis.shape

    # Expand with conjugate baselines if requested
    if include_conjugates:
        vis_expanded = np.concatenate([vis, np.conj(vis)], axis=2)
        baselines_expanded = np.concatenate([baselines_enu, -baselines_enu], axis=0)
    else:
        vis_expanded = vis
        baselines_expanded = baselines_enu

    n_baseline_eff = baselines_expanded.shape[0]

    # Create pixel grid
    ang_max_rad = np.deg2rad(ang_max_deg)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    if verbose:
        print(f"Generating {npix}×{npix} beamformer image...")
        print(f"  Time samples: {n_time}")
        print(f"  Frequencies: {n_freq}")
        print(f"  Baselines: {n_baseline_eff}")
        print(f"  Fringe-stop sign: {fs_sign:+d}")
        if workers > 1:
            print(f"  Workers: {workers}")

    target_alt_rad = np.asarray(target_alt_rad, dtype=np.float64)
    target_az_rad = np.asarray(target_az_rad, dtype=np.float64)
    init_args = (vis_expanded, np.asarray(freq_hz, dtype=np.float64),
                 np.asarray(baselines_expanded, dtype=np.float64),
                 target_alt_rad, target_az_rad,
                 dalt_rad, daz_rad, npix, fs_sign)

    all_pix = np.arange(npix * npix)
    if workers <= 1:
        _pixel_worker_init(*init_args)
        try:
            blocks = np.array_split(all_pix, max(npix, 1))
            if verbose:
                blocks = tqdm(blocks, desc="  Pixel rows", ncols=80)
            flat = np.concatenate([_pixel_block(b) for b in blocks])
        finally:
            _PIX.clear()
    else:
        # One block per row keeps ~npix tasks in flight, enough for
        # load-balancing without per-pixel dispatch overhead.
        blocks = np.array_split(all_pix, npix)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_pixel_worker_init, initargs=init_args,
        ) as pool:
            results = pool.map(_pixel_block, blocks)
            if verbose:
                results = tqdm(results, total=len(blocks),
                               desc="  Pixel rows", ncols=80)
            flat = np.concatenate(list(results))

    image = flat.reshape(npix, npix) / (n_time * n_freq * n_baseline_eff)

    if verbose:
        print(f"  Image range: {image.min():.3e} to {image.max():.3e}")

    return image, daz_deg, dalt_deg


def make_altaz_image_fast(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int = -1,
    include_conjugates: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Faster Alt-Az beamformer using vectorized time averaging.

    Same interface as make_altaz_image but optimized for speed.
    Averages over time first, then loops over pixels.
    """
    n_time, n_freq, n_baseline = vis.shape

    # Expand with conjugate baselines if requested
    if include_conjugates:
        vis_expanded = np.concatenate([vis, np.conj(vis)], axis=2)
        baselines_expanded = np.concatenate([baselines_enu, -baselines_enu], axis=0)
    else:
        vis_expanded = vis
        baselines_expanded = baselines_enu

    n_baseline_eff = baselines_expanded.shape[0]

    # Create pixel grid
    ang_max_rad = np.deg2rad(ang_max_deg)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    # Initialize image
    image = np.zeros((npix, npix), dtype=np.float64)

    # Wavenumber: k = 2π × f / c
    k = 2 * np.pi * freq_hz / C_LIGHT

    if verbose:
        print(f"Generating {npix}×{npix} beamformer image (fast mode)...")
        print(f"  Time samples: {n_time}")
        print(f"  Frequencies: {n_freq}")
        print(f"  Baselines: {n_baseline} (×2 with conjugates = {n_baseline_eff})")

    # Pre-compute mean target direction
    mean_alt = np.mean(target_alt_rad)
    mean_az = np.mean(target_az_rad)

    # Time-average the visibility (loses some accuracy for long observations)
    vis_mean = np.mean(vis_expanded, axis=0)  # (n_freq, n_baseline_eff)

    # Loop over pixels
    pixel_iter = range(npix * npix)
    if verbose:
        pixel_iter = tqdm(pixel_iter, desc="  Pixels", ncols=80)

    for pix_idx in pixel_iter:
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        # Pixel direction using mean target position
        alt_pix = mean_alt + dalt_rad[i_alt]
        az_pix = mean_az + daz_rad[i_az]

        # Convert to ENU unit vector
        sE, sN, sU = altaz_to_enu(alt_pix, az_pix)

        # Dot product: b · s for all baselines
        b_dot_s = (baselines_expanded[:, 0] * sE +
                   baselines_expanded[:, 1] * sN +
                   baselines_expanded[:, 2] * sU)

        # Phase: (n_freq, n_baseline_eff)
        phase = k[:, None] * b_dot_s[None, :]
        phasor = np.exp(fs_sign * 1j * phase)

        # Sum over frequencies and baselines
        acc = np.sum(vis_mean * phasor)

        # Absolute value of the coherent mean. Time is already averaged
        # into vis_mean; divide by freq and baseline counts so the scale
        # matches make_altaz_image (a unit point source peaks at 1.0).
        image[i_alt, i_az] = np.abs(acc) / (n_freq * n_baseline_eff)

    if verbose:
        print(f"  Image range: {image.min():.3e} to {image.max():.3e}")

    return image, daz_deg, dalt_deg


def make_altaz_image_real(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int = -1,
    include_conjugates: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Alt-Az beamformer image using REAL PART of coherent sum.

    Unlike make_altaz_image() which uses abs(), this returns the real
    component of the phased visibility sum, which can show positive
    and negative values (useful for interferometric imaging).

    Input visibilities should be:
    - Fringe-stopped toward the target source
    - Delay calibrated (with phase offset subtraction)
    - Have flat residual phase near zero

    The beamformer applies DIFFERENTIAL steering from the fringe-stop
    direction to each pixel direction. At delta=0, no additional phase
    is applied since the data is already pointed at the target.

    Args:
        vis: Visibility array, shape (n_time, n_freq, n_baseline)
             Should be fringe-stopped and delay-corrected toward target
        freq_hz: Frequency array in Hz, shape (n_freq,)
        baselines_enu: Baseline vectors, shape (n_baseline, 3) as [E, N, U] meters
        target_alt_rad: Target altitude in radians, shape (n_time,)
        target_az_rad: Target azimuth in radians, shape (n_time,)
        ang_max_deg: Half-width of image in degrees
        npix: Number of pixels per side
        fs_sign: Sign for differential steering phase (-1 default)
        include_conjugates: Whether to include conjugate baselines
        verbose: Show progress bar

    Returns:
        Tuple of:
            - image: Real-valued beam response, shape (npix, npix)
            - daz_deg: Azimuth offset axis in degrees, shape (npix,)
            - dalt_deg: Altitude offset axis in degrees, shape (npix,)
    """
    n_time, n_freq, n_baseline = vis.shape

    # Expand with conjugate baselines if requested
    if include_conjugates:
        vis_expanded = np.concatenate([vis, np.conj(vis)], axis=2)
        baselines_expanded = np.concatenate([baselines_enu, -baselines_enu], axis=0)
    else:
        vis_expanded = vis
        baselines_expanded = baselines_enu

    n_baseline_eff = baselines_expanded.shape[0]

    # Create pixel grid
    ang_max_rad = np.deg2rad(ang_max_deg)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    # Initialize image
    image = np.zeros((npix, npix), dtype=np.float64)

    if verbose:
        print(f"Generating {npix}×{npix} beamformer image (real mode)...")
        print(f"  Time samples: {n_time}")
        print(f"  Frequencies: {n_freq}")
        print(f"  Baselines: {n_baseline_eff}")
        print(f"  Steering sign: {fs_sign:+d}")

    # Loop over pixels
    pixel_iter = range(npix * npix)
    if verbose:
        pixel_iter = tqdm(pixel_iter, desc="  Pixels", ncols=80)

    for pix_idx in pixel_iter:
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        # Pixel offset from target
        delta_alt = dalt_rad[i_alt]
        delta_az = daz_rad[i_az]

        # Accumulator for this pixel (sum over time, freq, baseline)
        acc = 0.0 + 0.0j

        # Loop over time steps
        for t in range(n_time):
            # Target direction (where data is fringe-stopped)
            alt_target = target_alt_rad[t]
            az_target = target_az_rad[t]
            sE_target, sN_target, sU_target = altaz_to_enu(alt_target, az_target)

            # Pixel direction in Alt-Az (target + offset)
            alt_pix = alt_target + delta_alt
            az_pix = az_target + delta_az
            sE_pix, sN_pix, sU_pix = altaz_to_enu(alt_pix, az_pix)

            # Differential direction: pixel - target
            dsE = sE_pix - sE_target
            dsN = sN_pix - sN_target
            dsU = sU_pix - sU_target

            # Differential geometric delay: Δτ = (b · Δs) / c
            # This is the EXTRA delay needed to steer from target to pixel
            b_dot_ds = (baselines_expanded[:, 0] * dsE +
                        baselines_expanded[:, 1] * dsN +
                        baselines_expanded[:, 2] * dsU)

            delta_tau = b_dot_ds / C_LIGHT  # seconds

            # Differential phase: Δφ = 2π × f × Δτ
            # Shape: (n_freq,) x (n_baseline_eff,) -> (n_freq, n_baseline_eff)
            delta_phase = 2 * np.pi * freq_hz[:, None] * delta_tau[None, :]

            # Steering phasor: exp(sign * 1j * Δφ)
            # At delta=0, Δφ=0, so phasor=1 (no change)
            phasor = np.exp(fs_sign * 1j * delta_phase)  # (n_freq, n_baseline_eff)

            # Apply differential steering to visibility
            vis_steered = vis_expanded[t, :, :] * phasor

            # Accumulate
            acc += np.nansum(vis_steered)

        # Pixel value: REAL PART of coherent mean
        image[i_alt, i_az] = np.real(acc) / (n_time * n_freq * n_baseline_eff)

    if verbose:
        print(f"  Image range: {image.min():.3e} to {image.max():.3e}")

    return image, daz_deg, dalt_deg


def make_altaz_image_real_fast(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    target_alt_rad: np.ndarray,
    target_az_rad: np.ndarray,
    ang_max_deg: float = 15.0,
    npix: int = 101,
    fs_sign: int = -1,
    include_conjugates: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Faster Alt-Az beamformer using REAL PART and vectorized time averaging.

    Same interface as make_altaz_image_real but optimized for speed.
    Averages over time first, then loops over pixels.

    This version is faster but less accurate for long observations where
    the target moves significantly across the sky.

    Uses DIFFERENTIAL steering: at delta=0, no phase is applied since
    the data is already fringe-stopped toward the target.
    """
    n_time, n_freq, n_baseline = vis.shape

    # Expand with conjugate baselines if requested
    if include_conjugates:
        vis_expanded = np.concatenate([vis, np.conj(vis)], axis=2)
        baselines_expanded = np.concatenate([baselines_enu, -baselines_enu], axis=0)
    else:
        vis_expanded = vis
        baselines_expanded = baselines_enu

    n_baseline_eff = baselines_expanded.shape[0]

    # Create pixel grid
    ang_max_rad = np.deg2rad(ang_max_deg)
    dalt_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    daz_rad = np.linspace(-ang_max_rad, ang_max_rad, npix)
    dalt_deg = np.rad2deg(dalt_rad)
    daz_deg = np.rad2deg(daz_rad)

    # Initialize image
    image = np.zeros((npix, npix), dtype=np.float64)

    # Wavenumber: k = 2π × f / c
    k = 2 * np.pi * freq_hz / C_LIGHT

    if verbose:
        print(f"Generating {npix}×{npix} beamformer image (real, fast mode)...")
        print(f"  Time samples: {n_time}")
        print(f"  Frequencies: {n_freq}")
        print(f"  Baselines: {n_baseline} (×2 with conjugates = {n_baseline_eff})")

    # Pre-compute mean target direction (where data is fringe-stopped)
    mean_alt = np.mean(target_alt_rad)
    mean_az = np.mean(target_az_rad)
    sE_target, sN_target, sU_target = altaz_to_enu(mean_alt, mean_az)

    # Time-average the visibility (loses some accuracy for long observations)
    vis_mean = np.nanmean(vis_expanded, axis=0)  # (n_freq, n_baseline_eff)

    # Loop over pixels
    pixel_iter = range(npix * npix)
    if verbose:
        pixel_iter = tqdm(pixel_iter, desc="  Pixels", ncols=80)

    for pix_idx in pixel_iter:
        i_alt = pix_idx // npix
        i_az = pix_idx % npix

        # Pixel direction using mean target position
        alt_pix = mean_alt + dalt_rad[i_alt]
        az_pix = mean_az + daz_rad[i_az]

        # Convert to ENU unit vector
        sE_pix, sN_pix, sU_pix = altaz_to_enu(alt_pix, az_pix)

        # Differential direction: pixel - target
        dsE = sE_pix - sE_target
        dsN = sN_pix - sN_target
        dsU = sU_pix - sU_target

        # Differential dot product: b · Δs for all baselines
        b_dot_ds = (baselines_expanded[:, 0] * dsE +
                    baselines_expanded[:, 1] * dsN +
                    baselines_expanded[:, 2] * dsU)

        # Differential phase: (n_freq, n_baseline_eff)
        # At delta=0, dsE=dsN=dsU=0, so phase=0 and phasor=1
        delta_phase = k[:, None] * b_dot_ds[None, :]
        phasor = np.exp(fs_sign * 1j * delta_phase)

        # Sum over frequencies and baselines
        acc = np.nansum(vis_mean * phasor)

        # Real part of the coherent mean. Time is already averaged into
        # vis_mean; divide by freq and baseline counts so the scale
        # matches make_altaz_image_real (a unit point source peaks at 1.0).
        image[i_alt, i_az] = np.real(acc) / (n_freq * n_baseline_eff)

    if verbose:
        print(f"  Image range: {image.min():.3e} to {image.max():.3e}")

    return image, daz_deg, dalt_deg


def compute_beam_response(
    baselines_enu: np.ndarray,
    freq_hz: np.ndarray,
    alt_rad: float,
    az_rad: float,
    fs_sign: int = -1,
) -> complex:
    """
    Compute single-point beam response for given direction.

    Args:
        baselines_enu: Baseline vectors, shape (n_baseline, 3)
        freq_hz: Frequency array in Hz
        alt_rad: Altitude in radians
        az_rad: Azimuth in radians
        fs_sign: Beamformer phase sign

    Returns:
        Complex beam response (before absolute value)
    """
    sE, sN, sU = altaz_to_enu(alt_rad, az_rad)

    # Dot product for all baselines
    b_dot_s = (baselines_enu[:, 0] * sE +
               baselines_enu[:, 1] * sN +
               baselines_enu[:, 2] * sU)

    # Wavenumber
    k = 2 * np.pi * freq_hz / C_LIGHT

    # Phase: (n_freq, n_baseline)
    phase = k[:, None] * b_dot_s[None, :]
    phasor = np.exp(fs_sign * 1j * phase)

    # Sum (would multiply by visibility in actual beamformer)
    return np.sum(phasor)
