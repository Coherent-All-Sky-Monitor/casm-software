"""
Fringe-stopping for CASM visibility data.

Fringe-stopping removes the geometric phase introduced by the baseline
geometry and source direction, flattening the phase across frequency
for a point source.

Formula:
    V_fs = V_raw × exp(sign × 1j × 2π × f × (b·s) / c)

Where:
    b = baseline vector (ENU, meters)
    s = source direction unit vector (ENU)
    c = speed of light
    sign = -1 (default) or +1
"""

import numpy as np
from astropy.time import Time

from ..utils.constants import C_LIGHT
from ..utils.coordinates import get_sun_enu, get_earth_location, unix_to_astropy_time


def geometric_delay(
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func=None,
) -> np.ndarray:
    """
    Compute geometric delay for a baseline toward a source.

    Args:
        times: Astropy Time or Unix timestamps
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function that returns (sE, sN, sU) given times
                        Default: get_sun_enu (Sun direction)

    Returns:
        Geometric delay in seconds, shape (n_times,)
    """
    if not isinstance(times, Time):
        times = unix_to_astropy_time(times)

    if source_enu_func is None:
        source_enu_func = get_sun_enu

    sE, sN, sU = source_enu_func(times)
    bE, bN, bU = baseline_enu

    # Geometric delay: τ = (b · s) / c
    tau = (bE * sE + bN * sN + bU * sU) / C_LIGHT
    return tau


def geometric_phase(
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func=None,
) -> np.ndarray:
    """
    Compute geometric phase for fringe-stopping.

    Args:
        freq_hz: Frequency array in Hz, shape (n_freq,)
        times: Astropy Time or Unix timestamps, shape (n_times,)
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function that returns (sE, sN, sU) given times
                        Default: get_sun_enu (Sun direction)

    Returns:
        Geometric phase in radians, shape (n_freq, n_times)
        Convention: phase = 2π × f × τ
    """
    tau = geometric_delay(times, baseline_enu, source_enu_func)
    # Shape: (n_freq, n_times)
    phase = 2 * np.pi * freq_hz[:, None] * tau[None, :]
    return phase


def fringe_stop(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func=None,
    sign: int = -1,
) -> np.ndarray:
    """
    Apply fringe-stopping to visibility data.

    Args:
        vis: Visibility array, shape (n_times, n_freq) or (n_times, n_freq, n_baselines)
        freq_hz: Frequency array in Hz
        times: Astropy Time or Unix timestamps
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function that returns (sE, sN, sU) given times
        sign: Phase sign (-1 or +1). Default -1.

    Returns:
        Fringe-stopped visibility, same shape as input
    """
    phi_geom = geometric_phase(freq_hz, times, baseline_enu, source_enu_func)

    # Apply correction: V_fs = V_raw × exp(sign × 1j × φ)
    phasor = np.exp(sign * 1j * phi_geom)

    if vis.ndim == 2:
        # Shape: (n_times, n_freq)
        return vis * phasor.T
    elif vis.ndim == 3:
        # Shape: (n_times, n_freq, n_baselines)
        return vis * phasor.T[:, :, None]
    else:
        raise ValueError(f"Unexpected vis shape: {vis.shape}")


def fringe_stop_single_baseline(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func=None,
    sign: int = -1,
) -> np.ndarray:
    """
    Apply fringe-stopping to a single baseline.

    Args:
        vis: Visibility array, shape (n_times, n_freq)
        freq_hz: Frequency array in Hz
        times: Astropy Time or Unix timestamps
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function that returns (sE, sN, sU) given times
        sign: Phase sign (-1 or +1). Default -1.

    Returns:
        Fringe-stopped visibility, shape (n_times, n_freq)
    """
    phi_geom = geometric_phase(freq_hz, times, baseline_enu, source_enu_func)
    phasor = np.exp(sign * 1j * phi_geom)
    return vis * phasor.T


def coherence_metric(vis: np.ndarray, freq_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Compute coherence metric over frequency.

    Coherence is high when phases are aligned across frequency.

    Args:
        vis: Visibility array, shape (n_times, n_freq) or (n_times, n_freq, n_baselines)
        freq_mask: Boolean mask for frequencies to include

    Returns:
        Coherence array, shape (n_times,) or (n_times, n_baselines)
    """
    if freq_mask is not None:
        vis = vis[:, freq_mask, ...]

    # Coherence = |mean(exp(i×phase))| over frequency
    unit_phasors = np.exp(1j * np.angle(vis))
    return np.abs(np.nanmean(unit_phasors, axis=1))


def auto_detect_sign(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    times: Time | np.ndarray,
    baseline_enu: np.ndarray,
    source_enu_func=None,
    freq_mask: np.ndarray | None = None,
) -> int:
    """
    Auto-detect optimal fringe-stop sign by comparing coherence.

    Args:
        vis: Visibility array, shape (n_times, n_freq)
        freq_hz: Frequency array in Hz
        times: Astropy Time or Unix timestamps
        baseline_enu: Baseline vector [E, N, U] in meters
        source_enu_func: Function that returns (sE, sN, sU) given times
        freq_mask: Boolean mask for frequencies to include

    Returns:
        Optimal sign (-1 or +1)
    """
    vis_fs_pos = fringe_stop_single_baseline(
        vis, freq_hz, times, baseline_enu, source_enu_func, sign=+1
    )
    vis_fs_neg = fringe_stop_single_baseline(
        vis, freq_hz, times, baseline_enu, source_enu_func, sign=-1
    )

    coh_pos = np.nanmean(coherence_metric(vis_fs_pos, freq_mask))
    coh_neg = np.nanmean(coherence_metric(vis_fs_neg, freq_mask))

    return +1 if coh_pos > coh_neg else -1
