"""
Delay calibration for CASM visibility data.

Fits linear phase vs frequency to extract cable delays.

Model: φ(f) = 2π × f × τ + φ₀

Where:
    τ = cable delay (seconds)
    φ₀ = constant phase offset (radians)
"""

import numpy as np


def fit_delay_phase(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    freq_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Fit delay and phase offset from visibility data.

    Args:
        vis: Complex visibility, shape (n_freq,) - time-averaged
        freq_hz: Frequency array in Hz
        freq_mask: Boolean mask for good frequencies

    Returns:
        Tuple of (delay_s, phase_offset_rad)
    """
    if freq_mask is not None:
        freq_hz = freq_hz[freq_mask]
        vis = vis[freq_mask]

    # Get phase and unwrap
    phase = np.angle(vis)
    phase_unwrapped = np.unwrap(phase)

    # Linear fit: phase = 2π × f × τ + φ₀
    # Rewrite as: phase = a × f + b where a = 2π × τ
    coeffs = np.polyfit(freq_hz, phase_unwrapped, 1)
    a, b = coeffs

    delay_s = a / (2 * np.pi)
    phase_offset_rad = b

    return delay_s, phase_offset_rad


def apply_delay_correction(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    delay_s: float,
    phase_offset_rad: float = 0.0,
    apply_phase_offset: bool = True,
) -> np.ndarray:
    """
    Apply delay and phase offset correction to visibility data.

    Args:
        vis: Visibility array, shape (n_times, n_freq) or (n_times, n_freq, n_baselines)
        freq_hz: Frequency array in Hz
        delay_s: Delay to remove in seconds
        phase_offset_rad: Constant phase offset to remove in radians (default: 0)
        apply_phase_offset: If True, apply phase offset correction. If False, only apply
                           delay correction (default: True)

    Returns:
        Calibrated visibility with delay (and optionally phase offset) removed
    """
    # Correction: V_cal = V × exp(-1j × (2π × f × τ + φ₀))
    if apply_phase_offset:
        phase_correction = 2 * np.pi * freq_hz * delay_s + phase_offset_rad
    else:
        phase_correction = 2 * np.pi * freq_hz * delay_s
    phasor = np.exp(-1j * phase_correction)

    if vis.ndim == 2:
        return vis * phasor[None, :]
    elif vis.ndim == 3:
        return vis * phasor[None, :, None]
    else:
        raise ValueError(f"Unexpected vis shape: {vis.shape}")


def compute_per_freq_phasor(
    vis_fs: np.ndarray,
    time_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute per-frequency calibration phasor from fringe-stopped visibilities.

    This captures ALL frequency-dependent phase structure (cable delay,
    constant offset, bandpass phase, non-linear effects) in a single
    non-parametric phasor.

    Args:
        vis_fs: Fringe-stopped visibility, shape (n_time, n_freq)
        time_mask: Optional boolean mask to select averaging window.
                   If None, uses all time samples.

    Returns:
        Complex phasor array, shape (n_freq,).
        Apply as: V_cal = V_fs * phasor[None, :]
    """
    if time_mask is not None:
        vis_window = vis_fs[time_mask]
    else:
        vis_window = vis_fs

    vis_avg = np.nanmean(vis_window, axis=0)  # (n_freq,)
    phasor = np.exp(-1j * np.angle(vis_avg))
    return phasor


def apply_per_freq_phasor(
    vis: np.ndarray,
    phasor: np.ndarray,
) -> np.ndarray:
    """
    Apply per-frequency calibration phasor to visibility data.

    Args:
        vis: Visibility array, shape (n_time, n_freq) or (n_time, n_freq, n_bl)
        phasor: Per-frequency phasor, shape (n_freq,)

    Returns:
        Calibrated visibility, same shape as input
    """
    if vis.ndim == 2:
        return vis * phasor[None, :]
    elif vis.ndim == 3:
        return vis * phasor[None, :, None]
    else:
        raise ValueError(f"Unexpected vis shape: {vis.shape}")
