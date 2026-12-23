"""
SNR computation for CASM beamformer images.

Provides measured SNR from images and theoretical SNR from radiometer equation.
"""

import numpy as np

from ..sources.catalog import get_source_flux


def compute_image_snr(
    image: np.ndarray,
    daz_deg: np.ndarray,
    dalt_deg: np.ndarray,
    inner_radius_deg: float = 10.0,
    outer_radius_deg: float = 14.0,
) -> dict:
    """
    Compute SNR from beamformer image.

    The peak is measured in the central region (within inner_radius).
    Background statistics are computed from an annulus between inner and outer radius.

    Args:
        image: Beamformer image, shape (npix_alt, npix_az)
        daz_deg: Azimuth offset axis in degrees
        dalt_deg: Altitude offset axis in degrees
        inner_radius_deg: Inner radius for peak search region
        outer_radius_deg: Outer radius for background annulus

    Returns:
        dict with:
            - peak: Maximum value in central region
            - peak_location: (daz, dalt) of peak in degrees
            - background_mean: Median of annulus region
            - background_std: Standard deviation of annulus region
            - snr: (peak - background_mean) / background_std
            - inner_radius_deg, outer_radius_deg: Used radii
    """
    # Create meshgrid of coordinates
    az_grid, alt_grid = np.meshgrid(daz_deg, dalt_deg)
    radius_grid = np.sqrt(az_grid**2 + alt_grid**2)

    # Central region mask
    central_mask = radius_grid <= inner_radius_deg

    # Annulus mask
    annulus_mask = (radius_grid >= inner_radius_deg) & (radius_grid <= outer_radius_deg)

    # Peak in central region
    central_values = image[central_mask]
    peak = np.max(central_values)

    # Find peak location
    peak_idx = np.unravel_index(np.argmax(image * central_mask), image.shape)
    peak_alt = dalt_deg[peak_idx[0]]
    peak_az = daz_deg[peak_idx[1]]

    # Background statistics from annulus
    bg_values = image[annulus_mask]
    bg_mean = np.median(bg_values)  # Use median for robustness
    bg_std = np.std(bg_values)

    # SNR
    if bg_std > 0:
        snr = (peak - bg_mean) / bg_std
    else:
        snr = np.inf if peak > bg_mean else 0.0

    return {
        "peak": peak,
        "peak_location": (peak_az, peak_alt),
        "background_mean": bg_mean,
        "background_std": bg_std,
        "snr": snr,
        "inner_radius_deg": inner_radius_deg,
        "outer_radius_deg": outer_radius_deg,
    }


def theoretical_snr(
    source_name: str,
    freq_mhz: float,
    n_baselines: int,
    bandwidth_mhz: float,
    integration_s: float,
    t_sys_k: float = 400.0,
    a_eff_m2: float = 1.5,
    efficiency: float = 0.7,
) -> dict:
    """
    Compute theoretical SNR using radiometer equation.

    SEFD = 2 × k × T_sys / (A_eff × η)
    σ = SEFD / √(2 × n_baselines × BW × t_int)
    SNR = S_source / σ

    Args:
        source_name: "sun", "casa", or "taua"
        freq_mhz: Center frequency in MHz
        n_baselines: Number of baselines
        bandwidth_mhz: Bandwidth in MHz
        integration_s: Integration time in seconds
        t_sys_k: System temperature in Kelvin
        a_eff_m2: Effective area per antenna in m²
        efficiency: Aperture efficiency

    Returns:
        dict with:
            - sefd_jy: System Equivalent Flux Density
            - noise_jy: Expected RMS noise in Jy
            - source_flux_jy: Expected source flux
            - snr_theoretical: Expected SNR
    """
    # Constants
    k_boltzmann = 1.380649e-23  # J/K

    # SEFD calculation
    # SEFD = 2 × k × T_sys / A_eff (in W/Hz)
    # Convert to Jy: 1 Jy = 1e-26 W/m²/Hz
    sefd_w_m2_hz = 2 * k_boltzmann * t_sys_k / (a_eff_m2 * efficiency)
    sefd_jy = sefd_w_m2_hz / 1e-26

    # RMS noise
    # σ = SEFD / √(2 × n_baselines × BW × t_int)
    # Factor of 2 for conjugate baselines
    bandwidth_hz = bandwidth_mhz * 1e6
    noise_jy = sefd_jy / np.sqrt(2 * n_baselines * bandwidth_hz * integration_s)

    # Source flux
    source_flux_jy = get_source_flux(source_name, freq_mhz)

    # Theoretical SNR
    snr_theoretical = source_flux_jy / noise_jy

    return {
        "sefd_jy": sefd_jy,
        "noise_jy": noise_jy,
        "source_flux_jy": source_flux_jy,
        "snr_theoretical": snr_theoretical,
        "t_sys_k": t_sys_k,
        "a_eff_m2": a_eff_m2,
        "efficiency": efficiency,
        "bandwidth_mhz": bandwidth_mhz,
        "integration_s": integration_s,
        "n_baselines": n_baselines,
    }


def compare_snr(
    measured_snr: float,
    theoretical_info: dict,
) -> dict:
    """
    Compare measured and theoretical SNR.

    Args:
        measured_snr: Measured SNR from image
        theoretical_info: Dict from theoretical_snr()

    Returns:
        dict with comparison metrics
    """
    snr_theo = theoretical_info["snr_theoretical"]

    # Efficiency: ratio of measured to theoretical
    efficiency_ratio = measured_snr / snr_theo if snr_theo > 0 else 0.0

    return {
        "measured_snr": measured_snr,
        "theoretical_snr": snr_theo,
        "efficiency_ratio": efficiency_ratio,
        "efficiency_percent": efficiency_ratio * 100,
        "theoretical_info": theoretical_info,
    }
