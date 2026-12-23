"""
Celestial source catalog for CASM imaging.

Provides Alt-Az and ENU direction calculations for:
- Sun (dynamic position)
- Cas A (Cassiopeia A)
- Tau A (Taurus A / Crab Nebula)
"""

import numpy as np
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun
from astropy.time import Time
import astropy.units as u

from ..utils.constants import OVRO
from ..utils.coordinates import get_earth_location, altaz_to_enu

# J2000 coordinates for fixed sources
CASA_J2000 = SkyCoord("23h23m24s", "+58d48m54s", frame="icrs")  # Cassiopeia A
TAUA_J2000 = SkyCoord("05h34m31.94s", "+22d00m52.2s", frame="icrs")  # Taurus A (Crab)

# Source flux models (Jy at reference frequency, spectral index)
SOURCE_FLUX_MODELS = {
    "sun": {"flux_jy": 100000, "freq_mhz": 400, "spectral_index": 2.0},
    "casa": {"flux_jy": 2720, "freq_mhz": 400, "spectral_index": -0.77},
    "taua": {"flux_jy": 1040, "freq_mhz": 400, "spectral_index": -0.27},
}


def get_source_skycoord(source_name: str, times: Time) -> SkyCoord:
    """
    Get SkyCoord for a source at given times.

    Args:
        source_name: "sun", "casa", or "taua"
        times: Astropy Time array

    Returns:
        SkyCoord object
    """
    source_name = source_name.lower()

    if source_name == "sun":
        return get_sun(times)
    elif source_name == "casa":
        return CASA_J2000
    elif source_name == "taua":
        return TAUA_J2000
    else:
        raise ValueError(f"Unknown source: {source_name}. Use 'sun', 'casa', or 'taua'")


def get_source_altaz(
    source_name: str,
    times: Time,
    location: EarthLocation = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get altitude and azimuth for a source at given times.

    Args:
        source_name: "sun", "casa", or "taua"
        times: Astropy Time array
        location: Observatory location (default: OVRO)

    Returns:
        Tuple of (alt_rad, az_rad) arrays
    """
    if location is None:
        location = get_earth_location()

    source = get_source_skycoord(source_name, times)
    aa_frame = AltAz(obstime=times, location=location, pressure=0 * u.hPa)
    aa = source.transform_to(aa_frame)

    alt_rad = aa.alt.to_value(u.rad)
    az_rad = aa.az.to_value(u.rad)

    return alt_rad, az_rad


def get_source_altaz_deg(
    source_name: str,
    times: Time,
    location: EarthLocation = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get altitude and azimuth for a source in degrees.

    Args:
        source_name: "sun", "casa", or "taua"
        times: Astropy Time array
        location: Observatory location (default: OVRO)

    Returns:
        Tuple of (alt_deg, az_deg) arrays
    """
    if location is None:
        location = get_earth_location()

    source = get_source_skycoord(source_name, times)
    aa_frame = AltAz(obstime=times, location=location, pressure=0 * u.hPa)
    aa = source.transform_to(aa_frame)

    return aa.alt.to_value(u.deg), aa.az.to_value(u.deg)


def get_source_enu(
    source_name: str,
    times: Time,
    location: EarthLocation = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get ENU unit vector toward source at given times.

    Args:
        source_name: "sun", "casa", or "taua"
        times: Astropy Time array
        location: Observatory location (default: OVRO)

    Returns:
        Tuple of (sE, sN, sU) unit vector component arrays
    """
    alt_rad, az_rad = get_source_altaz(source_name, times, location)
    return altaz_to_enu(alt_rad, az_rad)


def get_source_flux(
    source_name: str,
    freq_mhz: float,
) -> float:
    """
    Get expected source flux at a given frequency.

    Uses power-law model: S(f) = S_ref × (f / f_ref)^α

    Args:
        source_name: "sun", "casa", or "taua"
        freq_mhz: Frequency in MHz

    Returns:
        Flux in Jy
    """
    source_name = source_name.lower()
    if source_name not in SOURCE_FLUX_MODELS:
        raise ValueError(f"Unknown source: {source_name}")

    model = SOURCE_FLUX_MODELS[source_name]
    flux_ref = model["flux_jy"]
    freq_ref = model["freq_mhz"]
    alpha = model["spectral_index"]

    return flux_ref * (freq_mhz / freq_ref) ** alpha


def check_source_visibility(
    source_name: str,
    times: Time,
    min_altitude_deg: float = 10.0,
    location: EarthLocation = None,
) -> dict:
    """
    Check if a source is visible during the given time range.

    Args:
        source_name: "sun", "casa", or "taua"
        times: Astropy Time array
        min_altitude_deg: Minimum altitude for visibility
        location: Observatory location (default: OVRO)

    Returns:
        dict with:
            - visible: Boolean array per time step
            - alt_deg: Altitude array
            - az_deg: Azimuth array
            - fraction_visible: Fraction of time source is visible
            - max_altitude_deg: Maximum altitude during period
    """
    alt_deg, az_deg = get_source_altaz_deg(source_name, times, location)

    visible = alt_deg >= min_altitude_deg
    fraction_visible = np.mean(visible)
    max_alt = np.max(alt_deg)

    return {
        "visible": visible,
        "alt_deg": alt_deg,
        "az_deg": az_deg,
        "fraction_visible": fraction_visible,
        "max_altitude_deg": max_alt,
        "min_altitude_deg": np.min(alt_deg),
    }


# Convenience function for backward compatibility with existing code
def get_sun_enu_from_times(times: Time, location: EarthLocation = None):
    """Wrapper for Sun ENU direction (backward compatible)."""
    return get_source_enu("sun", times, location)
