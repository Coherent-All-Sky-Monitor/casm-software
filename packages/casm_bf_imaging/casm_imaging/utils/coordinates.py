"""
Coordinate transformations for CASM visibility analysis.

ENU coordinate system:
    East = +X
    North = +Y
    Up = +Z (perpendicular to local horizon)
"""

import numpy as np
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, get_sun
import astropy.units as u

from .constants import OVRO


def get_earth_location(obs=OVRO) -> EarthLocation:
    """Get astropy EarthLocation for observatory."""
    return EarthLocation(
        lat=obs.lat_deg * u.deg,
        lon=obs.lon_deg * u.deg,
        height=obs.elevation_m * u.m,
    )


def altaz_to_enu(alt_rad: np.ndarray, az_rad: np.ndarray) -> tuple:
    """
    Convert altitude/azimuth to ENU unit vector.

    Args:
        alt_rad: Altitude in radians (angle above horizon)
        az_rad: Azimuth in radians (clockwise from North)

    Returns:
        Tuple of (E, N, U) unit vector components
    """
    sE = np.cos(alt_rad) * np.sin(az_rad)
    sN = np.cos(alt_rad) * np.cos(az_rad)
    sU = np.sin(alt_rad)
    return sE, sN, sU


def get_sun_altaz(times: Time, location: EarthLocation = None) -> tuple:
    """
    Get Sun altitude and azimuth.

    Args:
        times: Astropy Time array
        location: Observatory location (default: OVRO)

    Returns:
        Tuple of (alt_deg, az_deg) arrays
    """
    if location is None:
        location = get_earth_location()

    sun = get_sun(times)
    aa = sun.transform_to(AltAz(obstime=times, location=location, pressure=0 * u.hPa))
    return aa.alt.to_value(u.deg), aa.az.to_value(u.deg)


def get_sun_enu(times: Time, location: EarthLocation = None) -> tuple:
    """
    Get Sun direction as ENU unit vector.

    Args:
        times: Astropy Time array
        location: Observatory location (default: OVRO)

    Returns:
        Tuple of (sE, sN, sU) arrays - unit vector components
    """
    if location is None:
        location = get_earth_location()

    sun = get_sun(times)
    aa = sun.transform_to(AltAz(obstime=times, location=location, pressure=0 * u.hPa))
    alt_rad = aa.alt.to_value(u.rad)
    az_rad = aa.az.to_value(u.rad)
    return altaz_to_enu(alt_rad, az_rad)


def unix_to_astropy_time(unix_times: np.ndarray) -> Time:
    """
    Convert Unix timestamps to Astropy Time.

    Args:
        unix_times: Array of Unix timestamps (seconds since epoch)

    Returns:
        Astropy Time object
    """
    return Time(unix_times, format="unix")
