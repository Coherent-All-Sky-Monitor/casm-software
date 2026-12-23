"""Source catalog for CASM imaging."""

from ..utils.coordinates import get_sun_enu

from .catalog import (
    CASA_J2000,
    TAUA_J2000,
    SOURCE_FLUX_MODELS,
    get_source_skycoord,
    get_source_altaz,
    get_source_altaz_deg,
    get_source_enu,
    get_source_flux,
    check_source_visibility,
)

# Convenience aliases for source ENU functions
SUN = get_sun_enu  # Backward compatible


def CASA(times, location=None):
    """Get Cas A ENU direction."""
    return get_source_enu("casa", times, location)


def TAUA(times, location=None):
    """Get Tau A ENU direction."""
    return get_source_enu("taua", times, location)


__all__ = [
    # Backward compatible
    "SUN",
    "get_sun_enu",
    # Source functions
    "CASA",
    "TAUA",
    "CASA_J2000",
    "TAUA_J2000",
    "SOURCE_FLUX_MODELS",
    "get_source_skycoord",
    "get_source_altaz",
    "get_source_altaz_deg",
    "get_source_enu",
    "get_source_flux",
    "check_source_visibility",
]
