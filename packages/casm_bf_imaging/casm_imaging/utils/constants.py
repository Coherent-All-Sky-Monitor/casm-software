"""
Physical constants and observatory configuration.
"""

from dataclasses import dataclass

# Speed of light in m/s
C_LIGHT = 299_792_458.0

# Speed of light in m/ns (for delay calculations)
C_LIGHT_M_PER_NS = C_LIGHT / 1e9


@dataclass(frozen=True)
class ObservatoryLocation:
    """Observatory location configuration."""

    name: str
    lat_deg: float
    lon_deg: float
    elevation_m: float


# OVRO location
OVRO = ObservatoryLocation(
    name="OVRO",
    lat_deg=37.2339,
    lon_deg=-118.2821,
    elevation_m=1222.0,
)
