"""
CASM Visibility Format Configurations.

Two formats are supported based on when the data was taken:
- Pre-Jan 27 2026: 64 inputs (32 antennas x 2 pols), 34.36s integrations
- Post-Jan 27 2026: 128 inputs (64 antennas x 2 pols), 137.44s integrations
"""

from dataclasses import dataclass, field

from casm_io.site import site_path


@dataclass(frozen=True)
class VisibilityFormat:
    """Configuration for a visibility data format."""

    name: str
    nsig: int  # Number of signal inputs
    dt_raw_s: float  # Integration time (seconds)
    ntime_per_file: int  # Integrations per .dat file
    nchan: int  # Number of frequency channels
    chan_bw_mhz: float  # Channel bandwidth (MHz)
    freq_end_voltage_mhz: float  # Highest frequency channel (MHz)
    base_path: str | None = field(default=None, repr=False, compare=False)

    def __getattribute__(self, name):
        # Importing the format constants must work without a site configuration.
        value = super().__getattribute__(name)
        if name == "base_path" and value is None:
            key = "legacy_vis_dir" if self.name == "pre_jan27" else "vis_dir"
            return str(site_path(key))
        return value

    @property
    def n_baselines(self) -> int:
        """Number of baselines including autos: nsig*(nsig+1)/2."""
        return self.nsig * (self.nsig + 1) // 2

    @property
    def file_duration_s(self) -> float:
        """Duration of one .dat file in seconds."""
        return self.ntime_per_file * self.dt_raw_s


PRE_JAN27 = VisibilityFormat(
    name="pre_jan27",
    nsig=64,
    dt_raw_s=34.359738368,
    ntime_per_file=32,
    nchan=3072,
    chan_bw_mhz=0.03051757812,  # 31.25/1024 MHz
    freq_end_voltage_mhz=468.75,
)

POST_JAN27 = VisibilityFormat(
    name="post_jan27",
    nsig=128,
    dt_raw_s=137.438953472,
    ntime_per_file=32,
    nchan=3072,
    chan_bw_mhz=0.03051757812,  # 31.25/1024 MHz
    freq_end_voltage_mhz=468.75,
)


def detect_format(path: str) -> VisibilityFormat:
    """
    Auto-detect format from directory path.

    Args:
        path: Directory path containing visibility files

    Returns:
        VisibilityFormat for the detected format
    """
    if "visibilities_64ant" in path:
        return POST_JAN27
    return PRE_JAN27
