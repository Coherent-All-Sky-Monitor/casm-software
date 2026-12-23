"""
RFI masking for CASM visibility data.

The good frequency band is approximately 430-462 MHz.
Bad frequency ranges are listed below and should be masked out.
"""

from dataclasses import dataclass, field
import numpy as np


# Known bad frequency ranges in MHz
DEFAULT_BAD_FREQ_RANGES_MHZ = [
    (375, 390),   # Low-frequency band edge
    (400, 402),   # Narrow RFI
    (409, 411),   # Narrow RFI
    (416, 425),   # Broad RFI
    (425, 432),   # Broad RFI
    (435, 440),   # Broad RFI
    (436, 438),   # Narrow RFI
    (442, 443),   # Narrow RFI
    (450, 451),   # Narrow RFI
    (451, 452),   # Narrow RFI
    (458, 460),   # Narrow RFI
    (463, 465),   # Above upper cutoff
    (467, 469),   # Above upper cutoff
    (472, 473),   # Narrow RFI
    (476, 482),   # Broad RFI
    (483, 485),   # High frequency RFI
    (487, 500),   # Very high frequency band edge
]


@dataclass
class RFIMask:
    """RFI frequency mask configuration."""

    freq_min_mhz: float = 430.0
    freq_max_mhz: float = 462.0
    bad_ranges_mhz: list[tuple[float, float]] = field(
        default_factory=lambda: list(DEFAULT_BAD_FREQ_RANGES_MHZ)
    )

    def build_mask(self, freq_mhz: np.ndarray) -> np.ndarray:
        """
        Build boolean mask for good frequencies.

        Args:
            freq_mhz: Frequency array in MHz

        Returns:
            Boolean array, True = good frequency
        """
        # Start with band limits
        mask = (freq_mhz >= self.freq_min_mhz) & (freq_mhz <= self.freq_max_mhz)

        # Exclude bad ranges
        for lo, hi in self.bad_ranges_mhz:
            mask &= ~((freq_mhz >= lo) & (freq_mhz <= hi))

        return mask

    def apply(self, vis: np.ndarray, freq_mhz: np.ndarray) -> np.ndarray:
        """
        Apply mask by setting bad frequencies to NaN.

        Args:
            vis: Visibility array with frequency on axis 1
            freq_mhz: Frequency array in MHz

        Returns:
            Visibility array with masked values set to NaN
        """
        mask = self.build_mask(freq_mhz)
        vis_masked = vis.copy()
        # Set bad frequencies to NaN
        vis_masked[:, ~mask, ...] = np.nan + 1j * np.nan
        return vis_masked

    def apply_to_vis(
        self, vis: np.ndarray, freq_mhz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract only good frequency channels.

        Args:
            vis: Visibility array with frequency on axis 1
            freq_mhz: Frequency array in MHz

        Returns:
            Tuple of (masked frequencies, masked visibilities)
        """
        mask = self.build_mask(freq_mhz)
        return freq_mhz[mask], vis[:, mask, ...]

    def get_good_channel_indices(self, freq_mhz: np.ndarray) -> np.ndarray:
        """
        Get indices of good frequency channels.

        Args:
            freq_mhz: Frequency array in MHz

        Returns:
            Array of indices for good channels
        """
        mask = self.build_mask(freq_mhz)
        return np.where(mask)[0]


# Default RFI mask instance
DEFAULT_RFI_MASK = RFIMask()
