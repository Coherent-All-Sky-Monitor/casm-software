"""
Imaging module for CASM phased sum imaging.

Provides Alt-Az beamformer and related analysis tools.
"""

from .beamformer import (
    make_altaz_image,
    make_lm_image,
    make_altaz_image_fast,
    make_altaz_image_real,
    make_altaz_image_real_fast,
    compute_beam_response,
)

from .plotting import (
    plot_beamformer_image,
    plot_beamformer_image_real,
    plot_beamformer_comparison,
    plot_beamformer_with_snr,
    plot_source_track,
)

from .snr import (
    compute_image_snr,
    theoretical_snr,
    compare_snr,
)

from .pipeline import make_phased_sum_image, image_around_source

from .psf import simulate_psf_image, psf_for_result

from .calvis import BaselineSet, condition
from .allsky import (
    make_allsky_image,
    allsky_snapshots,
    render_allsky_movie,
    plot_allsky_frame,
    allsky_norm,
    altaz_to_lm,
)

__all__ = [
    # Beamformer
    "make_altaz_image",
    "make_lm_image",
    "make_altaz_image_fast",
    "make_altaz_image_real",
    "make_altaz_image_real_fast",
    "compute_beam_response",
    # Plotting
    "plot_beamformer_image",
    "plot_beamformer_image_real",
    "plot_beamformer_comparison",
    "plot_beamformer_with_snr",
    "plot_source_track",
    # SNR
    "compute_image_snr",
    "theoretical_snr",
    "compare_snr",
    # Pipeline
    "make_phased_sum_image",
    "image_around_source",
    # PSF
    "simulate_psf_image",
    "psf_for_result",
    # Calibrated baselines
    "BaselineSet",
    "condition",
    # All-sky
    "make_allsky_image",
    "allsky_snapshots",
    "render_allsky_movie",
    "plot_allsky_frame",
    "allsky_norm",
    "altaz_to_lm",
]
