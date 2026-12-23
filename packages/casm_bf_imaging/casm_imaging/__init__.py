"""
CASM Imaging Package

A reusable Python package for CASM visibility analysis, fringe-stopping,
delay calibration, and phased sum imaging.
"""

# I/O
from .io import (
    VisibilityFormat,
    PRE_JAN27,
    POST_JAN27,
    detect_format,
    input_index,
    snap_adc_pol,
    format_input,
    format_pair,
    parse_input_spec,
    read_visibilities,
)

# Calibration
from .calibration import (
    load_antenna_layout,
    AntennaLayout,
    DEFAULT_RFI_MASK,
    RFIMask,
    geometric_phase,
    fringe_stop,
    fringe_stop_single_baseline,
    coherence_metric,
    auto_detect_sign,
    fit_delay_phase,
    apply_delay_correction,
    compute_per_freq_phasor,
    apply_per_freq_phasor,
)

# Sources
from .sources import SUN

# Utils
from .utils import C_LIGHT, OVRO, get_sun_enu, get_sun_altaz

# Diagnostics (main entry points)
# NOTE: casm_imaging.diagnostics module does not exist; the prior export
# was broken. BaselineDiagnostics lives inline in
# voltage_vs_visibility_comparison.py at the repo root. Extracting it
# into a real module is a separate cleanup task tracked in the plan.
# Removed the broken import here so that ``import casm_imaging`` works.

# Imaging (main entry points)
from .imaging import (
    make_phased_sum_image,
    image_around_source,
    make_altaz_image,
    make_altaz_image_real,
    make_altaz_image_real_fast,
    compute_image_snr,
    simulate_psf_image,
    psf_for_result,
    plot_beamformer_image_real,
    plot_beamformer_comparison,
)

# Sources (extended)
from .sources import (
    CASA,
    TAUA,
    get_source_altaz,
    get_source_enu,
    get_source_flux,
    check_source_visibility,
)

__version__ = "1.0.0"

__all__ = [
    # I/O
    "VisibilityFormat",
    "PRE_JAN27",
    "POST_JAN27",
    "detect_format",
    "input_index",
    "snap_adc_pol",
    "format_input",
    "format_pair",
    "parse_input_spec",
    "read_visibilities",
    # Calibration
    "load_antenna_layout",
    "AntennaLayout",
    "DEFAULT_RFI_MASK",
    "RFIMask",
    "geometric_phase",
    "fringe_stop",
    "fringe_stop_single_baseline",
    "coherence_metric",
    "auto_detect_sign",
    "fit_delay_phase",
    "apply_delay_correction",
    "compute_per_freq_phasor",
    "apply_per_freq_phasor",
    # Sources
    "SUN",
    # Utils
    "C_LIGHT",
    "OVRO",
    "get_sun_enu",
    "get_sun_altaz",
    # Diagnostics
    # "generate_all_diagnostics", "generate_baseline_diagnostics",
    # "BaselineDiagnostics" (pending diagnostics module extraction).
    # Imaging
    "make_phased_sum_image",
    "image_around_source",
    "make_altaz_image",
    "make_altaz_image_real",
    "make_altaz_image_real_fast",
    "compute_image_snr",
    "simulate_psf_image",
    "psf_for_result",
    "plot_beamformer_image_real",
    "plot_beamformer_comparison",
    # Sources (extended)
    "CASA",
    "TAUA",
    "get_source_altaz",
    "get_source_enu",
    "get_source_flux",
    "check_source_visibility",
]
