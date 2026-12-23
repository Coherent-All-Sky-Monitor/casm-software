"""Calibration module for CASM imaging."""

from .antenna_layout import (
    load_antenna_layout,
    AntennaLayout,
    AntennaInfo,
    export_layout,
    update_layout_x_positions,
)
from .rfi_mask import RFIMask, DEFAULT_RFI_MASK, DEFAULT_BAD_FREQ_RANGES_MHZ
from .fringe_stop import (
    geometric_delay,
    geometric_phase,
    fringe_stop,
    fringe_stop_single_baseline,
    coherence_metric,
    auto_detect_sign,
)
from .delay_fit import (
    fit_delay_phase,
    apply_delay_correction,
    compute_per_freq_phasor,
    apply_per_freq_phasor,
)
from .position_fit import (
    PositionFitResult,
    metric_circvar,
    metric_stdev,
    fit_parabola_uncertainty,
    auto_select_time_window,
    fit_x_position,
    fit_x_positions_all_baselines,
)

__all__ = [
    # Antenna layout
    "load_antenna_layout",
    "AntennaLayout",
    "AntennaInfo",
    "export_layout",
    "update_layout_x_positions",
    # RFI mask
    "RFIMask",
    "DEFAULT_RFI_MASK",
    "DEFAULT_BAD_FREQ_RANGES_MHZ",
    # Fringe-stopping
    "geometric_delay",
    "geometric_phase",
    "fringe_stop",
    "fringe_stop_single_baseline",
    "coherence_metric",
    "auto_detect_sign",
    # Delay calibration
    "fit_delay_phase",
    "apply_delay_correction",
    "compute_per_freq_phasor",
    "apply_per_freq_phasor",
    # Position fitting
    "PositionFitResult",
    "metric_circvar",
    "metric_stdev",
    "fit_parabola_uncertainty",
    "auto_select_time_window",
    "fit_x_position",
    "fit_x_positions_all_baselines",
]
