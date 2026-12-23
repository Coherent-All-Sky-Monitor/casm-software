"""I/O module for CASM visibility data."""

from .formats import VisibilityFormat, PRE_JAN27, POST_JAN27, detect_format
from .mapping import (
    input_index,
    snap_adc_pol,
    format_input,
    format_input_long,
    format_pair,
    parse_input_spec,
)
from .baselines import (
    triu_flat_index,
    triu_to_ij,
    n_baselines,
    build_baseline_plan,
    extract_baselines,
)
from .reader import read_visibilities, discover_files

__all__ = [
    # Formats
    "VisibilityFormat",
    "PRE_JAN27",
    "POST_JAN27",
    "detect_format",
    # Mapping
    "input_index",
    "snap_adc_pol",
    "format_input",
    "format_input_long",
    "format_pair",
    "parse_input_spec",
    # Baselines
    "triu_flat_index",
    "triu_to_ij",
    "n_baselines",
    "build_baseline_plan",
    "extract_baselines",
    # Reader
    "read_visibilities",
    "discover_files",
]
