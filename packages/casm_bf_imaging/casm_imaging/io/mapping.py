"""
Post-Jan 27 2026 SNAP/ADC/pol mapping (128 inputs, 64 antennas x 2 pols).

Structure:
- Pol A (inputs 0-63):
    SNAP 0-4, ADC 0-11  -> 60 inputs
    SNAP 5, ADC 0-3     -> 4 inputs
- Gap: SNAP 5 ADC 4-5 skipped
- Pol B (inputs 64-127):
    SNAP 5, ADC 6-11    -> 6 inputs
    SNAP 6-9, ADC 0-11  -> 48 inputs
    SNAP 10, ADC 0-9    -> 10 inputs

Examples:
    SNAP 2 ADC 3 pol A  -> input 27
    SNAP 5 ADC 0 pol A  -> input 60
    SNAP 5 ADC 3 pol A  -> input 63
    SNAP 5 ADC 6 pol B  -> input 64
    SNAP 6 ADC 0 pol B  -> input 70
    SNAP 10 ADC 9 pol B -> input 127
"""

import numpy as np

NSIG = 128


def _norm_pol(pol) -> str:
    """Normalize polarization to uppercase 'A' or 'B'."""
    if isinstance(pol, str):
        p = pol.strip().upper()
        if p in ("A", "B"):
            return p
    raise ValueError(f"pol must be 'A' or 'B', got {pol!r}")


def input_index(snap: int, adc: int, pol: str = "A") -> int:
    """
    Convert (SNAP, ADC, pol) to raw input index 0-127.

    Args:
        snap: SNAP board number (0-10)
        adc: ADC number (0-11)
        pol: Polarization ('A' or 'B')

    Returns:
        Raw input index (0-127)

    Raises:
        ValueError: If SNAP/ADC/pol combination is invalid
    """
    snap = int(snap)
    adc = int(adc)
    pol = _norm_pol(pol)

    if pol == "A":
        # SNAP 0-4 ADC 0-11 => inputs 0-59
        if 0 <= snap <= 4 and 0 <= adc <= 11:
            return snap * 12 + adc
        # SNAP 5 ADC 0-3 => inputs 60-63
        if snap == 5 and 0 <= adc <= 3:
            return 60 + adc
        raise ValueError(f"Invalid (SNAP{snap}, ADC{adc}, pol A) for post-Jan27 format")

    else:  # pol == "B"
        # SNAP 5 ADC 6-11 => inputs 64-69
        if snap == 5 and 6 <= adc <= 11:
            return 64 + (adc - 6)
        # SNAP 6-9 ADC 0-11 => inputs 70-117
        if 6 <= snap <= 9 and 0 <= adc <= 11:
            return 70 + (snap - 6) * 12 + adc
        # SNAP 10 ADC 0-9 => inputs 118-127
        if snap == 10 and 0 <= adc <= 9:
            return 118 + adc
        raise ValueError(f"Invalid (SNAP{snap}, ADC{adc}, pol B) for post-Jan27 format")


def snap_adc_pol(idx: int) -> tuple[int, int, str]:
    """
    Convert raw input index to (SNAP, ADC, pol).

    Args:
        idx: Raw input index (0-127)

    Returns:
        Tuple of (snap, adc, pol)

    Raises:
        ValueError: If index is out of range
    """
    idx = int(idx)
    if not (0 <= idx <= 127):
        raise ValueError(f"Index must be 0-127, got {idx}")

    if idx <= 63:  # Pol A
        if idx <= 59:
            return idx // 12, idx % 12, "A"
        return 5, idx - 60, "A"

    # Pol B (idx 64-127)
    j = idx - 64
    if j <= 5:
        return 5, 6 + j, "B"
    j -= 6
    if j <= 47:
        return 6 + j // 12, j % 12, "B"
    return 10, j - 48, "B"


def format_input(idx: int) -> str:
    """
    Human-readable label for input index.

    Args:
        idx: Raw input index (0-127)

    Returns:
        String like "S2A3_A" for SNAP2 ADC3 Pol A
    """
    s, a, p = snap_adc_pol(idx)
    return f"S{s}A{a}_{p}"


def format_input_long(idx: int) -> str:
    """
    Full human-readable label for input index.

    Args:
        idx: Raw input index (0-127)

    Returns:
        String like "SNAP2 ADC3 POLA (idx 27)"
    """
    s, a, p = snap_adc_pol(idx)
    return f"SNAP{s} ADC{a} POL{p} (idx {idx})"


def format_pair(ref_idx: int, target_idx: int) -> str:
    """
    Human-readable label for a baseline pair.

    Args:
        ref_idx: Reference input index
        target_idx: Target input index

    Returns:
        String like "S2A3_A->S2A1_A"
    """
    return f"{format_input(ref_idx)}->{format_input(target_idx)}"


def parse_input_spec(spec) -> int:
    """
    Parse flexible input specification to raw input index.

    Args:
        spec: One of:
            - int: raw input index
            - tuple/list of (snap, adc) assuming pol A
            - tuple/list of (snap, adc, pol)
            - dict with keys "snap", "adc", optional "pol"

    Returns:
        Raw input index (0-127)

    Raises:
        ValueError: If spec format is unrecognized or values are invalid
    """
    if isinstance(spec, (int, np.integer)):
        idx = int(spec)
        if not (0 <= idx < NSIG):
            raise ValueError(f"Index must be 0-127, got {idx}")
        return idx
    if isinstance(spec, (tuple, list)):
        if len(spec) == 2:
            return input_index(spec[0], spec[1], "A")
        elif len(spec) == 3:
            return input_index(spec[0], spec[1], spec[2])
    if isinstance(spec, dict):
        pol = spec.get("pol", "A")
        return input_index(spec["snap"], spec["adc"], pol)
    raise ValueError(f"Invalid input spec: {spec}")
