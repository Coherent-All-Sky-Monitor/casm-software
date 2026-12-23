"""
Antenna layout loading and management.

The imaging layout CSV contains these columns.
- antenna: Antenna ID (0-12)
- x, y, z: Position in ENU meters
- snap, adc: Hardware address
- feng_idx: Input index for Pol A (maps directly to visibility)
- functional: 0=offline, 1=online
"""

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Any

from ..io.mapping import format_input


@dataclass
class AntennaInfo:
    """Information about a single antenna."""

    antenna_id: int
    x: float
    y: float
    z: float
    snap: int
    adc: int
    feng_idx: int
    functional: int
    row: str
    col: str

    @property
    def position_enu(self) -> np.ndarray:
        """Return position as ENU array [E, N, U]."""
        return np.array([self.x, self.y, self.z])

    @property
    def label(self) -> str:
        """Short label for this antenna."""
        return format_input(self.feng_idx)


@dataclass
class AntennaLayout:
    """Collection of antennas with positions and hardware mapping."""

    antennas: list[AntennaInfo]

    def __len__(self) -> int:
        return len(self.antennas)

    def __iter__(self):
        return iter(self.antennas)

    def __getitem__(self, idx) -> AntennaInfo:
        return self.antennas[idx]

    @property
    def feng_indices(self) -> np.ndarray:
        """Array of feng_idx values for all antennas."""
        return np.array([a.feng_idx for a in self.antennas], dtype=np.int64)

    @property
    def positions(self) -> np.ndarray:
        """Array of positions, shape (n_ant, 3) in ENU."""
        return np.array([[a.x, a.y, a.z] for a in self.antennas], dtype=np.float64)

    @property
    def snap_adc_pairs(self) -> list[tuple[int, int]]:
        """List of (snap, adc) pairs for all antennas."""
        return [(a.snap, a.adc) for a in self.antennas]

    def get_antenna_by_feng_idx(self, feng_idx: int) -> AntennaInfo | None:
        """Find antenna by feng_idx."""
        for a in self.antennas:
            if a.feng_idx == feng_idx:
                return a
        return None

    def get_antenna_by_snap_adc(self, snap: int, adc: int) -> AntennaInfo | None:
        """Find antenna by SNAP/ADC pair."""
        for a in self.antennas:
            if a.snap == snap and a.adc == adc:
                return a
        return None

    def get_baselines(self, ref_feng_idx: int) -> list[dict]:
        """
        Get baseline information for all antennas relative to a reference.

        Args:
            ref_feng_idx: Reference antenna feng_idx

        Returns:
            List of dicts with keys:
                - ref_feng_idx: Reference input index
                - target_feng_idx: Target input index
                - baseline_enu: Baseline vector (target - ref) in ENU meters
                - label: Human-readable baseline label
        """
        ref_ant = self.get_antenna_by_feng_idx(ref_feng_idx)
        if ref_ant is None:
            raise ValueError(f"Reference feng_idx {ref_feng_idx} not found in layout")

        baselines = []
        for ant in self.antennas:
            if ant.feng_idx == ref_feng_idx:
                continue
            baseline_enu = ant.position_enu - ref_ant.position_enu
            baselines.append({
                "ref_feng_idx": ref_feng_idx,
                "target_feng_idx": ant.feng_idx,
                "baseline_enu": baseline_enu,
                "label": f"{format_input(ref_feng_idx)}->{format_input(ant.feng_idx)}",
                "target_position": ant.position_enu,
                "ref_position": ref_ant.position_enu,
            })
        return baselines

    def get_target_feng_indices(self, ref_feng_idx: int) -> list[int]:
        """Get list of target feng_idx values excluding reference."""
        return [a.feng_idx for a in self.antennas if a.feng_idx != ref_feng_idx]


def load_antenna_layout(
    csv_path: str | Path,
    include: list[tuple[int, int]] | None = None,
    exclude: list[tuple[int, int]] | None = None,
    functional_only: bool = False,
) -> AntennaLayout:
    """
    Load antenna layout from CSV file.

    Args:
        csv_path: Path to antenna layout CSV file
        include: If provided, only include these (snap, adc) pairs
        exclude: If provided, exclude these (snap, adc) pairs
        functional_only: If True, only include antennas with functional=1

    Returns:
        AntennaLayout object

    Raises:
        ValueError: If include and exclude both specified
        FileNotFoundError: If CSV file not found
    """
    if include is not None and exclude is not None:
        raise ValueError("Cannot specify both include and exclude")

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Antenna layout file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Required columns
    required = ["antenna", "x", "y", "z", "snap", "adc", "feng_idx"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    antennas = []
    for _, row in df.iterrows():
        snap = int(row["snap"])
        adc = int(row["adc"])

        # Apply include filter
        if include is not None:
            if (snap, adc) not in include:
                continue

        # Apply exclude filter
        if exclude is not None:
            if (snap, adc) in exclude:
                continue

        # Apply functional filter
        functional = int(row.get("functional", 1))
        if functional_only and functional == 0:
            continue

        ant = AntennaInfo(
            antenna_id=int(row["antenna"]),
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            snap=snap,
            adc=adc,
            feng_idx=int(row["feng_idx"]),
            functional=functional,
            row=str(row.get("row", "")),
            col=str(row.get("col", "")),
        )
        antennas.append(ant)

    if not antennas:
        raise ValueError("No antennas matched the selection criteria")

    return AntennaLayout(antennas=antennas)


def export_layout(
    layout: AntennaLayout,
    output_path: str | Path,
    fitted_x: dict[int, float] | None = None,
    additional_columns: dict[str, dict[int, Any]] | None = None,
) -> None:
    """
    Export antenna layout to CSV file.

    Creates a CSV file in the imaging layout format with optional
    updated x-positions from position fitting.

    Args:
        layout: AntennaLayout to export
        output_path: Path for output CSV file
        fitted_x: Optional dict mapping feng_idx to new x-position.
                 If provided, updates x-positions for those antennas.
        additional_columns: Optional dict mapping column_name to {feng_idx: value}.
                           Adds extra columns to the output.

    Example:
        # Export with fitted x-positions
        export_layout(layout, "fitted_layout.csv", fitted_x={25: 1.5, 26: -4.9})

        # Export with extra columns
        export_layout(
            layout, "layout_with_delays.csv",
            additional_columns={"delay_ns": {25: 1.23, 26: 2.34}}
        )
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fitted_x is None:
        fitted_x = {}
    if additional_columns is None:
        additional_columns = {}

    rows = []
    for ant in layout.antennas:
        # Get x-position (use fitted if available)
        x = fitted_x.get(ant.feng_idx, ant.x)

        row = {
            "antenna": ant.antenna_id,
            "x": x,
            "y": ant.y,
            "z": ant.z,
            "snap": ant.snap,
            "adc": ant.adc,
            "feng_idx": ant.feng_idx,
            "functional": ant.functional,
            "row": ant.row,
            "col": ant.col,
        }

        # Add additional columns
        for col_name, values in additional_columns.items():
            row[col_name] = values.get(ant.feng_idx, "")

        rows.append(row)

    # Create DataFrame and save
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Exported antenna layout to: {output_path}")


def update_layout_x_positions(
    layout: AntennaLayout,
    fitted_x: dict[int, float],
) -> AntennaLayout:
    """
    Create a new AntennaLayout with updated x-positions.

    Args:
        layout: Original AntennaLayout
        fitted_x: Dict mapping feng_idx to new x-position

    Returns:
        New AntennaLayout with updated positions
    """
    updated_antennas = []
    for ant in layout.antennas:
        if ant.feng_idx in fitted_x:
            # Create new AntennaInfo with updated x
            new_ant = AntennaInfo(
                antenna_id=ant.antenna_id,
                x=fitted_x[ant.feng_idx],
                y=ant.y,
                z=ant.z,
                snap=ant.snap,
                adc=ant.adc,
                feng_idx=ant.feng_idx,
                functional=ant.functional,
                row=ant.row,
                col=ant.col,
            )
            updated_antennas.append(new_ant)
        else:
            updated_antennas.append(ant)

    return AntennaLayout(antennas=updated_antennas)
