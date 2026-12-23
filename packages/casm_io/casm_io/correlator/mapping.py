"""
Antenna mapping: loads a CSV that maps each antenna to its SNAP/ADC/correlator input.

The CSV is the contract between CAsMan (hardware management) and casm_io (data I/O).
As long as the CSV has the required columns, casm_io works for 16, 64, or 256 antennas.

Required CSV columns:
    antenna_id  : 1-indexed antenna number
    snap_id     : Logical SNAP index in data files (0-10 for DADA, feng_id for correlator)
    adc         : ADC port within that SNAP (0-11)
    packet_index: Raw SNAP input, 12 * snap_id + adc

Optional CSV columns (used if present):
    grid_code   : CAsMan grid position (e.g. CN021E01)
    kernel_index: CAsMan 0-255 correlator position
    pol         : Polarization 0 or 1 (P1/P2, A/B and X/Y are read as 0/1)
    vis_index   : Row/col in the visibility matrix; defaults to packet_index
    cb_ant      : Coherent-beamformer antenna slot, -1 if not beamformed;
                   defaults to packet_index
    x_m, y_m, z_m: ENU coordinates in meters (aliases: x, y, z)
    functional  : 1=active, 0=inactive
    pos_type    : 'antenna' for real antennas, e.g. 'unconnected' for padding rows
    include_in_beamforming: 1=include in beam weights, 0=skip

Dual-pol layouts have one row per input and a ``pol`` column, so one
antenna_id appears on two rows. Lookups by antenna_id are then ambiguous and
raise; take a single-pol view first with :meth:`AntennaMapping.for_pol` or
``AntennaMapping.load(path, pol=p)``.
"""

import pandas as pd
import numpy as np

from casm_io.constants import resolve_layout_path


TRUE_TOKENS  = {"true", "1", "yes", "y", "t"}
FALSE_TOKENS = {"false", "0", "no", "n", "f", ""}


def _parse_bool(series: pd.Series) -> pd.Series:
    """Permissive boolean-token parser.

    Accepts the usual {true/false, 1/0, yes/no, y/n, t/f} spellings (plus
    empty string as False). Raises ``ValueError`` listing unrecognized
    tokens so silent fall-through to False can never happen.
    """
    s = series.astype(str).str.strip().str.lower()
    bad = ~s.isin(TRUE_TOKENS | FALSE_TOKENS)
    if bad.any():
        raise ValueError(
            f"Unrecognized boolean tokens: {sorted(s[bad].unique())}"
        )
    return s.isin(TRUE_TOKENS).astype(int)


POL_TOKENS = {"0": 0, "1": 1, "a": 0, "b": 1, "p1": 0, "p2": 1, "x": 0, "y": 1}


def _parse_pol(series: pd.Series) -> pd.Series:
    """Pol labels to 0/1; raises on anything else."""
    s = series.astype(str).str.strip().str.lower()
    bad = ~s.isin(POL_TOKENS)
    if bad.any():
        raise ValueError(f"Unrecognized pol labels: {sorted(s[bad].unique())}")
    return s.map(POL_TOKENS).astype(int)


def _translate_bf_weights_legacy_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Translate the legacy ``bf_weights_generator`` layout schema.

    The legacy schema uses columns ``pos_id``, ``snap_A``, ``adc_A``,
    ``ant64``, ``x_east_m``, ``y_north_m``, ``z_up_m``, ``pos_type``,
    ``include_in_beamforming``. The convention since v1 has been
    ``antenna_id = ant64 + 1`` (every fixture and test relied on this).

    Rows are filtered to ``pos_type == 'antenna'`` so non-antenna rows
    (calibration sources, structural markers) don't pollute the mapping.
    """
    df = df.copy()
    if "pos_type" in df.columns:
        df = df[df["pos_type"].astype(str).str.strip().str.lower() == "antenna"]
    df = df[df["ant64"].notna()]
    df = df[df["snap_A"].notna() & df["adc_A"].notna()]

    df["snap_id"]    = df["snap_A"].astype(int)
    df["adc"]        = df["adc_A"].astype(int)
    df["antenna_id"] = df["ant64"].astype(int) + 1
    df["packet_index"] = df["snap_id"] * 12 + df["adc"]

    # Uniqueness guard: duplicate ant64 values would silently collapse antennas.
    dup_mask = df["antenna_id"].duplicated(keep=False)
    if dup_mask.any():
        dup = sorted(df.loc[dup_mask, "antenna_id"].astype(int).unique().tolist())
        raise ValueError(
            f"Legacy CSV produced duplicate antenna_ids {dup}; "
            f"check for duplicate ant64 values."
        )

    pos_renames = {"x_east_m": "x_m", "y_north_m": "y_m", "z_up_m": "z_m"}
    df = df.rename(columns={k: v for k, v in pos_renames.items() if k in df.columns})

    if "include_in_beamforming" in df.columns:
        df["include_in_beamforming"] = _parse_bool(df["include_in_beamforming"])
    if "installed" in df.columns:
        df["functional"] = _parse_bool(df["installed"])

    # Post-translate sanity: at least one row must remain beamforming-eligible.
    if "include_in_beamforming" in df.columns:
        if int(df["include_in_beamforming"].sum()) == 0:
            raise ValueError(
                "Legacy CSV translated with zero rows having "
                "include_in_beamforming == 1; check the source CSV."
            )

    return df.reset_index(drop=True)


class AntennaMapping:
    """
    Antenna hardware mapping loaded from CSV.

    Examples
    --------
    >>> ant = AntennaMapping.load("antenna_layout_current.csv")
    >>> ant.packet_index(antenna_id=5)
    30
    >>> ant.snap_adc(antenna_id=5)
    (2, 6)
    >>> ant.antenna_for_input(30)
    5
    >>> ant.format_antenna(5)
    'Ant 5 | S2A6 → input 30'

    Default-path loading (canonical CAsMan-derived layout):

    >>> ant = AntennaMapping.load()      # reads $CASM_LAYOUT_CSV / current symlink
    """

    REQUIRED_COLUMNS = {"antenna_id", "snap_id", "adc", "packet_index"}

    def __init__(self, df: pd.DataFrame):
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Antenna CSV missing required columns: {missing}. "
                f"Required: {self.REQUIRED_COLUMNS}"
            )

        self._df = df.copy().reset_index(drop=True)
        self._df["antenna_id"] = self._df["antenna_id"].astype(int)
        self._df["snap_id"] = self._df["snap_id"].astype(int)
        self._df["adc"] = self._df["adc"].astype(int)
        self._df["packet_index"] = self._df["packet_index"].astype(int)
        if "pol" in self._df.columns:
            self._df["pol"] = _parse_pol(self._df["pol"])
        for col in ("vis_index", "cb_ant"):
            if col in self._df.columns:
                self._df[col] = self._df[col].astype(int)

        if self._df["packet_index"].duplicated().any():
            dup = sorted(self._df.loc[self._df["packet_index"].duplicated(keep=False),
                                      "packet_index"].unique().tolist())
            raise ValueError(f"Duplicate packet_index values {dup}")
        key = ["antenna_id", "pol"] if "pol" in self._df.columns else ["antenna_id"]
        if self._df.duplicated(subset=key).any():
            dup = sorted(self._df.loc[self._df.duplicated(subset=key, keep=False),
                                      "antenna_id"].unique().tolist())
            raise ValueError(
                f"antenna_id {dup} appears on more than one row for the same "
                f"{'pol' if 'pol' in key else 'input'}; a layout with two inputs "
                f"per antenna needs a pol column."
            )
        self._dual_pol = bool(self._df["antenna_id"].duplicated().any())

        # Build lookup tables
        self._ant_to_row = (
            {} if self._dual_pol
            else {int(a): idx for idx, a in self._df["antenna_id"].items()}
        )
        self._input_to_ant = {
            int(p): int(a)
            for p, a in zip(self._df["packet_index"], self._df["antenna_id"])
        }
        self._vis_to_ant = {
            int(v): int(a)
            for v, a in zip(self._vis_series(), self._df["antenna_id"])
            if int(v) >= 0
        }

    @classmethod
    def load(cls, csv_path=None, pol=None) -> "AntennaMapping":
        """Load antenna mapping from CSV file.

        ``pol`` (0 or 1) returns the single-pol view of a dual-pol layout,
        the same as ``AntennaMapping.load(path).for_pol(pol)``.

        If ``csv_path`` is None, resolves via
        ``$CASM_LAYOUT_CSV`` then the current symlink in the configured layout_dir
        (see :func:`casm_io.constants.resolve_layout_path`).

        Two CSV schemas are accepted:

        1. **Canonical** (what ``casm-build-layout`` writes): columns
           ``antenna_id``/``snap_id``/``adc``/``packet_index`` plus
           optional ``x_m``/``y_m``/``z_m``/``functional``. Legacy column
           name aliases (``antenna``→``antenna_id``, ``snap``→``snap_id``,
           ``packet_idx``→``packet_index``, ``feng_id``→``snap_id``,
           ``feng_idx``→``packet_index``, ``x``/``y``/``z`` →
           ``x_m``/``y_m``/``z_m``) are auto-renamed.

        2. **Legacy bf_weights_generator** (test fixtures and old hand-
           edited layouts): columns ``pos_id``/``snap_A``/``adc_A``/
           ``ant64`` plus ``x_east_m``/``y_north_m``/``z_up_m``/
           ``include_in_beamforming``/``pos_type``. Detected when all
           four key columns are present simultaneously and translated
           in place: ``antenna_id = ant64 + 1`` (the convention every
           v1 fixture and test used), ``snap_id = snap_A``,
           ``adc = adc_A``, ``packet_index = snap_A*12 + adc_A``,
           positions renamed.
        """
        path = resolve_layout_path(csv_path)
        df = pd.read_csv(path)

        # Legacy bf_weights_generator schema shim. Gated on all four
        # marker columns being present so we don't false-trigger on a
        # canonical CSV that happens to have a `pos_id` column.
        legacy_markers = {"pos_id", "snap_A", "adc_A", "ant64"}
        if legacy_markers.issubset(df.columns):
            df = _translate_bf_weights_legacy_csv(df)

        # Support legacy column names
        rename = {}
        if "antenna" in df.columns and "antenna_id" not in df.columns:
            rename["antenna"] = "antenna_id"
        if "snap" in df.columns and "snap_id" not in df.columns:
            rename["snap"] = "snap_id"
        if "packet_idx" in df.columns and "packet_index" not in df.columns:
            rename["packet_idx"] = "packet_index"
        if "feng_idx" in df.columns and "packet_index" not in df.columns:
            # bf-imaging legacy: feng_idx == correlator input index
            rename["feng_idx"] = "packet_index"
        if "x" in df.columns and "x_m" not in df.columns:
            rename["x"] = "x_m"
        if "y" in df.columns and "y_m" not in df.columns:
            rename["y"] = "y_m"
        if "z" in df.columns and "z_m" not in df.columns:
            rename["z"] = "z_m"
        if rename:
            df = df.rename(columns=rename)
        # bf_weights_generator legacy: snap_id needs to be derived if only feng_id present
        if "snap_id" not in df.columns and "feng_id" in df.columns:
            df = df.rename(columns={"feng_id": "snap_id"})
        ant = cls(df)
        return ant if pol is None else ant.for_pol(pol)

    @property
    def dataframe(self) -> pd.DataFrame:
        """Raw DataFrame."""
        return self._df

    @property
    def n_antennas(self) -> int:
        """Number of distinct antennas in the mapping."""
        return int(self._df["antenna_id"].nunique())

    @property
    def n_inputs(self) -> int:
        """Number of rows (ADC inputs) in the mapping."""
        return len(self._df)

    @property
    def is_dual_pol(self) -> bool:
        """True when some antenna has two rows (one per pol)."""
        return self._dual_pol

    @property
    def pols(self) -> list[int]:
        """Pol values present (empty if the layout has no pol column)."""
        if "pol" not in self._df.columns:
            return []
        return sorted(int(p) for p in self._df["pol"].unique())

    def for_pol(self, pol: int) -> "AntennaMapping":
        """Single-pol view: only the rows of ``pol``, one per antenna."""
        if "pol" not in self._df.columns:
            raise ValueError("Layout has no pol column; it is already single-pol.")
        p = int(_parse_pol(pd.Series([pol])).iloc[0])
        df = self._df[self._df["pol"] == p]
        if df.empty:
            raise ValueError(f"No rows with pol {p}. Pols present: {self.pols}")
        return AntennaMapping(df)

    def _row(self, antenna_id: int) -> pd.Series:
        if self._dual_pol:
            raise ValueError(
                "Dual-pol layout: antenna_id lookups are ambiguous. Use "
                ".for_pol(0) or .for_pol(1), or AntennaMapping.load(path, pol=p)."
            )
        if antenna_id not in self._ant_to_row:
            raise ValueError(
                f"Antenna {antenna_id} not in mapping. "
                f"Available: {sorted(self._ant_to_row.keys())}"
            )
        return self._df.loc[self._ant_to_row[antenna_id]]

    def _vis_series(self) -> pd.Series:
        if "vis_index" in self._df.columns:
            return self._df["vis_index"]
        return self._df["packet_index"]

    def packet_index(self, antenna_id: int) -> int:
        """Raw SNAP input (12 * snap_id + adc) for a given antenna.

        Not a visibility index on the rebuilt array: use :meth:`vis_index`
        to index visibilities.
        """
        return int(self._row(antenna_id)["packet_index"])

    def vis_index(self, antenna_id: int) -> int:
        """Row/col of this antenna in the visibility matrix.

        From the ``vis_index`` column; equal to ``packet_index`` for layouts
        without that column.
        """
        return int(self._vis_series().loc[self._row(antenna_id).name])

    def cb_antenna(self, antenna_id: int) -> int:
        """Coherent-beamformer antenna slot (-1: not beamformed).

        From the ``cb_ant`` column; equal to ``packet_index`` for layouts
        without that column.
        """
        row = self._row(antenna_id)
        col = "cb_ant" if "cb_ant" in self._df.columns else "packet_index"
        return int(row[col])

    def snap_adc(self, antenna_id: int) -> tuple[int, int]:
        """(snap_id, adc) for a given antenna."""
        row = self._row(antenna_id)
        return int(row["snap_id"]), int(row["adc"])

    def antenna_for_vis_index(self, vis_idx: int) -> int:
        """Antenna ID for a given visibility-matrix index."""
        if vis_idx not in self._vis_to_ant:
            raise ValueError(
                f"Visibility index {vis_idx} not in mapping. "
                f"Available: {sorted(self._vis_to_ant.keys())}"
            )
        return self._vis_to_ant[vis_idx]

    def antenna_for_input(self, packet_idx: int) -> int:
        """Antenna ID for a given raw SNAP input (packet_index)."""
        if packet_idx not in self._input_to_ant:
            raise ValueError(
                f"Input index {packet_idx} not in mapping. "
                f"Available: {sorted(self._input_to_ant.keys())}"
            )
        return self._input_to_ant[packet_idx]

    def _require_single_pol(self, what: str) -> None:
        if self._dual_pol:
            raise ValueError(
                f"Dual-pol layout: {what} is per antenna and ambiguous. Use "
                f".for_pol(0) or .for_pol(1), or AntennaMapping.load(path, pol=p)."
            )

    def active_antennas(self) -> list[int]:
        """List of antenna IDs that are functional (or all if no 'functional' column)."""
        self._require_single_pol("active_antennas()")
        if "functional" in self._df.columns:
            mask = self._df["functional"].astype(int) == 1
            return sorted(self._df.loc[mask, "antenna_id"].astype(int).tolist())
        return sorted(self._df["antenna_id"].astype(int).tolist())

    def get_positions(self) -> np.ndarray:
        """
        ENU positions as (n_ant, 3) array [x_m, y_m, z_m].
        Raises ValueError if coordinate columns are missing.
        """
        self._require_single_pol("get_positions()")
        for col in ("x_m", "y_m", "z_m"):
            if col not in self._df.columns:
                raise ValueError(
                    f"Column '{col}' not in CSV. "
                    f"Available: {list(self._df.columns)}"
                )
        return self._df[["x_m", "y_m", "z_m"]].values.astype(np.float64)

    def get_packet_indices(self) -> np.ndarray:
        """All packet_index values as array, ordered by antenna_id."""
        self._require_single_pol("get_packet_indices()")
        return self._df.sort_values("antenna_id")["packet_index"].values.astype(int)

    def get_vis_indices(self) -> np.ndarray:
        """All visibility indices as array, ordered by antenna_id."""
        self._require_single_pol("get_vis_indices()")
        order = self._df.sort_values("antenna_id").index
        return self._vis_series().loc[order].values.astype(int)

    def format_antenna(self, antenna_id: int) -> str:
        """Human-readable label: 'Ant 5 | S2A6 → input 30' ('Ant 5 P1 | ...' with a pol column).

        ``input`` is the visibility index.
        """
        row = self._row(antenna_id)
        pol = f" P{int(row['pol']) + 1}" if "pol" in self._df.columns else ""
        return (f"Ant {antenna_id}{pol} | S{int(row['snap_id'])}A{int(row['adc'])}"
                f" → input {self.vis_index(antenna_id)}")

    def is_in_beamforming(self, antenna_id: int) -> bool:
        """Whether this antenna participates in beamforming.

        Reads the optional ``include_in_beamforming`` column. If absent,
        falls back to ``functional == 1`` (the natural definition for
        legacy CSVs).
        """
        row = self._row(antenna_id)
        if "include_in_beamforming" in self._df.columns:
            return int(row["include_in_beamforming"]) == 1
        if "functional" in self._df.columns:
            return int(row["functional"]) == 1
        return True

    def _n_snaps(self, n_snaps):
        """Default slot-table size: 6 SNAPs, or more if a snap_id is 6 or above."""
        if n_snaps is not None:
            return int(n_snaps)
        return max(6, int(self._df["snap_id"].max()) + 1)

    def slot_table(self, n_snaps: int | None = None, n_adc: int = 12) -> pd.DataFrame:
        """Dense (snap_id, adc) -> antenna table covering every slot.

        Returns a DataFrame indexed by ``snap_input_idx = snap_id * n_adc + adc``
        (0..n_snaps*n_adc-1). ``n_snaps`` defaults to 6, or to the largest
        snap_id + 1 if that is more. For wired slots the row carries
        ``antenna_id``, ``snap_id``, ``adc``, ``packet_index``, plus
        positions/functional flags if present in the source CSV. For
        unwired slots the row is filled with ``antenna_id = -1`` and
        zeros / NaN.

        The dense layout has one slot per (snap_id, adc): 72 for snap_id
        0-5, 84 when a SNAP has snap_id 6. Two pols of one antenna are two
        slots.
        """
        n_snaps = self._n_snaps(n_snaps)
        n_total = n_snaps * n_adc
        rows = []
        for slot in range(n_total):
            snap_id = slot // n_adc
            adc = slot % n_adc
            wired = self._df[
                (self._df["snap_id"] == snap_id) & (self._df["adc"] == adc)
            ]
            if len(wired) == 1:
                r = wired.iloc[0].to_dict()
                r["snap_input_idx"] = slot
                rows.append(r)
            elif len(wired) == 0:
                rows.append({
                    "snap_input_idx": slot,
                    "antenna_id": -1,
                    "snap_id": snap_id,
                    "adc": adc,
                    "packet_index": -1,
                    "functional": 0,
                    "include_in_beamforming": 0,
                })
            else:
                raise ValueError(
                    f"Slot ({snap_id}, {adc}) has {len(wired)} antennas; "
                    f"expected at most one."
                )
        out = pd.DataFrame(rows).set_index("snap_input_idx").sort_index()
        return out

    def positions_64(self, n_snaps: int | None = None, n_adc: int = 12) -> np.ndarray:
        """ENU positions indexed by ``snap_input_idx`` (= snap_id*n_adc + adc).

        Returns an ``(n_snaps*n_adc, 3)`` float64 array. Unwired slots are
        ``[0, 0, 0]``. Source columns ``x_m``, ``y_m``, ``z_m`` are read
        through ``slot_table()``; if any are missing the corresponding
        coordinate is filled with zero.
        """
        slots = self.slot_table(n_snaps=n_snaps, n_adc=n_adc)
        out = np.zeros((len(slots), 3), dtype=np.float64)
        for axis, col in enumerate(("x_m", "y_m", "z_m")):
            if col in slots.columns:
                out[:, axis] = slots[col].fillna(0.0).astype(np.float64).values
        return out

    def active_mask_64(self, n_snaps: int | None = None, n_adc: int = 12) -> np.ndarray:
        """Per-slot active mask (shape ``(n_snaps*n_adc,)`` bool).

        True iff the slot is wired AND included in beamforming AND
        functional. Both flags act as gates. Either one set to 0
        deactivates the slot. Missing columns default to "no
        restriction" (True), so a CSV without flags treats every wired
        slot as active.

        ``functional`` is the runtime override from
        :meth:`with_inactive`; ``include_in_beamforming`` is the
        layout-time intent set by CAsMan. Both must agree for the slot
        to be active.
        """
        slots = self.slot_table(n_snaps=n_snaps, n_adc=n_adc)
        wired = slots["antenna_id"].astype(int).values != -1
        included = np.ones(len(slots), dtype=bool)
        if "include_in_beamforming" in slots.columns:
            included &= slots["include_in_beamforming"].fillna(0).astype(int).values == 1
        if "functional" in slots.columns:
            included &= slots["functional"].fillna(0).astype(int).values == 1
        return wired & included

    def antenna_ids_64(self, n_snaps: int | None = None, n_adc: int = 12) -> np.ndarray:
        """Per-slot antenna IDs (shape ``(n_snaps*n_adc,)`` int).

        Wired slots carry the real antenna_id. Unwired slots are ``-1``.
        Note this returns the antenna_id of every wired slot regardless
        of active/inactive status; combine with :meth:`active_mask_64`
        to select only the active antennas.
        """
        slots = self.slot_table(n_snaps=n_snaps, n_adc=n_adc)
        return slots["antenna_id"].astype(int).values

    def with_inactive(self, antenna_ids) -> "AntennaMapping":
        """Return a new mapping with the given antennas marked inactive.

        Use after inspecting an autocorr plot to drop bad antennas from
        every downstream stage without editing the CSV.

        >>> ant = AntennaMapping.load(...)
        >>> ant = ant.with_inactive([3, 7])    # ants 3 and 7 are now functional=0

        The original mapping is unchanged. Antenna IDs not in the
        mapping are silently ignored.
        """
        bad = set(int(x) for x in antenna_ids)
        df = self._df.copy()
        if "functional" not in df.columns:
            df["functional"] = 1
        mask = df["antenna_id"].astype(int).isin(bad)
        df.loc[mask, "functional"] = 0
        return AntennaMapping(df)

    def with_only(self, antenna_ids) -> "AntennaMapping":
        """Return a new mapping where ONLY the given antennas are active.

        Inverse of :meth:`with_inactive`: every antenna NOT in the list
        is marked inactive. Useful for "I only want these N antennas in
        my fringe-stop" workflows.

        >>> ant_subset = ant.with_only([1, 2, 5, 8, 12])
        """
        keep = set(int(x) for x in antenna_ids)
        df = self._df.copy()
        if "functional" not in df.columns:
            df["functional"] = 1
        df["functional"] = df["antenna_id"].astype(int).map(
            lambda a: 1 if a in keep else 0
        )
        return AntennaMapping(df)

    def with_snap_output(self, output_mapping: "AntennaMapping") -> "DualLayout":
        """Pair this mapping (compute side) with a SNAP-output mapping.

        Used by ``bf_weights_generator`` when the F-engine receives data on
        a different SNAP wiring than the correlator computes against. Both
        mappings must share the same ``antenna_id`` keys.
        """
        return DualLayout(compute=self, output=output_mapping)

    def __repr__(self) -> str:
        if self._dual_pol:
            n_on = len(self._df) if "functional" not in self._df.columns else int((self._df["functional"].astype(int) == 1).sum())
            return (f"AntennaMapping({self.n_antennas} antennas, dual-pol, "
                    f"{self.n_inputs} inputs, {n_on} active)")
        return (
            f"AntennaMapping({self.n_antennas} antennas, "
            f"{len(self.active_antennas())} active)"
        )


class DualLayout:
    """Pair of AntennaMappings: one for compute (correlator), one for SNAP output.

    Both mappings share the same ``antenna_id`` keys. Use
    :meth:`AntennaMapping.with_snap_output` to construct one.
    """

    def __init__(self, compute: AntennaMapping, output: AntennaMapping):
        self.compute = compute
        self.output = output

    def compute_snap_adc(self, antenna_id: int) -> tuple[int, int]:
        """SNAP/ADC the correlator sees for this antenna."""
        return self.compute.snap_adc(antenna_id)

    def output_snap_adc(self, antenna_id: int) -> tuple[int, int]:
        """SNAP/ADC the F-engine receives this antenna on."""
        return self.output.snap_adc(antenna_id)

    def __repr__(self) -> str:
        return f"DualLayout(compute={self.compute!r}, output={self.output!r})"
