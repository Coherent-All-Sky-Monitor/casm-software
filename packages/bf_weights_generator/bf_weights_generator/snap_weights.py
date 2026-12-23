"""
SNAP beamformer weight generation for the CASM array.

This module generates int8-quantized stationary beamformer weights for the
coherent beamformer. It reads antenna layouts from CSV files, computes
weights per SNAP slot (one slot per ADC input) and writes them on the CB
``(pol, antenna)`` axes.

The SNAP slot count is ``n_snaps * n_adc`` (72 for snap_id 0-5, 84 when a
SNAP has snap_id 6). The class name ``Array64Config`` is historical; arrays are
sized from the layout's per-slot vectors (positions, antenna_ids, …) and
will scale automatically if the hardware grows.

Key classes:
- Array64Config: per-SNAP-slot antenna array loaded from CSV
- SnapWeightsGenerator: Computes int8 weights for SNAP beamformer
- Int8StationaryWeights: Container for quantized weights
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pathlib import Path
import csv

from .config import ArrayConfig, FrequencyConfig, compute_beam_fwhm
from .weights import (
    GeometricBeamformer,
    StationaryPointing,
    StationaryBeamWeights,
    BeamMode,
)


# =============================================================================
# Transit Survey Beam Pattern (8 beams)
# =============================================================================
TRANSIT_SURVEY_BEAMS = [
    StationaryPointing(alt_deg=90.0, az_deg=0.0, name="zenith"),
    StationaryPointing(alt_deg=70.0, az_deg=0.0, name="north_high"),
    StationaryPointing(alt_deg=70.0, az_deg=90.0, name="east_high"),
    StationaryPointing(alt_deg=70.0, az_deg=180.0, name="south_high"),
    StationaryPointing(alt_deg=70.0, az_deg=270.0, name="west_high"),
    StationaryPointing(alt_deg=50.0, az_deg=45.0, name="ne_mid"),
    StationaryPointing(alt_deg=50.0, az_deg=135.0, name="se_mid"),
    StationaryPointing(alt_deg=50.0, az_deg=225.0, name="sw_mid"),
]


# =============================================================================
# CB vs IB antenna axes
# =============================================================================
# The coherent beamformer (CB) weights are (re/im, chan, pol, beam, antenna)
# with a 64-element antenna axis (weights_dada.N_CB_ANTS). This is a
# different index space from the SNAP slots (snap_id * 12 + adc), which hold
# one ADC input each. Dual-pol layouts give each input a pol and a CB antenna
# slot (layout columns pol, cb_ant; dual-pol casm_bfcorr uses
# cb_ant = 6 * snap_id + adc // 2). Pre-rebuild layouts have no pol column:
# CB slot = packet index and both pols carry the same weights. The incoherent
# beamformer (IB) is a separate format (n_chan x 132 raw inputs) and is not
# produced here.
CB_N_ANT = 64


def _to_cb_antenna_axis(w: np.ndarray, cb_idx, pol=None,
                        n_cb: int = CB_N_ANT) -> np.ndarray:
    """Place SNAP-slot weights on the CB ``(pol, antenna)`` axes.

    Parameters
    ----------
    w : np.ndarray
        Complex weights, shape ``(n_beams, n_slots, n_chan)``, indexed on axis 1
        by ``snap_input_idx``.
    cb_idx : np.ndarray or None
        CB antenna slot per SNAP slot (``Array64Config.cb_slots``); ``-1``
        where a slot has no CB input. ``None`` means identity.
    pol : np.ndarray or None
        Polarization (0/1) per SNAP slot, ``-1`` where unwired. ``None`` for
        a layout without a pol column: both CB pols then get the same
        weights (pre-rebuild single-pol array).

    Returns
    -------
    np.ndarray
        Complex weights, shape ``(n_beams, 2, n_cb, n_chan)``.
    """
    n_beams, n_slots, n_chan = w.shape
    cb_idx = np.arange(n_slots) if cb_idx is None else np.asarray(cb_idx)
    out = np.zeros((n_beams, 2, n_cb, n_chan), dtype=w.dtype)
    filled = np.zeros((2, n_cb), dtype=bool)
    for s in range(n_slots):
        if not np.any(w[:, s, :] != 0):
            continue
        c = int(cb_idx[s])
        if not 0 <= c < n_cb:
            # An active input outside the CB antenna axis cannot be beamformed.
            raise ValueError(
                f"SNAP slot {s} maps to CB antenna slot {c}, outside "
                f"[0, {n_cb}), but carries nonzero weights. It cannot be "
                f"represented in the {n_cb}-input coherent beamformer. Check "
                f"the layout's cb_ant / packet_idx and include_in_beamforming.")
        if pol is None:
            pols = (0, 1)
        else:
            p = int(pol[s])
            if p not in (0, 1):
                raise ValueError(f"SNAP slot {s} carries weights but has pol {p}")
            pols = (p,)
        for p in pols:
            if filled[p, c]:
                raise ValueError(
                    f"two SNAP slots carry weights for CB pol {p} antenna "
                    f"slot {c} (second is slot {s}). Check the layout's "
                    f"cb_ant and pol columns.")
            filled[p, c] = True
            out[:, p, c, :] = w[:, s, :]
    return out


def _pack_int8(w_cb: np.ndarray, scale_factor: float) -> np.ndarray:
    """``(n_beams, 2, n_cb, n_chan)`` complex to the int8 wire format
    ``(2, n_chan, 2, n_beams, n_cb)`` = (re/im, chan, pol, beam, antenna)."""
    real = np.clip(np.round(w_cb.real * scale_factor), -128, 127).astype(np.int8)
    imag = np.clip(np.round(w_cb.imag * scale_factor), -128, 127).astype(np.int8)
    return np.stack([real.transpose(3, 1, 0, 2), imag.transpose(3, 1, 0, 2)],
                    axis=0)


@dataclass
class Array64Config:
    """
    Per-SNAP-slot antenna array configuration indexed by SNAP input.

    The SNAP beamformer takes weights in F-engine order:
    ``snap_input_idx = snap_id * n_adc + adc`` for ``n_snaps * n_adc``
    inputs total (72 for the current 6 × 12 CASM hardware). This
    dataclass holds one entry per SNAP input, with arrays sized to that
    slot count and ``-1``/``False`` for unwired slots. Every index in this class
    is a SNAP input index.

    The class name is retained for backwards-compat; the slot count is
    *not* hard-coded to 64.

    Attributes
    ----------
    positions_enu : np.ndarray
        (n_slots, 3) ENU positions, indexed by snap_input_idx. Unwired
        slots are [0, 0, 0].
    active_mask : np.ndarray
        (n_slots,) bool, indexed by snap_input_idx. True iff the slot is
        wired AND included in beamforming.
    antenna_ids : np.ndarray
        (n_slots,) int, indexed by snap_input_idx. Real antenna_id at
        each slot, or -1 for unwired slots. The bridge to cal weights:
        ``cal_aligned[i] = cal.weights[np.where(cal.ant_ids == antenna_ids[snap_idx])[0]]``.
    pos_ids : List[str]
        Human-facing position labels (e.g. "N21E1") per slot, "" if
        unwired.
    csv_path : str
        Path to the source CSV for provenance.
    """
    positions_enu: np.ndarray
    active_mask: np.ndarray
    antenna_ids: np.ndarray
    pos_ids: List[str] = field(default_factory=list)
    csv_path: str = ""
    # Raw SNAP input (12 * snap_id + adc) per slot, -1 if unwired. None for
    # configs read from files that predate it.
    packet_idx: Optional[np.ndarray] = None
    # CB antenna slot per SNAP slot, -1 if none. None: use packet_idx
    # (pre-rebuild layouts, where the two are equal).
    cb_idx: Optional[np.ndarray] = None
    # Polarization (0/1) per SNAP slot, -1 if unwired. None for a layout
    # without a pol column: both CB pols then carry the same weights.
    pol: Optional[np.ndarray] = None

    @classmethod
    def from_csv(cls, csv_path: str) -> 'Array64Config':
        """Build from any layout CSV via :class:`AntennaMapping`.

        Accepts either the canonical schema (``antenna_id``/``snap_id``/
        ``adc``/``packet_index``) or the legacy ``bf_weights_generator``
        fixture schema (``pos_id``/``snap_A``/``adc_A``/``ant64`` plus
        ``x_east_m``/``y_north_m``/``z_up_m``). The legacy schema is
        detected and column-renamed inside :meth:`AntennaMapping.load`.
        """
        from casm_io.correlator.mapping import AntennaMapping
        ant = AntennaMapping.load(str(csv_path))
        out = cls.from_antenna_mapping(ant)
        out.csv_path = str(csv_path)
        return out

    @classmethod
    def from_antenna_mapping(cls, ant) -> "Array64Config":
        """Build from a :class:`casm_io.AntennaMapping`.

        Uses :meth:`AntennaMapping.slot_table` (and its derived helpers
        :meth:`positions_64` / :meth:`active_mask_64` /
        :meth:`antenna_ids_64`) so the result is indexed by
        ``snap_input_idx = snap_id * 12 + adc`` directly. Honours
        ``with_inactive`` overrides.
        """
        positions_enu = ant.positions_64()             # (n_slots, 3)
        active_mask   = ant.active_mask_64()           # (n_slots,) bool
        antenna_ids   = ant.antenna_ids_64()           # (n_slots,) int, -1 unwired
        slots = ant.slot_table()
        wired = antenna_ids >= 0

        def _per_slot(col):
            v = pd.to_numeric(slots[col], errors="coerce").fillna(-1).to_numpy()
            return np.where(wired, v, -1).astype(np.int32)

        packet_idx = _per_slot("packet_index")
        cb_idx = _per_slot("cb_ant") if "cb_ant" in slots.columns else packet_idx.copy()
        pol = _per_slot("pol") if "pol" in slots.columns else None

        # Human-facing position labels per slot (e.g. "N21E1"). Pull
        # from the slot_table when row/col columns exist, else fall
        # back to "ANT<aid>" or "".
        if "row" in slots.columns and "col" in slots.columns:
            def _label(s):
                aid = int(s["antenna_id"])
                if aid < 0:
                    return ""
                r = s["row"] if pd.notna(s.get("row")) else ""
                c = s["col"] if pd.notna(s.get("col")) else ""
                return f"{r}{c}" if r and c else f"ANT{aid}"
            pos_ids = [_label(slots.iloc[i]) for i in range(len(slots))]
        else:
            pos_ids = [
                f"ANT{int(aid)}" if int(aid) >= 0 else ""
                for aid in antenna_ids
            ]

        return cls(
            positions_enu=positions_enu,
            active_mask=active_mask,
            antenna_ids=antenna_ids.astype(np.int32),
            pos_ids=pos_ids,
            csv_path="<from AntennaMapping>",
            packet_idx=packet_idx,
            cb_idx=cb_idx,
            pol=pol,
        )

    @property
    def cb_slots(self) -> np.ndarray:
        """CB antenna slot per SNAP slot: ``cb_idx``, else ``packet_idx``,
        else identity."""
        if self.cb_idx is not None:
            return np.asarray(self.cb_idx)
        if self.packet_idx is not None:
            return np.asarray(self.packet_idx)
        return np.arange(len(self.antenna_ids))

    @property
    def active_pols(self) -> List[int]:
        """Pols carried by active slots; ``[]`` for a layout without a pol column."""
        if self.pol is None:
            return []
        return sorted(int(p) for p in np.unique(np.asarray(self.pol)[self.active_mask]))

    @property
    def n_active(self) -> int:
        """Number of active (installed and included) SNAP inputs."""
        return int(np.sum(self.active_mask))

    @property
    def active_indices(self) -> np.ndarray:
        """SNAP input indices (snap_input_idx values) of active antennas.

        For a sparse layout this returns snap_input_idx values such as
        ``[0, 6, 8, 9, 13, ...]``.
        """
        return np.where(self.active_mask)[0]

    @property
    def active_positions(self) -> np.ndarray:
        """Positions of active antennas only, shape (n_active, 3)."""
        return self.positions_enu[self.active_mask]

    @property
    def active_antenna_ids(self) -> np.ndarray:
        """Real antenna_id of each active slot (n_active,) int."""
        return self.antenna_ids[self.active_mask]

    def to_array_config(self) -> ArrayConfig:
        """
        Create an ArrayConfig with only active antennas.

        This is used to interface with GeometricBeamformer which expects
        only the active antenna positions.

        Returns
        -------
        ArrayConfig
            Configuration with active antenna positions only.
        """
        return ArrayConfig(
            positions_enu=self.active_positions,
            antenna_flags=np.ones(self.n_active, dtype=bool),
        )

    def __repr__(self) -> str:
        return (f"Array64Config(n_active={self.n_active}/{len(self.positions_enu)}, "
                f"csv='{Path(self.csv_path).name}')")


@dataclass
class Int8StationaryWeights:
    """
    Container for int8-quantized stationary beamformer weights.

    The weights are stored in the format expected by SNAP hardware:
    - Shape: (2, n_chan, 2, n_beams, n_cb) = (real/imag, chan, pol, beam, ant)
      where ``n_cb = CB_N_ANT`` (64)
    - Antenna dimension is the CB antenna slot (``Array64Config.cb_slots``)
    - Channels are in descending frequency order (high-to-low, native SNAP order)

    Attributes
    ----------
    weights_int8 : np.ndarray
        Quantized weights, shape (2, n_chan, 2, n_beams, n_cb).
        First axis: 0=real, 1=imag.
    pointings : List[StationaryPointing]
        Beam pointing directions.
    frequencies_hz : np.ndarray
        Channel frequencies in Hz (in SNAP order, i.e., reversed).
    array_config : Array64Config
        Array configuration used to generate weights.
    freq_config : FrequencyConfig
        Frequency configuration.
    scale_factor : float
        Scale factor used for quantization (default: 127.0).
    """
    weights_int8: np.ndarray
    pointings: List[StationaryPointing]
    frequencies_hz: np.ndarray
    array_config: Array64Config
    freq_config: FrequencyConfig
    scale_factor: float = 127.0

    @property
    def n_beams(self) -> int:
        """Number of beams."""
        return len(self.pointings)

    @property
    def n_channels(self) -> int:
        """Number of frequency channels."""
        return len(self.frequencies_hz)

    @property
    def shape(self) -> tuple:
        """Shape of weights array."""
        return self.weights_int8.shape

    def to_complex64(self, pol: int = 0) -> np.ndarray:
        """
        Reconstruct complex64 weights of one pol from int8 representation.

        Returns
        -------
        np.ndarray
            Complex weights, shape (n_beams, n_cb, n_chan), channels in
            the stored (descending) order.
        """
        real = self.weights_int8[0].astype(np.float32) / self.scale_factor
        imag = self.weights_int8[1].astype(np.float32) / self.scale_factor
        complex_weights = real[:, pol, :, :] + 1j * imag[:, pol, :, :]
        # (n_chan, n_beams, n_cb) -> (n_beams, n_cb, n_chan)
        return complex_weights.transpose(1, 2, 0)

    def __repr__(self) -> str:
        return (f"Int8StationaryWeights(shape={self.shape}, "
                f"n_beams={self.n_beams}, n_chan={self.n_channels})")


@dataclass
class CalibrationWeights:
    """
    Container for delay calibration weights loaded from SVD pipeline output.

    These weights correct for instrumental phase offsets (cable delays,
    electronics, etc.). They are derived by fringe-stopping visibilities
    toward a bright source and extracting per-antenna complex gains via SVD.

    The stored weights are conj(gain), ready for direct multiplication with
    geometric weights: w_total = w_cal * w_geo.

    Attributes
    ----------
    weights : np.ndarray
        (n_ant, n_chan) complex array, frequency ascending.
    flags : np.ndarray
        (n_chan,) boolean array. True = good channel, False = flagged.
    frequencies_hz : np.ndarray
        (n_chan,) float64, ascending order.
    ant_ids : np.ndarray
        (n_ant,) int array, 1-indexed antenna IDs.
    ref_ant_id : int
        Reference antenna ID used in SVD calibration.
    source : str
        Calibrator source name (e.g. "SUN").
    """
    weights: np.ndarray
    flags: np.ndarray
    frequencies_hz: np.ndarray
    ant_ids: np.ndarray
    ref_ant_id: int
    source: str = ""


def load_calibration_weights(npz_path: str) -> CalibrationWeights:
    """
    Load SVD calibration weights from a calibration file.

    Format is auto-detected from the extension:

    * ``.h5`` / ``.hdf5``: HDF5 with top-level datasets ``weights``,
      ``flags``, ``ant_ids``, ``freqs_hz`` (or ``freqs_mhz``), plus
      ``ref_ant_id`` and ``source`` as file attrs. Written by
      ``casm_calibrator.save_calibration``.
    * ``.npz`` (legacy): produced by the original SVD calibration pipeline.

    Parameters
    ----------
    npz_path : str
        Path to the calibration file. The argument keeps its original
        name for backwards compatibility; HDF5 paths work too.

    Returns
    -------
    CalibrationWeights
        Loaded calibration weights with metadata.

    Raises
    ------
    ValueError
        If the file has inconsistent shapes or non-ascending frequencies.
    FileNotFoundError
        If the file does not exist.
    """
    from pathlib import Path
    p = Path(npz_path)
    ext = p.suffix.lower()

    if ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(p, "r") as f:
            weights = f["weights"][:]
            flags = f["flags"][:]
            ant_ids = f["ant_ids"][:]
            if "freqs_hz" in f:
                frequencies_hz = f["freqs_hz"][:].astype(np.float64)
            elif "freqs_mhz" in f:
                frequencies_hz = f["freqs_mhz"][:].astype(np.float64) * 1e6
            else:
                raise ValueError(
                    "Cal weights HDF5 must contain 'freqs_hz' or 'freqs_mhz'"
                )
            ref_ant_id = int(f.attrs.get("ref_ant_id", 0))
            src_attr = f.attrs.get("source", "")
            source = src_attr.decode() if isinstance(src_attr, bytes) else str(src_attr)

        # validate + ascending fix below uses local variables already.
        n_ant, n_chan = weights.shape
        if len(flags) != n_chan:
            raise ValueError(
                f"Shape mismatch: weights has {n_chan} channels but flags has {len(flags)}"
            )
        if len(frequencies_hz) != n_chan:
            raise ValueError(
                f"Shape mismatch: weights has {n_chan} channels but frequencies has "
                f"{len(frequencies_hz)}"
            )
        if len(ant_ids) != n_ant:
            raise ValueError(
                f"Shape mismatch: weights has {n_ant} antennas but ant_ids has "
                f"{len(ant_ids)}"
            )

        if n_chan > 1 and frequencies_hz[1] < frequencies_hz[0]:
            frequencies_hz = frequencies_hz[::-1]
            weights = weights[:, ::-1]
            flags = flags[::-1]

        return CalibrationWeights(
            weights=weights,
            flags=flags,
            frequencies_hz=frequencies_hz,
            ant_ids=ant_ids,
            ref_ant_id=ref_ant_id,
            source=source,
        )

    # NPZ path (legacy). Disable pickle: every key consumed below
    # (weights, flags, ant_ids, freqs_hz/freqs_mhz, ref_ant_id, source)
    # is a plain ndarray or scalar, so pickle is never required.
    data = np.load(npz_path, allow_pickle=False)

    weights = data['weights']
    flags = data['flags']
    ant_ids = data['ant_ids']

    # Get frequencies (prefer Hz, fall back to MHz)
    if 'freqs_hz' in data:
        frequencies_hz = data['freqs_hz'].astype(np.float64)
    elif 'freqs_mhz' in data:
        frequencies_hz = data['freqs_mhz'].astype(np.float64) * 1e6
    else:
        raise ValueError("Cal weights file must contain 'freqs_hz' or 'freqs_mhz'")

    # Validate shapes
    n_ant, n_chan = weights.shape
    if len(flags) != n_chan:
        raise ValueError(
            f"Shape mismatch: weights has {n_chan} channels but flags has {len(flags)}"
        )
    if len(frequencies_hz) != n_chan:
        raise ValueError(
            f"Shape mismatch: weights has {n_chan} channels but frequencies has "
            f"{len(frequencies_hz)}"
        )
    if len(ant_ids) != n_ant:
        raise ValueError(
            f"Shape mismatch: weights has {n_ant} antennas but ant_ids has "
            f"{len(ant_ids)}"
        )

    # Ensure frequencies are in ascending order (flip if descending)
    if n_chan > 1 and frequencies_hz[1] < frequencies_hz[0]:
        frequencies_hz = frequencies_hz[::-1]
        weights = weights[:, ::-1]
        flags = flags[::-1]

    ref_ant_id = int(data['ref_ant_id']) if 'ref_ant_id' in data else 0
    source = str(data['source']) if 'source' in data else ""

    return CalibrationWeights(
        weights=weights,
        flags=flags,
        frequencies_hz=frequencies_hz,
        ant_ids=ant_ids,
        ref_ant_id=ref_ant_id,
        source=source,
    )


def _cal_descending(cw: "CalibrationWeights"):
    """(weights, flags) of a cal with the channel axis in descending order."""
    f = cw.frequencies_hz
    if len(f) > 1 and f[1] > f[0]:
        return cw.weights[:, ::-1], cw.flags[::-1]
    return cw.weights, cw.flags


def _cal_by_pol(cal_weights, array_config: "Array64Config") -> dict:
    """Normalise ``cal_weights`` to ``{pol: CalibrationWeights}``.

    A single cal is keyed ``None`` and is accepted only when the active
    slots carry at most one pol: a cal solved on one pol does not phase
    the other.
    """
    pols = array_config.active_pols
    if isinstance(cal_weights, CalibrationWeights):
        if len(pols) > 1:
            raise ValueError(
                f"layout has active pols {pols}; pass one cal per pol as "
                f"{{0: cal_pol0, 1: cal_pol1}}")
        return {None: cal_weights}
    cals = {int(k): v for k, v in dict(cal_weights).items()}
    missing = [p for p in pols if p not in cals]
    if missing or not pols:
        raise ValueError(
            f"per-pol cal given for pols {sorted(cals)}, layout needs "
            f"{pols if pols else 'one cal (no pol column)'}")
    return cals


def _merged_flags_desc(cal_weights, array_config: "Array64Config") -> np.ndarray:
    """(n_chan,) descending: True where every pol's cal solved the channel."""
    cals = _cal_by_pol(cal_weights, array_config)
    return np.logical_and.reduce([_cal_descending(c)[1] for c in cals.values()])


class SnapWeightsGenerator:
    """
    Generate int8-quantized beamformer weights for SNAP hardware.

    This class wraps GeometricBeamformer to produce weights in the format
    expected by the coherent beamformer:
    - 64 CB antenna slots per pol; inactive slots zero-filled
    - Each SNAP slot placed at its (pol, CB slot)
    - Channels in descending frequency order
    - Quantized to int8

    Parameters
    ----------
    array_config : Array64Config
        SNAP-slot array configuration loaded from CSV. Used for computing
        geometric weights (antenna positions) and the CB placement.
    freq_config : FrequencyConfig, optional
        Frequency configuration. Uses default CASM configuration if not specified.
    output_array_config : Array64Config, optional
        Array configuration for SNAP output ordering. If provided, the SNAP
        reordering step uses this layout's ``antenna_ids`` mapping instead of
        array_config's. This is useful when the calibration data was taken with
        a different SNAP board assignment than the current one.

    Examples
    --------
    >>> from bf_weights_generator.snap_weights import Array64Config, SnapWeightsGenerator
    >>> array = Array64Config.from_csv("layout.csv")
    >>> gen = SnapWeightsGenerator(array)
    >>> weights = gen.compute_int8_weights()  # Uses default transit survey beams
    >>> weights.shape
    (2, 3072, 2, 8, 64)
    """

    def __init__(
        self,
        array_config: Array64Config,
        freq_config: Optional[FrequencyConfig] = None,
        output_array_config: Optional[Array64Config] = None,
    ):
        self.array_config = array_config
        self.output_array_config = output_array_config or array_config
        self.freq_config = freq_config or FrequencyConfig()

        # Create beamformer with only active antennas
        self._beamformer = GeometricBeamformer(
            array_config=array_config.to_array_config(),
            freq_config=self.freq_config,
        )

    def _apply_calibration_weights(
        self,
        geo_weights: np.ndarray,
        cal_weights,
        geo_fallback: bool = False,
    ) -> np.ndarray:
        """
        Combine geometric weights with calibration weights.

        Performs element-wise multiplication: w_total = w_cal * w_geo.
        Each active SNAP slot takes the cal row of its antenna_id from the
        cal of its pol. Cal frequency order is matched to the geometric
        order (descending).

        Parameters
        ----------
        geo_weights : np.ndarray
            Geometric weights, shape (n_beams, n_active, n_chan).
            Frequencies in FrequencyConfig order (descending).
        cal_weights : CalibrationWeights or dict
            One CalibrationWeights for a layout without a pol column (or
            with one active pol), else ``{pol: CalibrationWeights}`` with a
            cal for every active pol.
        geo_fallback : bool
            If True, use geometric-only weights on flagged channels instead
            of zeroing them. Default is False (zero flagged channels).

        Returns
        -------
        np.ndarray
            Combined weights, same shape as geo_weights. Flagged channels
            are zeroed out unless geo_fallback is True.

        Raises
        ------
        ValueError
            If channel counts differ, a pol has no cal, or an active
            antenna is missing from its cal.
        """
        n_geo_chan = geo_weights.shape[2]
        cals = _cal_by_pol(cal_weights, self.array_config)

        active_indices = self.array_config.active_indices
        n_active = len(active_indices)
        ids_at_slot = self.array_config.antenna_ids
        pol_at_slot = self.array_config.pol

        cal_aligned = np.zeros((n_active, n_geo_chan), dtype=np.complex64)
        good = np.zeros((n_active, n_geo_chan), dtype=bool)
        for i, snap_idx in enumerate(active_indices):
            p = None if pol_at_slot is None else int(pol_at_slot[snap_idx])
            cw = cals[p] if p in cals else cals[None]
            w_desc, flags_desc = _cal_descending(cw)
            if w_desc.shape[1] != n_geo_chan:
                raise ValueError(
                    f"Channel count mismatch: geo has {n_geo_chan}, "
                    f"cal has {w_desc.shape[1]}"
                )
            aid = int(ids_at_slot[snap_idx])
            matches = np.where(np.asarray(cw.ant_ids).astype(int) == aid)[0]
            what = "" if p is None else f" pol {p}"
            if len(matches) == 0:
                raise ValueError(
                    f"Active antenna {aid}{what} (snap_input_idx={snap_idx}) "
                    f"not found in cal weights ant_ids="
                    f"{np.asarray(cw.ant_ids).astype(int).tolist()}"
                )
            if len(matches) > 1:
                raise ValueError(
                    f"Cal weights{what} have {len(matches)} entries for "
                    f"antenna_id={aid}; expected exactly one."
                )
            cal_aligned[i] = w_desc[matches[0]]
            good[i] = flags_desc

        if geo_fallback:
            # Flagged channels keep the geometric weight.
            factor = np.where(good, cal_aligned, 1.0)
        else:
            factor = np.where(good, cal_aligned, 0.0)
        return geo_weights * factor[np.newaxis, :, :].astype(np.complex64)

    def compute_int8_weights(
        self,
        pointings: Optional[List[StationaryPointing]] = None,
        scale_factor: float = 127.0,
        cal_weights: Optional['CalibrationWeights'] = None,
        geo_fallback: bool = False,
    ) -> Int8StationaryWeights:
        """
        Compute int8-quantized stationary beamformer weights.

        Processing steps:
        1. Compute complex64 geometric weights for active antennas
        1.5. (Optional) Combine with calibration weights
        2. Expand to the SNAP-slot axis (inactive = 0)
        3. Place each slot on the CB (pol, antenna) axes; a layout without
           a pol column gets the same weights on both pols
        4. Quantize to int8

        Parameters
        ----------
        pointings : List[StationaryPointing], optional
            Beam pointing directions. If None, uses TRANSIT_SURVEY_BEAMS.
        scale_factor : float
            Scale factor for quantization. Default is 127.0.
        cal_weights : CalibrationWeights or dict, optional
            Delay calibration weights; ``{pol: CalibrationWeights}`` for a
            dual-pol layout. If provided, combined with geometric weights
            before quantization. Flagged channels are zeroed out unless
            geo_fallback is True.
        geo_fallback : bool
            If True, use geometric-only weights on channels where calibration
            is flagged, instead of zeroing them. Default is False.

        Returns
        -------
        Int8StationaryWeights
            Quantized weights ready for SNAP hardware.
        """
        if pointings is None:
            pointings = TRANSIT_SURVEY_BEAMS

        # Step 1: Compute complex64 weights for active antennas
        stationary = self._beamformer.compute_stationary_weights(
            pointings=pointings,
            mode=BeamMode.COHERENT,
        )
        # Shape: (n_beams, n_active_ant, n_chan)
        active_weights = stationary.weights

        # Step 1.5: Combine with calibration weights if provided
        if cal_weights is not None:
            active_weights = self._apply_calibration_weights(
                active_weights, cal_weights, geo_fallback=geo_fallback,
            )

        n_beams = len(pointings)
        n_chan = self.freq_config.n_chan
        n_slots = len(self.array_config.positions_enu)

        # Step 2: Expand to n_slots SNAP-input slots (inactive = 0).
        # active_indices already returns snap_input_idx values, so this
        # writes the geometric weights directly into F-engine order without
        # a separate reorder step. n_slots is the full CAsMan slot
        # count (n_snaps * n_adc = 72 for the current 6×12 hardware).
        weights_snap_order = np.zeros((n_beams, n_slots, n_chan), dtype=np.complex64)
        active_indices = self.array_config.active_indices
        for i, snap_idx in enumerate(active_indices):
            weights_snap_order[:, snap_idx, :] = active_weights[:, i, :]

        # Step 3: SNAP slots -> CB (pol, antenna) axes, then int8.
        weights_cb = _to_cb_antenna_axis(weights_snap_order,
                                         self.array_config.cb_slots,
                                         self.array_config.pol)
        weights_int8 = _pack_int8(weights_cb, scale_factor)

        # Frequencies in native descending order (high-to-low, matching SNAP hardware)
        frequencies_hz = self.freq_config.get_frequencies_hz()

        return Int8StationaryWeights(
            weights_int8=weights_int8,
            pointings=pointings,
            frequencies_hz=frequencies_hz,
            array_config=self.array_config,
            freq_config=self.freq_config,
            scale_factor=scale_factor,
        )

    def __repr__(self) -> str:
        parts = [f"array={self.array_config}", f"freq={self.freq_config}"]
        if self.output_array_config is not self.array_config:
            parts.append(f"output_array={self.output_array_config}")
        return f"SnapWeightsGenerator({', '.join(parts)})"


@dataclass
class CombinedWeights:
    """
    Container for combined geometric + calibration beamformer weights.

    Holds complex64 weights in SNAP input order, ready for beamforming.
    Self-contained result with all metadata needed for file I/O and analysis.

    Attributes
    ----------
    weights : np.ndarray
        (n_beams, n_slots, n_chan) complex64 weights in SNAP input order.
        ``n_slots`` = ``n_snaps * n_adc`` (72 for current 6×12 hardware).
    frequencies_hz : np.ndarray
        (n_chan,) float64 channel frequencies in Hz.
    flags : np.ndarray
        (n_chan,) bool, True = good channel.
    pointings : List[StationaryPointing]
        Beam pointing directions.
    array_config : Array64Config
        Layout used for geometric weight computation (antenna positions).
    output_array_config : Array64Config
        Layout used for SNAP input ordering.
    freq_config : FrequencyConfig
        Frequency configuration.
    cal_weights : CalibrationWeights, dict or None
        Calibration weights used (``{pol: CalibrationWeights}`` for a
        dual-pol layout), or None if geometric only.
    freq_order : str
        Frequency axis order: "descending" or "ascending".
    """
    weights: np.ndarray
    frequencies_hz: np.ndarray
    flags: np.ndarray
    pointings: List[StationaryPointing]
    array_config: Array64Config
    output_array_config: Array64Config
    freq_config: FrequencyConfig
    cal_weights: Optional[CalibrationWeights]
    freq_order: str = "descending"

    @property
    def n_beams(self) -> int:
        return len(self.pointings)

    @property
    def n_channels(self) -> int:
        return len(self.frequencies_hz)

    @property
    def n_good_channels(self) -> int:
        return int(np.sum(self.flags))

    def __repr__(self) -> str:
        if self.cal_weights is None:
            cal_str = "geo-only"
        elif isinstance(self.cal_weights, dict):
            cal_str = "cal=" + ",".join(f"pol{p}:{c.source}"
                                        for p, c in self.cal_weights.items())
        else:
            cal_str = f"cal={self.cal_weights.source}"
        return (
            f"CombinedWeights(n_beams={self.n_beams}, n_chan={self.n_channels}, "
            f"good_chan={self.n_good_channels}, {cal_str}, "
            f"freq_order={self.freq_order!r})"
        )

    def to_int8(self, scale_factor: float = 127.0) -> "Int8StationaryWeights":
        """Quantize the complex64 weights to int8 in SNAP F-engine layout.

        Reshapes ``(n_beams, n_slots, n_chan)`` complex64 to the CB wire
        format ``(2, n_chan, 2, n_beams, n_cb)`` int8: axes are
        ``(real/imag, channel, polarization, beam, CB antenna slot)``. Each
        SNAP slot goes to its pol and CB slot (``Array64Config.cb_slots``,
        ``Array64Config.pol``). A layout without a pol column gets the same
        weights on both pols.

        Channels are stored in descending frequency order (the SNAP
        native order). If ``self.freq_order == "ascending"`` the
        weights are flipped along the channel axis on the way out so
        the output file is always SNAP-native.
        """
        w = self.weights                              # (n_beams, n_slots, n_chan)
        if self.freq_order == "ascending":
            w = w[:, :, ::-1]
        w = _to_cb_antenna_axis(w, self.array_config.cb_slots,
                                self.array_config.pol)
        weights_int8 = _pack_int8(w, scale_factor)

        # Frequencies in descending order (native SNAP).
        freqs = self.frequencies_hz
        if self.freq_order == "ascending":
            freqs = freqs[::-1]

        return Int8StationaryWeights(
            weights_int8=weights_int8,
            pointings=self.pointings,
            frequencies_hz=freqs,
            array_config=self.array_config,
            freq_config=self.freq_config,
            scale_factor=scale_factor,
        )


def generate_combined_weights(
    pointing,
    array_config: Array64Config,
    cal_weights: Optional[CalibrationWeights] = None,
    output_array_config: Optional[Array64Config] = None,
    freq_config: Optional[FrequencyConfig] = None,
    freq_order: str = "descending",
) -> CombinedWeights:
    """
    Generate combined geometric + calibration beamformer weights.

    Computes complex64 weights that combine geometric steering phases with
    optional SVD-derived delay calibration corrections. Returns weights in
    SNAP input order, ready for beamforming.

    Parameters
    ----------
    pointing : StationaryPointing or List[StationaryPointing]
        Beam pointing direction(s).
    array_config : Array64Config
        Antenna layout used for geometric weight computation (positions).
    cal_weights : CalibrationWeights or dict, optional
        Delay calibration weights; ``{pol: CalibrationWeights}`` for a
        layout whose active slots carry both pols. If provided, combined
        with geometric weights. Flagged channels are zeroed out.
    output_array_config : Array64Config, optional
        Layout used for SNAP input ordering. Defaults to array_config.
        Use this when the calibration data was taken with a different SNAP
        board assignment than the current beamformer.
    freq_config : FrequencyConfig, optional
        Frequency configuration. Defaults to CASM 3072-channel setup.
    freq_order : str
        Output frequency ordering: "descending" (default, 469->375 MHz)
        or "ascending" (375->469 MHz).

    Returns
    -------
    CombinedWeights
        Combined weights with full metadata.
    """
    # Wrap single pointing in list
    if isinstance(pointing, StationaryPointing):
        pointings = [pointing]
    else:
        pointings = list(pointing)

    if output_array_config is None:
        output_array_config = array_config
    if freq_config is None:
        freq_config = FrequencyConfig()

    gen = SnapWeightsGenerator(
        array_config, freq_config=freq_config,
        output_array_config=output_array_config,
    )

    # Step 1: geometric weights for active antennas (descending freq)
    stationary = gen._beamformer.compute_stationary_weights(
        pointings=pointings, mode=BeamMode.COHERENT,
    )
    active_weights = stationary.weights  # (n_beams, n_active, n_chan)

    # Step 2: apply calibration if provided
    if cal_weights is not None:
        active_weights = gen._apply_calibration_weights(active_weights, cal_weights)

    n_beams = len(pointings)
    n_chan = freq_config.n_chan
    active_indices = array_config.active_indices
    n_slots = len(array_config.positions_enu)

    # Step 3: expand to n_slots SNAP-input slots (active_indices ARE
    # snap_input_idx values, so no separate reorder pass needed).
    # n_slots is the full CAsMan slot count (n_snaps * n_adc = 72 for
    # the current 6×12 hardware).
    weights_snap = np.zeros((n_beams, n_slots, n_chan), dtype=np.complex64)
    for i, snap_idx in enumerate(active_indices):
        weights_snap[:, snap_idx, :] = active_weights[:, i, :]

    # Step 5: build frequencies (descending, matching geo convention)
    frequencies_hz = freq_config.get_frequencies_hz()  # descending

    # Step 6: build flags (descending; good only where every pol's cal solved)
    flags = np.ones(n_chan, dtype=bool)
    if cal_weights is not None:
        flags = _merged_flags_desc(cal_weights, array_config).copy()

    # Step 7: flip to ascending if requested
    actual_order = "descending"
    if freq_order == "ascending":
        weights_snap = weights_snap[:, :, ::-1]
        frequencies_hz = frequencies_hz[::-1]
        flags = flags[::-1]
        actual_order = "ascending"

    return CombinedWeights(
        weights=weights_snap,
        frequencies_hz=frequencies_hz,
        flags=flags,
        pointings=pointings,
        array_config=array_config,
        output_array_config=output_array_config,
        freq_config=freq_config,
        cal_weights=cal_weights,
        freq_order=actual_order,
    )


def generate_beam_grid(
    n_beams: Optional[int] = None,
    spacing_deg: float = 15.0,
    alt_min_deg: float = 30.0,
    alt_max_deg: float = 90.0,
    az_min_deg: float = 0.0,
    az_max_deg: float = 360.0,
    positions_enu: Optional[np.ndarray] = None,
    array_config: Optional['Array64Config'] = None,
    freq_hz: Optional[float] = None,
) -> List[StationaryPointing]:
    """
    Generate a grid of beam pointings covering the sky.

    The grid is generated with spacing in altitude and azimuth adjusted at
    each altitude to maintain roughly uniform sky coverage. Supports both
    isotropic and elliptical (array-aware) beam spacing.

    Parameters
    ----------
    n_beams : int, optional
        Target number of beams. If specified, spacing is scaled
        automatically to achieve approximately this many beams.
    spacing_deg : float
        Isotropic beam spacing in degrees (default: 15.0). Ignored if
        n_beams is specified or if array positions are provided.
    alt_min_deg : float
        Minimum altitude in degrees (default: 30.0).
    alt_max_deg : float
        Maximum altitude in degrees (default: 90.0).
    az_min_deg : float
        Minimum azimuth in degrees (default: 0.0).
    az_max_deg : float
        Maximum azimuth in degrees (default: 360.0).
    positions_enu : np.ndarray, optional
        Antenna positions in ENU coordinates, shape (n_ant, 3). If provided,
        auto-computes elliptical spacing from beam FWHM (lambda/D per axis).
    array_config : Array64Config, optional
        Array configuration. If provided, uses its active positions for
        FWHM computation. Overrides ``positions_enu``.
    freq_hz : float, optional
        Reference frequency in Hz for FWHM computation (default: 437.5 MHz).
        Only used when positions are provided.

    Returns
    -------
    List[StationaryPointing]
        List of beam pointings.

    Examples
    --------
    >>> beams = generate_beam_grid(n_beams=8)  # ~8 beams
    >>> beams = generate_beam_grid(spacing_deg=20)  # 20 deg spacing
    >>> beams = generate_beam_grid(n_beams=16, alt_min_deg=45)  # 16 beams above 45 deg
    >>> # Array-aware elliptical spacing:
    >>> from bf_weights_generator.snap_weights import Array64Config
    >>> arr = Array64Config.from_csv("layout.csv")
    >>> beams = generate_beam_grid(array_config=arr)
    """
    # Determine per-axis spacing from array positions if provided
    if array_config is not None:
        pos = array_config.active_positions
        spacing_ew, spacing_ns = compute_beam_fwhm(pos, freq_hz=freq_hz)
    elif positions_enu is not None:
        spacing_ew, spacing_ns = compute_beam_fwhm(positions_enu, freq_hz=freq_hz)
    else:
        spacing_ew = spacing_deg
        spacing_ns = spacing_deg

    # If n_beams specified, estimate scaling to achieve target count
    if n_beams is not None:
        alt_min_rad = np.deg2rad(alt_min_deg)
        alt_max_rad = np.deg2rad(alt_max_deg)
        solid_angle = 2 * np.pi * (np.sin(alt_max_rad) - np.sin(alt_min_rad))
        beam_area = np.deg2rad(spacing_ew) * np.deg2rad(spacing_ns)
        if beam_area > 0:
            estimated_n = solid_angle / beam_area
        else:
            estimated_n = 1

        if n_beams > 1 and estimated_n > 0:
            scale = np.sqrt(estimated_n / n_beams)
            spacing_ew = spacing_ew * scale
            spacing_ns = spacing_ns * scale
            # Clamp to reasonable range
            spacing_ew = max(0.5, min(60.0, spacing_ew))
            spacing_ns = max(0.5, min(60.0, spacing_ns))

    pointings = []
    beam_idx = 0

    # Generate altitude levels (N-S spacing controls altitude step)
    alt_values = np.arange(alt_min_deg, alt_max_deg + spacing_ns / 2, spacing_ns)

    for alt in alt_values:
        if alt > 90.0:
            alt = 90.0

        # At higher altitudes, the azimuth circle is smaller
        # Adjust number of azimuth points to maintain ~uniform spacing
        if alt >= 89.0:
            # Near zenith, just one beam
            az_values = [0.0]
        else:
            # Circumference at this altitude: 2π * cos(alt)
            # Number of beams: circumference / spacing_ew
            cos_alt = np.cos(np.deg2rad(alt))
            az_spacing = spacing_ew / cos_alt if cos_alt > 0.1 else 360.0

            # Handle partial azimuth range
            az_range = az_max_deg - az_min_deg
            if az_range >= 360.0:
                n_az = max(1, int(np.round(360.0 / az_spacing)))
                az_values = np.linspace(0, 360, n_az, endpoint=False)
            else:
                n_az = max(1, int(np.ceil(az_range / az_spacing)))
                az_values = np.linspace(az_min_deg, az_max_deg, n_az)

        for az in az_values:
            pointing = StationaryPointing(
                alt_deg=float(alt),
                az_deg=float(az) % 360.0,
                name=f"beam_{beam_idx:03d}"
            )
            pointings.append(pointing)
            beam_idx += 1

    # If n_beams was specified and we overshot, trim to closest match
    if n_beams is not None and len(pointings) > n_beams:
        # Keep beams closest to zenith (highest altitude first)
        pointings.sort(key=lambda p: -p.alt_deg)
        pointings = pointings[:n_beams]
        # Re-sort by altitude then azimuth for consistent ordering
        pointings.sort(key=lambda p: (-p.alt_deg, p.az_deg))
        # Rename beams
        for i, p in enumerate(pointings):
            p.name = f"beam_{i:03d}"

    return pointings


def parse_beams_arg(beams_str: str) -> List[StationaryPointing]:
    """
    Parse beam specification string into list of StationaryPointing.

    Formats:
    - "transit": Use TRANSIT_SURVEY_BEAMS (8 beams)
    - "zenith": Single zenith beam
    - "alt:az,alt:az,...": Custom beams with alt:az pairs

    Parameters
    ----------
    beams_str : str
        Beam specification string.

    Returns
    -------
    List[StationaryPointing]
        List of beam pointings.

    Examples
    --------
    >>> parse_beams_arg("transit")  # 8 transit survey beams
    >>> parse_beams_arg("zenith")  # Single zenith beam
    >>> parse_beams_arg("90:0,70:0,70:90")  # Custom: zenith + 2 at 70deg
    """
    beams_str = beams_str.strip().lower()

    if beams_str == "transit":
        return list(TRANSIT_SURVEY_BEAMS)  # Return a copy

    if beams_str == "zenith":
        return [StationaryPointing(alt_deg=90.0, az_deg=0.0, name="zenith")]

    # Parse custom format: alt:az,alt:az,...
    pointings = []
    for i, pair in enumerate(beams_str.split(",")):
        pair = pair.strip()
        if ":" in pair:
            alt_str, az_str = pair.split(":")
            alt = float(alt_str)
            az = float(az_str)
            pointings.append(
                StationaryPointing(alt_deg=alt, az_deg=az, name=f"beam_{i}")
            )
        else:
            raise ValueError(f"Invalid beam format: '{pair}'. Expected 'alt:az'")

    return pointings
