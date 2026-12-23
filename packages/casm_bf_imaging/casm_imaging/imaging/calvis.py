"""Calibrated cross-baseline extraction, derived from the layout.

One object owns the mapping from "flat correlator baseline dump" to
"calibrated cross-baselines of the active antennas": which flat indices
to slice, which to conjugate, the ENU baseline vectors, and the
per-baseline cal factors. Everything derives from ``AntennaMapping``
and ``VisibilityFormat``. The code derives antenna counts, input counts and
slot numbers from the mapping and format. As the array grows, update the
mapping and format.

Typical use::

    bs = BaselineSet.build(cal_h5="cal.h5", min_baseline_m=5.0)
    vis, freq_hz = bs.extract(data)          # (T, F, B) calibrated
    vis, freq_hz = condition(vis, freq_hz, normalize_bandpass=True,
                             freq_avg=32)

``image_around_source`` predates this module and still carries its own
copy of the same steps; consolidating it onto BaselineSet is on the
refactor roadmap.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class BaselineSet:
    """Active-antenna cross-baselines with their cal factors.

    Attributes
    ----------
    antenna_ids : list[int]
        Active antenna IDs, sorted; index space for ``pairs``.
    pairs : list[tuple[int, int]]
        Index pairs (i, j), i < j, into ``antenna_ids`` after any
        baseline-length cut.
    baselines_enu : ndarray, shape (n_baseline, 3)
        ``pos[j] - pos[i]`` in ENU meters.
    flat_index : ndarray of int
        Position of each pair in the correlator's flat-triu dump.
    conjugate : ndarray of bool
        True where packet order is reversed relative to (i, j), so the
        dumped visibility must be conjugated.
    cal_pair : ndarray, shape (n_baseline, n_chan), complex
        ``cal_i * conj(cal_j)`` per baseline, ascending frequency.
        All-ones when built without a cal file.
    """

    antenna_ids: list
    pairs: list
    baselines_enu: np.ndarray
    flat_index: np.ndarray
    conjugate: np.ndarray
    cal_pair: np.ndarray
    n_inputs: int = field(repr=False, default=0)

    @classmethod
    def build(cls, *, cal_h5=None, ant=None, inactive_antennas=(),
              fmt="layout_64ant", min_baseline_m: float = 0.0) -> "BaselineSet":
        """Derive everything from the canonical layout + format.

        Parameters
        ----------
        cal_h5 : path-like or CalibrationWeights, optional
            Per-antenna cal from ``casm_calibrator.save_calibration``.
            None -> unit cal (raw visibilities).
        ant : AntennaMapping, optional
            Defaults to the canonical ``AntennaMapping.load()``.
        inactive_antennas : iterable of int
            Antenna IDs to drop on top of the mapping's own flags.
        fmt : str or VisibilityFormat
            Supplies the correlator input count for flat-triu indexing.
        min_baseline_m : float
            Drop baselines shorter than this (meters).
        """
        from casm_io.correlator import AntennaMapping, load_format
        from casm_io.correlator.baselines import triu_flat_index

        fmt_obj = load_format(fmt) if isinstance(fmt, str) else fmt
        if ant is None:
            ant = AntennaMapping.load()
        if inactive_antennas:
            ant = ant.with_inactive(list(inactive_antennas))
        active = sorted(ant.active_antennas())
        if len(active) < 2:
            raise ValueError(f"need >=2 active antennas, got {len(active)}")

        df = ant.dataframe
        pos = np.array([df.loc[df["antenna_id"] == a, ["x_m", "y_m", "z_m"]]
                        .values[0] for a in active], float)
        pkt = np.array([int(ant.packet_index(a)) for a in active])

        pairs = [(i, j) for i in range(len(active))
                 for j in range(i + 1, len(active))
                 if np.linalg.norm(pos[j] - pos[i]) >= min_baseline_m]
        if not pairs:
            raise ValueError(
                f"min_baseline_m={min_baseline_m} leaves no baselines")

        n_inputs = fmt_obj.nsig
        flat_index = np.empty(len(pairs), dtype=np.int64)
        conjugate = np.zeros(len(pairs), dtype=bool)
        for k, (i, j) in enumerate(pairs):
            p_i, p_j = int(pkt[i]), int(pkt[j])
            lo, hi = (p_i, p_j) if p_i <= p_j else (p_j, p_i)
            flat_index[k] = triu_flat_index(n_inputs, lo, hi)
            conjugate[k] = p_i > p_j

        cal_pair = cls._cal_pair(cal_h5, active, pairs, fmt_obj.nchan)

        return cls(
            antenna_ids=active,
            pairs=pairs,
            baselines_enu=np.array([pos[j] - pos[i] for i, j in pairs]),
            flat_index=flat_index,
            conjugate=conjugate,
            cal_pair=cal_pair,
            n_inputs=n_inputs,
        )

    @staticmethod
    def _cal_pair(cal_h5, active, pairs, nchan):
        if cal_h5 is None:
            return np.ones((len(pairs), nchan), dtype=np.complex64)
        from bf_weights_generator import load_calibration_weights, CalibrationWeights
        cal = (cal_h5 if isinstance(cal_h5, CalibrationWeights)
               else load_calibration_weights(str(cal_h5)))
        w = np.asarray(cal.weights)
        if np.asarray(cal.frequencies_hz)[0] > np.asarray(cal.frequencies_hz)[-1]:
            w = w[:, ::-1]                                # force ascending
        row = {int(a): i for i, a in enumerate(cal.ant_ids)}
        missing = [a for a in active if a not in row]
        if missing:
            raise ValueError(f"cal file missing antennas {missing}")
        per_ant = np.array([w[row[a]] for a in active])   # (A, n_chan)
        i_idx = np.array([i for i, j in pairs])
        j_idx = np.array([j for i, j in pairs])
        return per_ant[i_idx] * np.conj(per_ant[j_idx])

    def extract(self, data, subtract_static=None):
        """Calibrated cross-baseline visibilities from a read.

        Parameters
        ----------
        data : mapping
            ``read_visibilities`` result with ASCENDING frequency order
            (``freq_order="ascending"``); needs ``vis`` (T, F, n_bl_flat)
            and ``freq_mhz``.
        subtract_static : ndarray, optional
            Off-source template ``(n_chan, n_bl_flat)`` in native
            DESCENDING order (as saved by ``build_static_visibility``);
            flipped internally.

        Returns
        -------
        (vis, freq_hz)
            vis is (T, F, n_baseline) complex64 with cal applied.
        """
        vis_full = np.asarray(data["vis"])
        freq_mhz = np.asarray(data["freq_mhz"])
        if freq_mhz.size > 1 and freq_mhz[0] > freq_mhz[-1]:
            raise ValueError("extract() expects an ascending-frequency read")

        if subtract_static is not None:
            static = np.asarray(subtract_static)[::-1, :]  # to ascending
            vis_full = vis_full - np.where(
                np.isfinite(static), static, 0.0
            ).astype(vis_full.dtype)[None, :, :]

        vis = vis_full[:, :, self.flat_index].astype(np.complex64)
        if self.conjugate.any():
            vis[:, :, self.conjugate] = np.conj(vis[:, :, self.conjugate])
        vis *= self.cal_pair.T[None, :, :].astype(np.complex64)
        return vis, freq_mhz * 1e6


def condition(vis, freq_hz, *, normalize_bandpass=False, freq_avg=1):
    """Post-cal conditioning shared by the imagers.

    ``normalize_bandpass`` divides each (channel, baseline) by its
    median |V| over time (unit vote per measurement). ``freq_avg``
    block-averages adjacent channels, evaluating downstream phases at
    each block's mean frequency, which is lossless while the phase is ~linear
    across a block (a few hundredths of a radian at 32 channels on
    <=21 m baselines).
    """
    vis = np.asarray(vis)
    if normalize_bandpass:
        mag = np.nanmedian(np.abs(vis), axis=0, keepdims=True)
        vis = vis / np.where(mag > 0, mag, 1.0)
    if freq_avg > 1:
        n_time, n_freq, n_bl = vis.shape
        n_blocks = n_freq // freq_avg
        keep = n_blocks * freq_avg
        vis = vis[:, :keep, :].reshape(
            n_time, n_blocks, freq_avg, n_bl).mean(axis=2)
        freq_hz = np.asarray(freq_hz)[:keep].reshape(
            n_blocks, freq_avg).mean(axis=1)
    return vis.astype(np.complex64), np.asarray(freq_hz)
