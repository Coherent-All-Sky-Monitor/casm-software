"""Beam-grid generation from the exact array-factor response.

Places n_beams stationary pointings by greedy max-coverage of the
band-averaged exact array-factor response of the ACTIVE antenna set, so the
grid adapts automatically when antennas come online or drop out. Built after
the 2026-08-20 finding (casm-wiki beam-grid-coverage.md) that the deployed
alt-20-90 grid, made by lattice spacing plus a lowest-512 altitude trim,
left a zenith cap: top row at alt 85.07 and best-beam response 0.28-0.55
above alt 83.

The response model is the one validated in plot_transit.array_factor_response:

    R(s_b, s) = mean_f | mean_a exp(i 2 pi f r_a . (s_b - s) / c) |^2

with r_a the active ENU positions. A phase-only calibration cancels, so this
is the response the beamformer actually has. The per-antenna element beam is
common to all synthesized beams and is excluded.

The 16-antenna dark lanes at response 0.33-0.40 are set by the sidelobe
pattern, not by pointing density; this generator does not try to remove them,
it only avoids adding pointing-density holes on top of them.
"""

from __future__ import annotations

import heapq
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .weights import StationaryPointing

C_M_S = 299792458.0


def _altaz_lattice(alt_min_deg: float, alt_max_deg: float,
                   step_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Quasi-uniform alt-az lattice: rows step_deg apart in altitude, az
    points step_deg/cos(alt) apart along each row, single point at alt 90.
    Returns (alt_deg, az_deg) 1-D arrays."""
    alts, azs = [], []
    for alt in np.arange(alt_min_deg, alt_max_deg + 1e-9, step_deg):
        alt = min(alt, 90.0)
        cos_alt = np.cos(np.deg2rad(alt))
        if alt >= 90.0 - 1e-9 or cos_alt < 1e-3:
            alts.append(90.0)
            azs.append(0.0)
            continue
        n_az = max(1, int(round(360.0 * cos_alt / step_deg)))
        row_az = np.linspace(0.0, 360.0, n_az, endpoint=False)
        alts.extend([alt] * n_az)
        azs.extend(row_az.tolist())
    if alts[-1] < 90.0 and alt_max_deg >= 90.0 - 1e-9:
        alts.append(90.0)
        azs.append(0.0)
    return np.asarray(alts, dtype=np.float64), np.asarray(azs, dtype=np.float64)


def _lattice_weights(alt_deg: np.ndarray) -> np.ndarray:
    """Per-point solid-angle weights for an _altaz_lattice sky grid.

    The lattice already has row point counts proportional to cos(alt), so
    the solid angle per point is cos(alt)/n_row, which is nearly uniform.
    Weighting by cos(alt) alone would count the density twice and suppress
    high altitudes, which is exactly the zenith-cap failure mode this
    generator exists to remove.
    """
    w = np.empty(len(alt_deg))
    for a in np.unique(alt_deg):
        m = alt_deg == a
        w[m] = np.cos(np.deg2rad(min(a, 89.75))) / m.sum()
    w /= w.sum()
    return w.astype(np.float32)


def _unit_enu(alt_deg, az_deg):
    a = np.deg2rad(alt_deg)
    z = np.deg2rad(az_deg)
    return np.stack([np.cos(a) * np.sin(z), np.cos(a) * np.cos(z),
                     np.sin(a)], axis=-1)


def response_matrix(positions_enu: np.ndarray,
                    freqs_hz: Sequence[float],
                    sky_alt: np.ndarray, sky_az: np.ndarray,
                    beam_alt: np.ndarray, beam_az: np.ndarray,
                    n_freq: int = 12,
                    chunk_rows: int = 4096) -> np.ndarray:
    """Band-averaged exact array-factor response R[sky, beam], float32.

    Matmul factorization per frequency f with k = 2 pi f / c:
    E_sky = exp(-i k S_sky r^T), E_beam = exp(+i k S_beam r^T),
    M = E_sky @ E_beam.conj().T / n_ant, accumulate |M|^2 over n_freq
    frequencies spanning freqs_hz. complex64 throughout, chunked over sky
    rows so the peak temporary stays around chunk_rows x n_beam complex64.
    """
    r = np.asarray(positions_enu, dtype=np.float64)
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    fs = np.linspace(freqs_hz.min(), freqs_hz.max(), n_freq)
    n_ant = r.shape[0]

    s_sky = _unit_enu(sky_alt, sky_az)      # (Ns, 3)
    s_bm = _unit_enu(beam_alt, beam_az)     # (Nb, 3)
    proj_sky = (s_sky @ r.T)                # (Ns, n_ant) metres
    proj_bm = (s_bm @ r.T)                  # (Nb, n_ant)

    out = np.zeros((len(sky_alt), len(beam_alt)), dtype=np.float32)
    for i0 in range(0, len(sky_alt), chunk_rows):
        sl = slice(i0, min(i0 + chunk_rows, len(sky_alt)))
        for f in fs:
            k = 2.0 * np.pi * f / C_M_S
            e_sky = np.exp(-1j * k * proj_sky[sl]).astype(np.complex64)
            e_bm = np.exp(1j * k * proj_bm).astype(np.complex64)
            m = e_sky @ e_bm.conj().T
            out[sl] += (np.abs(m) ** 2).astype(np.float32)
    out /= np.float32(n_freq * n_ant * n_ant)
    return out


def generate_beam_grid_exact(
    positions_enu: np.ndarray,
    freqs_hz: Sequence[float],
    n_beams: int = 512,
    alt_min_deg: float = 20.0,
    criterion: str = "rate",
    sky_step_deg: float = 1.0,
    cand_step_deg: float = 1.0,
    n_freq: int = 12,
    rate_exponent: float = 1.5,
    min_percentile: float = 1.0,
    floor_level: float = 0.65,
    floor_weight: float = 0.0,
    verbose: bool = True,
) -> List[StationaryPointing]:
    """Greedy max-coverage beam grid from the exact array-factor response.

    Candidate pointings are a dense alt-az lattice from alt_min_deg up to AND
    INCLUDING alt 90 (no zenith cap by construction). At each step the
    candidate that most improves the chosen coverage criterion of the
    solid-angle-weighted sky grid is added, until n_beams pointings.

    Parameters
    ----------
    positions_enu : (n_ant, 3) array
        ENU positions of the ACTIVE antennas only. The grid is exact for
        this set; regenerate when the active set changes.
    freqs_hz : array-like
        Band edges are taken from min/max; n_freq frequencies spanning them
        are averaged.
    n_beams : int
        Number of pointings returned.
    alt_min_deg : float
        Lower altitude bound for both sky grid and candidates.
    criterion : {"rate", "min"}
        "rate": each step maximizes the gain in
        sum(w * best_response**rate_exponent), the Euclidean FRB-rate
        efficiency (exponent 1.5). Submodular, so lazy greedy is exact.
        "min": each step maximizes the weighted min_percentile-th percentile
        of best response, evaluated exactly on a shortlist of the best rate
        candidates (the percentile objective is not submodular, so this is a
        heuristic; the shortlist keeps it cheap).
    sky_step_deg, cand_step_deg : float
        Sky-grid and candidate-lattice spacing.
    n_freq : int
        Frequencies averaged across the band.
    floor_level, floor_weight : float
        Optional saturating tail term: the per-point utility becomes
        x**p + floor_weight * min(x, floor_level)**p, which spends extra
        beams raising under-covered sky up to floor_level. floor_weight=0
        (default) is the pure rate criterion, which already has no zenith
        cap; floor_weight around 5-20 trades about 0.01 of rate efficiency
        for a worst point near the 16-antenna lane floor (0.46 vs 0.41 on
        the 2026-08-20 geometry). Both terms are monotone per sky point, so
        the objective stays submodular and lazy greedy stays exact.

    Returns
    -------
    List[StationaryPointing]
        Same objects generate_beam_grid_altaz returns, so
        generate_combined_weights consumes them unchanged. Sorted by
        (altitude, azimuth) for a stable file order.

    Notes
    -----
    Available to the canonical recipe via grid_mode="exact"
    (make_cal_and_weights); NOT the default there. Recommended for the next
    all-sky build: on the 16-antenna Aug-20 geometry it beats the deployed
    lattice grid on rate efficiency, worst point and zenith coverage
    (tests/test_exact_grid.py).
    """
    if criterion not in ("rate", "min"):
        raise ValueError(f"criterion must be 'rate' or 'min', got {criterion!r}")
    positions_enu = np.asarray(positions_enu, dtype=np.float64)
    if positions_enu.ndim != 2 or positions_enu.shape[1] != 3:
        raise ValueError("positions_enu must be (n_ant, 3)")

    t0 = time.time()
    # Sky grid: cell centres, weights cos(alt) (solid angle per cell).
    sky_alt, sky_az = _altaz_lattice(alt_min_deg + sky_step_deg / 2.0,
                                     90.0 - sky_step_deg / 2.0, sky_step_deg)
    w = _lattice_weights(sky_alt)
    cand_alt, cand_az = _altaz_lattice(alt_min_deg, 90.0, cand_step_deg)
    if len(cand_alt) < n_beams:
        raise ValueError(f"only {len(cand_alt)} candidates for {n_beams} "
                         f"beams; reduce cand_step_deg")

    R = response_matrix(positions_enu, freqs_hz, sky_alt, sky_az,
                        cand_alt, cand_az, n_freq=n_freq)
    t_R = time.time() - t0
    if verbose:
        print(f"  exact grid: R[{R.shape[0]} sky x {R.shape[1]} cand] "
              f"({R.nbytes/1e9:.2f} GB) in {t_R:.1f} s", flush=True)

    RT = np.ascontiguousarray(R.T)          # (Ncand, Nsky)
    best = np.zeros(R.shape[0], dtype=np.float32)
    chosen: List[int] = []
    p = rate_exponent

    def util(x):
        u = x ** p
        if floor_weight > 0.0:
            u = u + floor_weight * np.minimum(x, floor_level) ** p
        return u

    ubest = util(best)

    def rate_gain(c: int) -> float:
        r_ = RT[c]
        m = r_ > best
        if not m.any():
            return 0.0
        return float((w[m] * (util(r_[m]) - ubest[m])).sum())

    # Lazy greedy (CELF). f(S) = sum_s w_s g(max_{c in S} R_sc) with g
    # monotone nondecreasing is monotone submodular for ANY such g (the
    # marginal gain per sky point is max(0, g(R_c) - g(best)), which can
    # only shrink as best grows), so stale upper bounds in the heap are
    # valid and the result equals plain greedy.
    init = (util(RT) * w).sum(axis=1)
    heap = [(-float(init[c]), c) for c in range(RT.shape[0])]
    heapq.heapify(heap)
    taken = np.zeros(RT.shape[0], dtype=bool)

    while len(chosen) < n_beams:
        if criterion == "rate":
            while True:
                neg_g, c = heapq.heappop(heap)
                g = rate_gain(c)
                if not heap or -heap[0][0] <= g + 1e-12:
                    break
                heapq.heappush(heap, (-g, c))
        else:
            # Shortlist by rate gain, then pick the shortlist member that
            # maximizes the weighted low percentile exactly.
            shortlist = []
            spare = []
            while heap and len(shortlist) < 200:
                neg_g, cc = heapq.heappop(heap)
                if taken[cc]:
                    continue
                g = rate_gain(cc)
                shortlist.append((g, cc))
                spare.append((-g, cc))
            for item in spare:
                heapq.heappush(heap, item)
            def wpct(vals):
                o = np.argsort(vals)
                cw = np.cumsum(w[o])
                idx = np.searchsorted(cw, min_percentile / 100.0)
                return float(vals[o[min(idx, len(o) - 1)]])
            best_score, c = -np.inf, shortlist[0][1]
            for g, cc in shortlist:
                sc = wpct(np.maximum(best, RT[cc]))
                if sc > best_score or (sc == best_score and g > 0):
                    best_score, c = sc, cc
        if taken[c]:
            continue
        taken[c] = True
        np.maximum(best, RT[c], out=best)
        ubest = util(best)
        chosen.append(c)

    t_all = time.time() - t0
    if verbose:
        eff = float((w * best.astype(np.float64) ** p).sum())
        print(f"  exact grid: {n_beams} beams greedy in {t_all - t_R:.1f} s "
              f"(total {t_all:.1f} s), rate efficiency {eff:.3f}, "
              f"worst sky point {best.min():.3f}", flush=True)

    idx = sorted(chosen, key=lambda c: (cand_alt[c], cand_az[c]))
    return [StationaryPointing(alt_deg=float(cand_alt[c]),
                               az_deg=float(cand_az[c]),
                               name=f"beam_{k:03d}")
            for k, c in enumerate(idx)]


def coverage_metrics(positions_enu: np.ndarray,
                     freqs_hz: Sequence[float],
                     beam_alt: np.ndarray, beam_az: np.ndarray,
                     alt_min_deg: float = 20.0,
                     sky_step_deg: float = 0.5,
                     n_freq: int = 16,
                     rate_exponent: float = 1.5) -> dict:
    """Best-beam coverage of a pointing set, same model as the wiki
    beam-grid-coverage.md numbers (0.5 deg sky grid, 16 frequencies).

    Returns dict with sky_alt, sky_az, best (per sky point), and scalars:
    rate_eff (solid-angle-weighted mean best**1.5), worst, frac_below_05,
    median_alt_gt83, median_alt_70_80.
    """
    sky_alt, sky_az = _altaz_lattice(alt_min_deg + sky_step_deg / 2.0,
                                     90.0 - sky_step_deg / 2.0, sky_step_deg)
    R = response_matrix(positions_enu, freqs_hz, sky_alt, sky_az,
                        np.asarray(beam_alt), np.asarray(beam_az),
                        n_freq=n_freq)
    best = R.max(axis=1).astype(np.float64)
    w = _lattice_weights(sky_alt).astype(np.float64)
    hi = sky_alt > 83.0
    mid = (sky_alt >= 70.0) & (sky_alt <= 80.0)
    return dict(
        sky_alt=sky_alt, sky_az=sky_az, best=best,
        rate_eff=float((w * best ** rate_exponent).sum()),
        worst=float(best.min()),
        frac_below_05=float(w[best < 0.5].sum()),
        median_alt_gt83=float(np.median(best[hi])) if hi.any() else float("nan"),
        median_alt_70_80=float(np.median(best[mid])) if mid.any() else float("nan"),
    )
