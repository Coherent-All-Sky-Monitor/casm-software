"""Public ``plot_source_transit`` API.

Visualize source tracks through a beam grid stored in a SNAP int8
weights HDF5. Promoted from ``examples/plot_source_transit.py`` (and
its helpers in ``examples/check_source_visibility.py``) so notebooks
can import directly without manipulating ``sys.path``.

Usage in a notebook
-------------------

>>> from bf_weights_generator.plot_transit import plot_source_transit
>>> figs = plot_source_transit(
...     "weights.h5",
...     sources=["sun", "cas-a", "cyg-a"],
...     date="2026-05-07",
...     time_tz="America/Los_Angeles",
...     time_start="06:00", time_end="15:00",
... )

Usage from the CLI
------------------

::

    casm-bf-source-transit weights.h5 \\
        --sources sun cas-a cyg-a \\
        --date 2026-05-07 \\
        --time-tz America/Los_Angeles \\
        --time-start 06:00 --time-end 15:00 \\
        -o /tmp/transit.png
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.time import Time
import astropy.units as u

from bf_weights_generator.config import OVRO_LAT_DEG, OVRO_LON_DEG, OVRO_ALT_M


# Source catalog (kept local so notebooks don't need to know about
# casm_vis_analysis.sources). Mirrors the entries used by the CASM stack;
# 'sun' uses astropy.get_sun, others are J2000 SkyCoords.
KNOWN_SOURCES = {
    "sun":      None,
    "tau-a":    SkyCoord(ra="05h34m31.94s", dec="+22d00m52.2s"),
    "crab":     SkyCoord(ra="05h34m31.94s", dec="+22d00m52.2s"),
    "cas-a":    SkyCoord(ra="23h23m24.00s", dec="+58d48m54.0s"),
    "cyg-a":    SkyCoord(ra="19h59m28.36s", dec="+40d44m02.1s"),
    "vir-a":    SkyCoord(ra="12h30m49.42s", dec="+12d23m28.0s"),
    "b0329+54": SkyCoord(ra="03h32m59.4096s", dec="+54d34m43.329s"),
    # Radio pulsars (J2000, psrcat) for tracking-beam transits.
    "b0531+21": SkyCoord(ra="05h34m31.94s",   dec="+22d00m52.2s"),   # Crab pulsar (= crab/tau-a)
    "b0823+26": SkyCoord(ra="08h26m51.30s",   dec="+26d37m23.88s"),
    "b0950+08": SkyCoord(ra="09h53m09.29s",   dec="+07d55m36.12s"),
    "b1133+16": SkyCoord(ra="11h36m03.21s",   dec="+15d51m03.96s"),
    "b1749-28": SkyCoord(ra="17h52m58.69s",   dec="-28d06m37.3s"),
    "b1929+10": SkyCoord(ra="19h32m13.90s",   dec="+10d59m33.0s"),
}

OVRO_LOCATION = EarthLocation(
    lat=OVRO_LAT_DEG * u.deg,
    lon=OVRO_LON_DEG * u.deg,
    height=OVRO_ALT_M * u.m,
)

SOURCE_COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
]


def _compute_source_track(source_name, start_utc, end_utc, dt_minutes=2.0):
    key = source_name.lower().replace(" ", "-")
    is_sun = key == "sun"
    if not is_sun and key not in KNOWN_SOURCES:
        raise ValueError(
            f"Unknown source: {source_name!r}. "
            f"Known: sun, {', '.join(k for k in KNOWN_SOURCES if k not in ('sun', 'crab'))}"
        )
    t_start = Time(start_utc)
    t_end = Time(end_utc)
    n_steps = max(1, int((t_end - t_start).sec / (dt_minutes * 60)))
    times = t_start + np.linspace(0, (t_end - t_start).sec, n_steps) * u.s
    altaz_frame = AltAz(obstime=times, location=OVRO_LOCATION)
    coords = (get_sun(times) if is_sun else KNOWN_SOURCES[key]).transform_to(altaz_frame)
    return times, coords.alt.deg, coords.az.deg


def _load_beams_from_hdf5(filepath):
    """Read beam alt/az + array geometry from a SNAP int8 weights HDF5."""
    import h5py
    with h5py.File(filepath, "r") as f:
        alt = f["pointings/alt_deg"][:]
        az = f["pointings/az_deg"][:]
        names = json.loads(f["pointings"].attrs["names"])
        positions = f["array_config/positions_enu"][:]
        active = f["array_config/active_mask"][:]

    from bf_weights_generator.config import compute_beam_fwhm
    active_pos = positions[active]
    fwhm_ew, fwhm_ns = compute_beam_fwhm(active_pos)
    return alt, az, names, fwhm_ew, fwhm_ns


def _halfpower_extents(positions_enu, freqs_hz, beam_alt, beam_az,
                       n_freq=12, max_deg=40.0, step_deg=0.25):
    """Per-beam half-power FULL widths (tangential/azimuthal, radial/altitude)
    of the band-averaged exact array factor, in degrees on the sky. Replaces
    the fixed-FWHM ellipse cartoon in the zenithal plot, which ignored the
    1/sin(alt) elongation and per-direction foreshortening and drew
    misleading gaps (operator complaint, 2026-08-20)."""
    C_M_S = 299792458.0
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    fs = np.linspace(freqs_hz.min(), freqs_hz.max(), n_freq)
    off = np.arange(-max_deg, max_deg + step_deg / 2, step_deg)
    i0 = np.argmin(np.abs(off))
    w_tan = np.empty(len(beam_alt))
    w_rad = np.empty(len(beam_alt))
    for i in range(len(beam_alt)):
        s0 = _unit_enu(beam_alt[i], beam_az[i])
        for k, (da, dz) in enumerate(((0.0, 1.0), (1.0, 0.0))):
            ca = np.cos(np.deg2rad(beam_alt[i]))
            az_off = off * dz / max(ca, 1e-3)   # tangential = true angle / cos(alt)
            s = _unit_enu(beam_alt[i] + off * da, beam_az[i] + az_off)
            dproj = (s - s0) @ positions_enu.T
            R = np.zeros(len(off))
            for f_ in fs:
                R += np.abs(np.exp(2j * np.pi * f_ * dproj / C_M_S).mean(axis=1)) ** 2
            R /= len(fs)
            above = R >= 0.5 * R[i0]
            lo = i0
            while lo > 0 and above[lo - 1]:
                lo -= 1
            hi = i0
            while hi < len(off) - 1 and above[hi + 1]:
                hi += 1
            width = off[hi] - off[lo]
            if k == 0:
                w_tan[i] = min(width, 2 * max_deg)
            else:
                w_rad[i] = min(width, 2 * max_deg)
    return w_tan, w_rad


def _check_beam_hits(source_alt, source_az, beam_alt, beam_az,
                     fwhm_ew, fwhm_ns, times):
    """Find every (beam, contiguous-time-interval) the source crosses through."""
    half_ew = fwhm_ew / 2.0
    half_ns = fwhm_ns / 2.0
    hits = []
    for bi in range(len(beam_alt)):
        b_alt = beam_alt[bi]; b_az = beam_az[bi]
        d_alt = source_alt - b_alt
        d_az = ((source_az - b_az + 180) % 360) - 180
        cos_alt = np.cos(np.deg2rad(b_alt))
        d_az_sky = d_az * cos_alt
        r_ew = d_az_sky / half_ew
        r_ns = d_alt / half_ns
        r = np.sqrt(r_ew**2 + r_ns**2)
        in_beam = r < 1.0
        if not np.any(in_beam):
            continue
        idxs = np.where(in_beam)[0]
        splits = np.where(np.diff(idxs) > 1)[0] + 1
        for grp in np.split(idxs, splits):
            i_entry, i_exit = grp[0], grp[-1]
            i_peak = grp[np.argmin(r[grp])]
            hits.append({
                "beam_idx": bi,
                "entry_time": times[i_entry],
                "exit_time": times[i_exit],
                "peak_alt": float(source_alt[i_peak]),
                "peak_az": float(source_az[i_peak]),
                "min_dist_deg": float(r[i_peak] * max(half_ew, half_ns)),
                "duration_min": float((times[i_exit] - times[i_entry]).sec / 60),
            })
    return hits


def _plot_two_panel(sources_data, beam_alt, beam_az, fwhm_ew, fwhm_ns,
                    title, tz, w_tan=None, w_rad=None,
                    positions_enu=None, freqs_hz=None, weights_path=None):
    if w_tan is None:
        w_tan = np.full(len(beam_alt), fwhm_ew)
    if w_rad is None:
        w_rad = np.full(len(beam_alt), fwhm_ns)
    """Render the two-panel figure (zenith projection + alt vs time)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    import matplotlib.colors as mcolors
    import matplotlib.dates as mdates

    fig, (ax_zen, ax_alt) = plt.subplots(1, 2, figsize=(20, 9))

    # ── Left panel: zenithal projection ─────────────────────────────────
    norm = mcolors.Normalize(vmin=beam_alt.min(), vmax=beam_alt.max())
    cmap = plt.cm.viridis
    theta = np.linspace(0, 2 * np.pi, 256)

    za = 90.0 - beam_alt
    az_rad = np.deg2rad(beam_az)
    xs = za * np.sin(az_rad)
    ys = za * np.cos(az_rad)

    margin = max(fwhm_ew, fwhm_ns) * 1.2
    lim = max(np.max(np.abs(xs)), np.max(np.abs(ys))) + margin

    for alt in [15, 30, 45, 60, 75, 80, 85]:
        r = 90 - alt
        if r <= lim * 1.2:
            ax_zen.plot(r * np.cos(theta), r * np.sin(theta),
                        color="gray", linewidth=0.5, linestyle="--", alpha=0.4)
            ax_zen.text(0.4, -r - 0.3, f"{alt}°", ha="left", va="top",
                        fontsize=8, color="gray", alpha=0.6)
    for az in np.arange(0, 360, 45):
        az_r = np.deg2rad(az)
        ax_zen.plot([0, lim * np.sin(az_r)], [0, lim * np.cos(az_r)],
                    color="gray", linewidth=0.5, linestyle="--", alpha=0.4)
    off = lim + 1.1
    ax_zen.text(0, off, "N", ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax_zen.text(off, 0, "E", ha="left",   va="center", fontsize=14, fontweight="bold")
    ax_zen.text(1.0, -off, "S", ha="left", va="top",   fontsize=14, fontweight="bold")
    ax_zen.text(-off, 0.8, "W", ha="right", va="bottom", fontsize=14, fontweight="bold")

    cov_note = ""
    if positions_enu is not None and freqs_hz is not None:
        # Background: best-beam EXACT response map. The main lobes alone show
        # gaps by design (between-beam sky is covered by sidelobe ridges), so
        # per-beam ellipses cannot display coverage; this map can.
        from .exact_grid import response_matrix
        alt_g = np.arange(max(5.0, beam_alt.min() - 5.0), 90.01, 1.0)
        az_g = np.arange(0.0, 360.0, 1.0)
        AA, ZZ = np.meshgrid(alt_g, az_g, indexing="ij")
        best = None
        cache = None
        if weights_path is not None:
            import os
            st = os.stat(weights_path)
            cache = str(weights_path) + ".covmap.npz"
            if os.path.exists(cache):
                d = np.load(cache)
                if (int(d["size"]) == st.st_size
                        and float(d["mtime"]) == st.st_mtime
                        and d["best"].shape == AA.shape):
                    best = d["best"]
        if best is None:
            R = response_matrix(positions_enu, freqs_hz, AA.ravel(), ZZ.ravel(),
                                beam_alt, beam_az, n_freq=10)
            best = R.max(axis=1).reshape(AA.shape)
            if cache is not None:
                try:
                    np.savez(cache, best=best, size=st.st_size,
                             mtime=st.st_mtime)
                except OSError:
                    pass
        ZA = 90.0 - AA
        Xg = ZA * np.sin(np.deg2rad(ZZ))
        Yg = ZA * np.cos(np.deg2rad(ZZ))
        pc = ax_zen.pcolormesh(Xg, Yg, best, cmap="viridis",
                               vmin=0.2, vmax=1.0, shading="auto", zorder=0)
        import matplotlib.pyplot as _plt
        _plt.colorbar(pc, ax=ax_zen, fraction=0.04, pad=0.02,
                      label="best-beam exact response")
        cov_note = (f" | background: best-beam exact response "
                    f"(worst {best.min():.2f})")
        ax_zen.plot(xs, ys, ".", color="red", markersize=2, zorder=3)
    else:
        for i in range(len(beam_alt)):
            x, y = xs[i], ys[i]
            if za[i] < w_rad[i]:
                w = h = max(w_tan[i], w_rad[i]); angle = 0
            else:
                w = w_tan[i]; h = w_rad[i]; angle = -beam_az[i]
            color = cmap(norm(beam_alt[i]))
            ax_zen.add_patch(Ellipse((x, y), width=w, height=h, angle=angle,
                                     facecolor=color, edgecolor="gray",
                                     linewidth=0.5, alpha=0.35))

    all_hit_beams = {}
    for sd in sources_data:
        for h in sd["hits"]:
            all_hit_beams.setdefault(h["beam_idx"], sd["color"])
    if all_hit_beams and positions_enu is not None and freqs_hz is not None:
        hb = np.array(sorted(all_hit_beams))
        ht, hr = _halfpower_extents(positions_enu, freqs_hz,
                                    beam_alt[hb], beam_az[hb])
        w_tan = np.array(w_tan, dtype=float)
        w_rad = np.array(w_rad, dtype=float)
        w_tan[hb] = ht
        w_rad[hb] = hr
    for bi, col in all_hit_beams.items():
        x, y = xs[bi], ys[bi]
        if za[bi] < w_rad[bi]:
            w = h = max(w_tan[bi], w_rad[bi]); angle = 0
        else:
            w = w_tan[bi]; h = w_rad[bi]; angle = -beam_az[bi]
        ax_zen.add_patch(Ellipse((x, y), width=w, height=h, angle=angle,
                                 facecolor=col, edgecolor=col, linewidth=1.5,
                                 alpha=0.5))
        ax_zen.annotate(str(bi), (x, y), fontsize=5, ha="center", va="center",
                        fontweight="bold", color="k", zorder=9)

    for sd in sources_data:
        above = sd["alt"] > 0
        if not np.any(above):
            continue
        src_za = 90.0 - sd["alt"]
        src_az_rad = np.deg2rad(sd["az"])
        sx = src_za * np.sin(src_az_rad); sy = src_za * np.cos(src_az_rad)
        idxs = np.where(above)[0]
        d_az = np.abs(np.diff(sd["az"][idxs]))
        breaks = np.where(d_az > 90)[0] + 1
        for j, seg in enumerate(np.split(idxs, breaks)):
            if len(seg) < 2:
                continue
            ax_zen.plot(sx[seg], sy[seg], color=sd["color"], linewidth=2.0,
                        alpha=0.85, label=sd["name"] if j == 0 else None)
        for h in sd["hits"]:
            pza = 90.0 - h["peak_alt"]; par = np.deg2rad(h["peak_az"])
            ax_zen.plot(pza * np.sin(par), pza * np.cos(par),
                        '*', color=sd["color"], markersize=12,
                        markeredgecolor='k', markeredgewidth=0.5, zorder=10)

    ax_zen.plot(0, 0, "r+", markersize=12, markeredgewidth=2, zorder=10)
    ax_zen.set_xlim(-lim, lim); ax_zen.set_ylim(-lim, lim)
    ax_zen.set_aspect("equal")
    ax_zen.set_xlabel("← West     East →"); ax_zen.set_ylabel("← South     North →")
    ax_zen.set_title("Beam grid: Zenithal projection", fontweight="bold")
    ax_zen.text(0.02, 0.02,
                f"{len(beam_alt)} beams | hit ellipses = per-beam half-power "
                "extents (exact array factor)" + cov_note,
                transform=ax_zen.transAxes, fontsize=8,
                bbox=dict(facecolor="wheat", alpha=0.8, edgecolor="gray"))
    handles, labels = ax_zen.get_legend_handles_labels()
    if labels:
        ax_zen.legend(dict(zip(labels, handles)).values(),
                      dict(zip(labels, handles)).keys(),
                      loc="upper right", fontsize=10)

    # ── Right panel: altitude vs time ───────────────────────────────────
    if len(beam_alt) > 0:
        ax_alt.axhspan(beam_alt.min() - fwhm_ns / 2, beam_alt.max() + fwhm_ns / 2,
                       color="green", alpha=0.1, label="Beam coverage")
    for sd in sources_data:
        above = sd["alt"] > 0
        if not np.any(above):
            continue
        dt_list = [t.to_datetime(timezone=tz) for t in sd["times"]]
        idxs = np.where(above)[0]
        if len(idxs) > 1:
            gaps = np.array([(sd["times"][idxs[i+1]] - sd["times"][idxs[i]]).sec
                             for i in range(len(idxs)-1)])
            breaks = np.where(gaps > 7200)[0] + 1
            segs = np.split(idxs, breaks)
        else:
            segs = [idxs]
        for j, seg in enumerate(segs):
            if len(seg) < 2:
                continue
            ax_alt.plot([dt_list[i] for i in seg], sd["alt"][seg],
                        color=sd["color"], linewidth=2.0, alpha=0.85,
                        label=sd["name"] if j == 0 else None)

    ax_alt.set_ylim(0, 95)
    ax_alt.set_xlabel(f"Time ({tz})"); ax_alt.set_ylabel("Altitude (°)")
    ax_alt.set_title("Source altitude vs time", fontweight="bold")
    ax_alt.grid(True, linestyle="--", alpha=0.3)
    ax_alt.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=tz))
    ax_alt.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    fig.autofmt_xdate(rotation=45)
    handles, labels = ax_alt.get_legend_handles_labels()
    if labels:
        ax_alt.legend(dict(zip(labels, handles)).values(),
                      dict(zip(labels, handles)).keys(),
                      loc="upper right", fontsize=10)

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


def _load_array_from_hdf5(filepath):
    """Read beam pointings, active ENU positions and band from a weights HDF5.

    The HDF5 is the only geometry source on purpose: the deployed beams'
    response is set by the positions the weights were BUILT with, not by the
    current layout CSV, which may have moved on since the build.
    """
    import h5py
    with h5py.File(filepath, "r") as f:
        alt = f["pointings/alt_deg"][:]
        az = f["pointings/az_deg"][:]
        positions = f["array_config/positions_enu"][:]
        active = f["array_config/active_mask"][:]
        freqs = f["frequencies_hz"][:]
    return alt, az, positions[active], freqs


def _unit_enu(alt_deg, az_deg):
    a = np.deg2rad(alt_deg)
    z = np.deg2rad(az_deg)
    return np.stack([np.cos(a) * np.sin(z), np.cos(a) * np.cos(z),
                     np.sin(a)], axis=-1)


def array_factor_response(weights, source, *, date=None, time_tz="UTC",
                          time_start="00:00", time_end="23:59",
                          dt_minutes=0.5, beams=None, n_freq=48):
    """Exact band-averaged array-factor response of grid beams to a source.

    R_b(t) = mean_f |mean_a exp(i 2 pi f r_a . (s_b - s(t)) / c)|^2 from the
    HDF5's ``positions_enu`` + ``pointings``; a phase-only calibration
    cancels out of this, so it is the response the beamformer actually has.
    Use THIS for planning windows. The elliptical-Gaussian hit test in
    ``plot_source_transit`` is only valid within about one beam width of
    beam centre: on 2026-08-20 it mispredicted on-sun peak times by 15-45
    min for beams the sun passed 1.6-4.4 deg from, while this model matched
    the measured peaks to 1-5 min (casm-wiki incidents.md 2026-08-20).

    Parameters as in ``plot_source_transit`` plus:

    beams : sequence of int, optional
        Beam indices to evaluate (default: all beams in the file).
    n_freq : int
        Number of frequencies averaged across the stored band.

    Returns
    -------
    dict with ``times`` (astropy Time, T), ``beams`` (B,), ``response``
    (B, T) band-averaged power response, 1.0 at beam centre.
    """
    C_M_S = 299792458.0
    beam_alt, beam_az, r_enu, freqs = _load_array_from_hdf5(Path(weights))
    fs = np.linspace(freqs.min(), freqs.max(), n_freq)

    tz = ZoneInfo(time_tz)
    if date is None:
        d = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
        d = d.replace(tzinfo=None)
    else:
        d = datetime.strptime(date, "%Y-%m-%d")
    h0, m0 = map(int, time_start.split(":"))
    h1, m1 = map(int, time_end.split(":"))
    start_utc = d.replace(hour=h0, minute=m0, tzinfo=tz).astimezone(timezone.utc)
    end_utc = d.replace(hour=h1, minute=m1, tzinfo=tz).astimezone(timezone.utc)

    times, src_alt, src_az = _compute_source_track(source, start_utc, end_utc,
                                                   dt_minutes=dt_minutes)
    s_src = _unit_enu(src_alt, src_az)                    # (T, 3)

    if beams is None:
        beams = np.arange(len(beam_alt))
    beams = np.asarray(beams, dtype=int)
    # Factorized form of R = mean_f |mean_a exp(i k r_a.(s_b - s))|^2:
    # per frequency, E_b = exp(i k S_b r^T), E_s = exp(-i k S_s r^T),
    # M = E_b @ E_s.T / n_ant, accumulate |M|^2. Identical numbers to the
    # per-beam loop, ~20x faster for all 512 beams.
    s_bm = _unit_enu(beam_alt[beams], beam_az[beams])     # (B, 3)
    proj_bm = s_bm @ r_enu.T                              # (B, n_ant) metres
    proj_src = s_src @ r_enu.T                            # (T, n_ant)
    n_ant = r_enu.shape[0]
    resp = np.zeros((len(beams), len(times)))
    for f_ in fs:
        k = 2.0 * np.pi * f_ / C_M_S
        e_bm = np.exp(1j * k * proj_bm).astype(np.complex64)
        e_src = np.exp(-1j * k * proj_src).astype(np.complex64)
        resp += np.abs(e_bm @ e_src.T / n_ant) ** 2
    resp /= len(fs)
    return {"times": times, "beams": beams, "response": resp,
            "src_alt": src_alt, "src_az": src_az}


def exact_transit_report(result, threshold=0.5):
    """Per-beam peak time and above-half-of-peak window from
    ``array_factor_response`` output. Beams whose peak response is below
    ``threshold`` are dropped. Returns dicts sorted by peak time."""
    src_alt = result.get("src_alt")
    src_az = result.get("src_az")
    rows = []
    for k, b in enumerate(result["beams"]):
        r = result["response"][k]
        i = int(np.argmax(r))
        if r[i] < threshold:
            continue
        above = np.flatnonzero(r >= 0.5 * r[i])
        row = {
            "beam": int(b),
            "peak_time": result["times"][i],
            "peak_response": float(r[i]),
            "window_start": result["times"][above[0]],
            "window_end": result["times"][above[-1]],
        }
        if src_alt is not None and src_az is not None:
            row["peak_alt"] = float(src_alt[i])
            row["peak_az"] = float(src_az[i])
        rows.append(row)
    rows.sort(key=lambda x: x["peak_time"].unix)
    return rows


def plot_source_transit(weights, sources, *, date=None, time_tz="UTC",
                        time_start="00:00", time_end="23:59", dt_minutes=2.0,
                        output_path=None):
    """Visualize source tracks across the beam grid stored in ``weights``.

    Parameters
    ----------
    weights : str or Path
        Path to an int8 SNAP weights HDF5 with a ``pointings`` group and
        ``array_config`` group (the format ``save_int8_weights_hdf5``
        / ``save_combined_weights_hdf5`` write).
    sources : list of str
        Source names: ``'sun'``, ``'cas-a'``, ``'cyg-a'``, ``'tau-a'`` /
        ``'crab'``, ``'vir-a'``, ``'b0329+54'``.
    date : str, optional
        ``YYYY-MM-DD``. Default: today (in ``time_tz``).
    time_tz : str
        IANA tz for ``date`` and ``time_start`` / ``time_end``. E.g.
        ``'America/Los_Angeles'``.
    time_start, time_end : str
        ``HH:MM`` window in ``time_tz``.
    dt_minutes : float
        Time-step granularity.
    output_path : str or Path, optional
        Save PNG instead of returning inline. ``None`` returns the Figure.

    Returns
    -------
    Figure or None
    """
    weights = Path(weights)
    beam_alt, beam_az, _, fwhm_ew, fwhm_ns = _load_beams_from_hdf5(weights)
    _, _, _pos, _freqs = _load_array_from_hdf5(weights)

    try:
        tz = ZoneInfo(time_tz)
    except KeyError as e:
        raise ValueError(f"unknown timezone {time_tz!r}") from e
    if date is None:
        d = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
        d = d.replace(tzinfo=None)
    else:
        d = datetime.strptime(date, "%Y-%m-%d")
    h0, m0 = map(int, time_start.split(":"))
    h1, m1 = map(int, time_end.split(":"))
    start_local = d.replace(hour=h0, minute=m0).replace(tzinfo=tz)
    end_local   = d.replace(hour=h1, minute=m1).replace(tzinfo=tz)
    start_utc = start_local.astimezone(timezone.utc)
    end_utc   = end_local.astimezone(timezone.utc)

    sources_data = []
    for i, name in enumerate(sources):
        color = SOURCE_COLORS[i % len(SOURCE_COLORS)]
        times, alt, az = _compute_source_track(name, start_utc, end_utc,
                                               dt_minutes=dt_minutes)
        hits = _check_beam_hits(alt, az, beam_alt, beam_az,
                                fwhm_ew, fwhm_ns, times)
        sources_data.append({"name": name, "times": times, "alt": alt,
                             "az": az, "hits": hits, "color": color})

    title = (f"Source transit at OVRO, {d:%Y-%m-%d}  "
             f"({time_start}–{time_end} {time_tz})")
    fig = _plot_two_panel(sources_data, beam_alt, beam_az, fwhm_ew, fwhm_ns,
                          title, tz,
                          positions_enu=_pos, freqs_hz=_freqs,
                          weights_path=weights)

    if output_path is not None:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        return None
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Visualize source transits across a SNAP weights beam grid.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("weights", help="SNAP int8 weights HDF5")
    parser.add_argument("--sources", nargs="+",
                        default=["sun", "cas-a", "cyg-a"])
    parser.add_argument("--date", default=None,
                        help="Date YYYY-MM-DD (default: today)")
    parser.add_argument("--time-tz", default="UTC",
                        help="IANA timezone (e.g. America/Los_Angeles)")
    parser.add_argument("--time-start", default="00:00")
    parser.add_argument("--time-end",   default="23:59")
    parser.add_argument("--dt", type=float, default=2.0,
                        help="Time step (minutes)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output PNG path")
    parser.add_argument("--exact", action="store_true",
                        help="Print per-beam peak times and windows from the "
                             "exact array-factor response (geometry from the "
                             "weights HDF5) instead of the ellipse hit plot. "
                             "Use this for planning.")
    parser.add_argument("--beams", type=int, nargs="+", default=None,
                        help="With --exact: only these beam indices")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="With --exact: drop beams whose peak response "
                             "is below this")
    args = parser.parse_args(argv)

    def print_exact_tables():
        for src in args.sources:
            res = array_factor_response(
                args.weights, src, date=args.date, time_tz=args.time_tz,
                time_start=args.time_start, time_end=args.time_end,
                dt_minutes=args.dt, beams=args.beams)
            rows = exact_transit_report(res, threshold=args.threshold)
            tzv = ZoneInfo(args.time_tz)
            rows.sort(key=lambda r: r["window_start"].unix)
            print(f"# {src}: exact array-factor response, "
                  f"{len(rows)} beam(s) with peak >= {args.threshold}, "
                  f"times in {args.time_tz}")
            # Single set of column specs (name, width, align) shared by the
            # header, the dashed rule, and every data row, so nothing can
            # drift out of alignment between them.
            cols = [("Beam", 10, "<"), ("Entry", 22, "<"), ("Exit", 22, "<"),
                    ("Duration", 10, ">"), ("Peak Alt", 9, ">"),
                    ("Peak Az", 9, ">"), ("peak_time", 14, "<"),
                    ("Rpeak", 8, ">")]

            def fmt_row(vals):
                return "  " + " ".join(
                    f"{v:{a}{w}}" for (_, w, a), v in zip(cols, vals))

            print(fmt_row([name for name, _, _ in cols]))
            print(fmt_row(["-" * w for _, w, _ in cols]))
            for r in rows:
                entry = r["window_start"].to_datetime(timezone=tzv)
                exit_ = r["window_end"].to_datetime(timezone=tzv)
                dur_min = (exit_ - entry).total_seconds() / 60.0
                if dur_min >= 100:
                    h, m = divmod(int(round(dur_min)), 60)
                    dur = f"{h}:{m:02d}"
                else:
                    dur = f"{dur_min:.0f} min"
                pk = r["peak_time"].to_datetime(timezone=tzv).strftime("%H:%M")
                alt = f"{r.get('peak_alt', float('nan')):.1f}°"
                az = f"{r.get('peak_az', float('nan')):.1f}°"
                print(fmt_row([f"beam_{r['beam']:03d}",
                               entry.strftime("%H:%M"), exit_.strftime("%H:%M"),
                               dur, alt, az, pk, f"{r['peak_response']:.3f}"]))

    if args.exact:
        print_exact_tables()
        return
    if args.output is None:
        date_label = args.date or datetime.now().strftime("%Y-%m-%d")
        args.output = f"source_transit_{date_label}.png"
    # CLI only ever writes a PNG: force the non-interactive backend. TkAgg
    # spends 40+ s creating a window over X before a single pixel is drawn.
    import matplotlib
    matplotlib.use("Agg")
    plot_source_transit(
        args.weights, sources=args.sources,
        date=args.date, time_tz=args.time_tz,
        time_start=args.time_start, time_end=args.time_end,
        dt_minutes=args.dt, output_path=args.output,
    )
    # The plot's hit markers use the legacy elliptical-Gaussian model, which
    # mispredicts peak times by up to 45 min for off-axis passes (casm-wiki
    # incidents.md 2026-08-20). Print the exact table every run so the
    # trustworthy numbers are always in front of the operator.
    print("# NOTE: the PLOT's hit markers use the legacy ellipse model; the "
          "table below is the exact array-factor response and is the one to "
          "trust for scheduling.")
    print_exact_tables()
    import os as _os
    print(f"plot saved to {_os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
