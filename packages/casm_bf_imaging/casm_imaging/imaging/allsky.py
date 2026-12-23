"""All-sky snapshot imaging and time-lapse movies.

Images the whole visible hemisphere in a zenithal (orthographic)
projection: pixel coordinates are the direction cosines

    l = cos(alt) * sin(az)      (east)
    m = cos(alt) * cos(az)      (north)

so the horizon is the unit circle and zenith is the center. A snapshot
is one beamformed value per direction:

    I(l, m) = est( sum over f, bl of V(f, bl) * exp(-i*2*pi*f*(b.s)/c) )

where ``est`` is ``abs`` (default, non-negative coherence map) or
``real`` (``estimator="real"``: the standard linear dirty image). The
real part of the half-plane sum equals half the Hermitian-completed
sum, so the image is signed, with negative sidelobes, and linear in V. Here, s = (l, m, sqrt(1 - l^2 - m^2)). No fringe stopping and no
tracking: each snapshot uses a single correlator integration (~137 s
for layout_64ant), short enough that sky rotation (~0.6 deg) stays
inside the synthesized beam.

Three layers, kept separate so each survives array changes on its own:

* geometry: :func:`make_allsky_image`, :func:`altaz_to_lm`: pure math
  on (vis, freq, baselines); no layout knowledge at all.
* data: :func:`allsky_snapshots`: walks a time range, one integration
  per step, and delegates all layout/cal handling to
  :class:`~casm_imaging.imaging.calvis.BaselineSet`.
* presentation: :func:`render_allsky_movie`: snapshot stack -> MP4/GIF
  with rising/setting source markers.

The result is the array's live fringe map: the Sun dominating the day,
Cyg A wheeling around the pole at night, each source dressed in the
same PSF sidelobes the pointed imager sees.
"""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..utils.constants import C_LIGHT
from .calvis import BaselineSet, condition

# Per-worker state for the parallel snapshot loop (same pattern as the
# beamformer pixel pool): filled once per worker by _snapshot_init,
# read by _snapshot_at. Snapshots are independent (one read and one
# hemisphere per time step), so they parallelize across processes with
# no coordination.
_SNAP = {}


def _snapshot_init(bs, fmt, read_span_s, data_root, time_tz,
                   normalize_bandpass, freq_avg, subtract_static,
                   npix, fs_sign, sources, estimator="abs"):
    _SNAP.update(bs=bs, fmt=fmt, read_span_s=read_span_s,
                 data_root=data_root, time_tz=time_tz,
                 normalize_bandpass=normalize_bandpass, freq_avg=freq_avg,
                 subtract_static=subtract_static, npix=npix,
                 fs_sign=fs_sign, sources=sources, estimator=estimator)


def _snapshot_at(t_iso: str):
    """One snapshot at the given local ISO time; None on a data gap."""
    from casm_io.correlator import load_format, read_visibilities
    from casm_vis_analysis.sources import source_altaz

    p = _SNAP
    fmt = load_format(p["fmt"]) if isinstance(p["fmt"], str) else p["fmt"]
    t = datetime.fromisoformat(t_iso)
    t_end = t + timedelta(seconds=p["read_span_s"])
    try:
        d = read_visibilities(
            time_start=t.strftime("%Y-%m-%d %H:%M:%S"),
            time_end=t_end.strftime("%Y-%m-%d %H:%M:%S"),
            time_tz=p["time_tz"], data_root=p["data_root"], fmt=fmt,
            freq_order="ascending", verbose=False,
        )
        if np.asarray(d["vis"]).shape[0] == 0:
            raise RuntimeError("empty read")
    except Exception as e:
        return {"skipped": f"{t:%m-%d %H:%M} ({e})"}

    one = {"vis": np.asarray(d["vis"])[:1],           # one integration
           "freq_mhz": np.asarray(d["freq_mhz"])}
    vis, freq_hz = p["bs"].extract(one, subtract_static=p["subtract_static"])
    vis, freq_hz = condition(vis, freq_hz,
                             normalize_bandpass=p["normalize_bandpass"],
                             freq_avg=p["freq_avg"])
    image, l_axis, m_axis = make_allsky_image(
        vis, freq_hz, p["bs"].baselines_enu,
        npix=p["npix"], fs_sign=p["fs_sign"], estimator=p["estimator"])

    t_unix = float(np.asarray(d["time_unix"])[0])
    marks = {}
    for name in p["sources"]:
        alt, az = source_altaz(name, np.array([t_unix]))
        l, m = altaz_to_lm(alt[0], az[0])
        marks[name] = (float(l), float(m), float(alt[0]))
    return dict(time_unix=t_unix, image=image,
                l_axis=l_axis, m_axis=m_axis, sources=marks)


# --------------------------------------------------------------------- #
# geometry                                                               #
# --------------------------------------------------------------------- #

def altaz_to_lm(alt_deg, az_deg):
    """Direction cosines of an alt/az position (degrees in, l/m out)."""
    alt = np.deg2rad(np.asarray(alt_deg))
    az = np.deg2rad(np.asarray(az_deg))
    return np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az)


def make_allsky_image(
    vis: np.ndarray,
    freq_hz: np.ndarray,
    baselines_enu: np.ndarray,
    npix: int = 241,
    fs_sign: int = -1,
    pixel_block: int = 2048,
    estimator: str = "abs",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beamform one snapshot over the full visible hemisphere.

    Parameters
    ----------
    vis : ndarray, shape (n_freq, n_baseline) or (n_time, n_freq, n_baseline)
        Calibrated visibilities. A time axis is averaged first (a
        snapshot should span at most a few integrations).
    freq_hz : ndarray, shape (n_freq,)
    baselines_enu : ndarray, shape (n_baseline, 3)
    npix : int
        Grid size per side; the image spans l, m in [-1, 1]. Sample the
        finest fringe with >= 4 pixels: the fringe period in l/m is
        lambda / |b|_max, so npix >= 8 * |b|_max / lambda + 1
        (241 covers 21 m baselines at 70 cm; scale up as the array
        grows or images alias).
    fs_sign : int
        Steering sign convention (default -1, matches the stack).
    pixel_block : int
        Pixels beamformed per vectorized chunk (memory knob; the
        working array is pixel_block * n_freq * n_baseline complex).
    estimator : str
        ``"abs"`` (default): magnitude of the coherent sum (non-negative
        coherence map). ``"real"``: real part, which gives the
        standard linear dirty image (equals half the Hermitian-
        completed sum), signed, with negative sidelobes; use a
        diverging colormap.

    Returns
    -------
    (image, l_axis, m_axis)
        image is (npix, npix), NaN outside the horizon circle;
        image[i_m, i_l] corresponds to (l_axis[i_l], m_axis[i_m]).
    """
    if estimator not in ("abs", "real"):
        raise ValueError(f"estimator must be 'abs' or 'real', got {estimator!r}")
    vis = np.asarray(vis)
    if vis.ndim == 3:
        vis = vis.mean(axis=0)
    n_freq, n_bl = vis.shape

    axis = np.linspace(-1.0, 1.0, npix)
    ll, mm = np.meshgrid(axis, axis)
    inside = ll ** 2 + mm ** 2 <= 1.0
    l_in, m_in = ll[inside], mm[inside]
    # maximum(0, .) guards pixels exactly on the horizon circle, where
    # rounding can push 1 - l^2 - m^2 a few ulp negative.
    up = np.sqrt(np.maximum(0.0, 1.0 - l_in ** 2 - m_in ** 2))
    s = np.stack([l_in, m_in, up], axis=1)

    two_pi_f_over_c = 2 * np.pi * np.asarray(freq_hz) / C_LIGHT
    b = np.asarray(baselines_enu)

    out = np.empty(s.shape[0])
    for lo in range(0, s.shape[0], pixel_block):
        s_blk = s[lo:lo + pixel_block]                             # (P, 3)
        b_dot_s = s_blk @ b.T                                      # (P, B)
        phase = two_pi_f_over_c[None, :, None] * b_dot_s[:, None, :]
        tot = np.sum(vis[None, :, :] * np.exp(fs_sign * 1j * phase), axis=(1, 2))
        out[lo:lo + len(s_blk)] = tot.real if estimator == "real" else np.abs(tot)

    image = np.full((npix, npix), np.nan)
    image[inside] = out / (n_freq * n_bl)
    return image, axis, axis


# --------------------------------------------------------------------- #
# data                                                                   #
# --------------------------------------------------------------------- #

def allsky_snapshots(
    time_start: str,
    time_end: str,
    every_minutes: float,
    *,
    cal_h5,
    ant=None,
    inactive_antennas=(),
    data_root: str | None = None,
    fmt: str = "layout_64ant",
    time_tz: str = "America/Los_Angeles",
    min_baseline_m: float = 5.0,
    normalize_bandpass: bool = True,
    freq_avg: int = 32,
    subtract_static=None,
    npix: int = 241,
    fs_sign: int = -1,
    estimator: str = "abs",
    sources=("sun", "cyg-a", "cas-a", "tau-a"),
    workers: int = 1,
    verbose: bool = True,
) -> list[dict]:
    """One all-sky snapshot every ``every_minutes`` across a time range.

    Layout, flat-baseline indexing, and cal application all come from
    :class:`BaselineSet`, so this function has no knowledge of antenna
    or input counts. Each step reads one integration
    (``casm_io.correlator.read_visibilities``), applies the cal
    (``V'_ij = cal_i * conj(cal_j) * V_ij``), optionally subtracts an
    off-source static template, conditions (bandpass norm + channel
    averaging), and beamforms the hemisphere. Steps that fall in a data
    gap are skipped with a note.

    Snapshots are independent, so ``workers=N`` runs N of them at a
    time in separate processes. Reads and beamforming overlap, and results come back
    in time order.

    Returns a list of dicts, one per snapshot: ``time_unix``, ``image``
    (npix, npix), ``l_axis``, ``m_axis``, and ``sources`` (a
    ``{name: (l, m, alt_deg)}`` mapping at the snapshot time).
    """
    from casm_io.correlator import load_format
    from casm_io.site import site_path

    data_root = str(site_path("data_root", override=data_root))

    fmt_obj = load_format(fmt) if isinstance(fmt, str) else fmt
    bs = BaselineSet.build(cal_h5=cal_h5, ant=ant,
                           inactive_antennas=inactive_antennas,
                           fmt=fmt_obj, min_baseline_m=min_baseline_m)
    if verbose:
        print(f"{len(bs.antenna_ids)} antennas, {len(bs.pairs)} baselines "
              f">= {min_baseline_m} m")

    tz = ZoneInfo(time_tz)
    t0 = datetime.fromisoformat(time_start).replace(tzinfo=tz)
    t1 = datetime.fromisoformat(time_end).replace(tzinfo=tz)
    step = timedelta(minutes=every_minutes)
    times = []
    t = t0
    while t < t1:
        times.append(t.isoformat())
        t += step

    init_args = (bs, fmt if isinstance(fmt, str) else fmt_obj,
                 max(2.5 * fmt_obj.dt_raw_s, 300), data_root, time_tz,
                 normalize_bandpass, freq_avg, subtract_static,
                 npix, fs_sign, tuple(sources), estimator)

    if workers <= 1:
        _snapshot_init(*init_args)
        try:
            results = [_snapshot_at(ts) for ts in times]
        finally:
            _SNAP.clear()
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_snapshot_init,
                                 initargs=init_args) as pool:
            results = list(pool.map(_snapshot_at, times))

    snapshots = []
    for r in results:
        if "skipped" in r:
            if verbose:
                print(f"  skipped {r['skipped']}")
            continue
        snapshots.append(r)
        if verbose:
            when = datetime.fromtimestamp(r["time_unix"], tz=tz)
            up = [f"{n} {a:.0f}d" for n, (_, _, a) in r["sources"].items()
                  if a > 0]
            print(f"  {when:%m-%d %H:%M} ok  (up: {', '.join(up) or 'none'})")

    return snapshots


# --------------------------------------------------------------------- #
# presentation                                                           #
# --------------------------------------------------------------------- #

ALT_RINGS_DEG = (20.0, 40.0, 60.0)


def allsky_norm(snapshots, *, percentile_scale: float = 99.5):
    """Fixed linear color normalization shared by a stack of snapshots.

    ``vmax`` is the ``percentile_scale`` percentile of all finite
    pixels across the whole stack, so every frame sits on the same
    scale and brightness IS comparable between frames. The trade-off:
    the daytime Sun is ~100x brighter than night-time fringes, so on
    the shared scale the night frames (Cyg A, Cas A) look nearly
    empty. When each frame should be individually readable, use
    per-frame scaling, the default in
    :func:`render_allsky_movie` and :func:`plot_allsky_frame`.
    """
    from matplotlib import colors

    allpix = np.concatenate(
        [s["image"][np.isfinite(s["image"])] for s in snapshots])
    return colors.Normalize(
        vmin=0, vmax=float(np.percentile(allpix, percentile_scale)))


def plot_allsky_frame(
    ax,
    snapshot: dict,
    *,
    norm=None,
    vmax: float | None = None,
    cmap: str = "viridis",
    time_tz: str = "America/Los_Angeles",
    show_timestamp: bool = True,
    show_peak: bool = True,
):
    """Draw one all-sky snapshot with the standard sky annotations.

    Orientation is the astronomer's *looking-up* view: North up,
    **East on the left** (the x axis is inverted; the underlying data
    is still l = cos(alt) sin(az) increasing eastward). Azimuth is
    labeled every 30 deg around the horizon (0 = N at top, 90 = E on
    the left, clockwise on the sky), and dotted altitude rings mark
    20/40/60 deg (radius = cos(alt); zenith is the center).

    Parameters
    ----------
    ax : matplotlib Axes
    snapshot : dict
        One element of an ``allsky_snapshots`` result.
    norm : matplotlib Normalize, optional
        Build a shared color normalization for the whole sequence
        with :func:`allsky_norm` when frames must sit on a common
        scale. Takes precedence over ``vmax``. Default (None, with
        ``vmax`` None) autoscales each frame to its own maximum, so
        faint night skies render with full contrast.
    vmax : float, optional
        Linear color-scale top, used only when ``norm`` is None.
    cmap, time_tz, show_timestamp
        Presentation knobs.
    show_peak : bool
        Print the frame's absolute peak in the corner as a brightness
        reference when each frame autoscales.

    Returns the imshow artist (for a shared colorbar).
    """
    img = snapshot["image"]
    if norm is not None:
        im = ax.imshow(img, origin="lower", cmap=cmap, norm=norm,
                       extent=[-1, 1, -1, 1])
    elif np.nanmin(img) < 0:
        # Signed frame (estimator="real" linear dirty image): autoscale
        # symmetrically around zero so a diverging colormap centers there.
        vlim = vmax if vmax is not None else float(np.nanmax(np.abs(img)))
        im = ax.imshow(img, origin="lower", cmap=cmap, vmin=-vlim, vmax=vlim,
                       extent=[-1, 1, -1, 1])
    else:
        im = ax.imshow(img, origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                       extent=[-1, 1, -1, 1])
    if show_peak:
        ax.text(0.02, 0.02, f"peak {np.nanmax(img):.3g}",
                transform=ax.transAxes, color="0.35", fontsize=8,
                ha="left", va="bottom")

    theta = np.linspace(0, 2 * np.pi, 241)
    ax.plot(np.cos(theta), np.sin(theta), color="w", lw=0.9, alpha=0.7)
    for alt in ALT_RINGS_DEG:
        r = np.cos(np.deg2rad(alt))
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                color="w", lw=0.5, ls=":", alpha=0.5)
        ax.text(0.02, r, f"{alt:.0f}°", color="w", fontsize=7,
                ha="left", va="bottom", alpha=0.8)
    ax.plot(0, 0, "+", color="w", ms=6, alpha=0.7)          # zenith

    for az_deg in range(0, 360, 30):
        l, m = altaz_to_lm(0.0, az_deg)
        ax.text(1.10 * l, 1.10 * m, f"{az_deg}°",
                color="0.35", fontsize=8, ha="center", va="center")

    for name, (l, m, alt) in snapshot["sources"].items():
        if alt <= 0:
            continue
        ax.plot(l, m, "o", ms=11, mfc="none", mec="w", mew=1.2)
        ax.annotate(name, (l, m), xytext=(6, 6),
                    textcoords="offset points", color="w", fontsize=8)

    if show_timestamp:
        when = datetime.fromtimestamp(snapshot["time_unix"],
                                      tz=ZoneInfo(time_tz))
        ax.set_title(f"{when:%Y-%m-%d %H:%M %Z}", fontsize=10)

    # Looking UP at the sky: North up, East on the LEFT.
    ax.set_xlim(1.18, -1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    return im


def render_allsky_movie(
    snapshots: list[dict],
    output_path,
    *,
    fps: int = 6,
    cmap: str = "viridis",
    time_tz: str = "America/Los_Angeles",
    scale: str = "frame",
    percentile_scale: float = 99.5,
    dpi: int = 110,
) -> Path:
    """Render an ``allsky_snapshots`` stack to MP4 (GIF if no ffmpeg).

    Frames are drawn by :func:`plot_allsky_frame` (sky-view
    orientation, azimuth labels, altitude rings, source markers,
    timestamp, per-frame peak).

    ``scale="frame"`` (default): each frame autoscales to its own
    maximum and the colorbar updates with it, so faint night skies
    (Cyg A, Cas A fringes) render with full contrast next to daytime
    Sun frames; the corner ``peak`` annotation carries the absolute
    brightness. ``scale="fixed"``: one linear normalization from the
    whole stack (:func:`allsky_norm`, top at ``percentile_scale``),
    so brightness is directly comparable between frames but night
    frames look dim next to the ~100x brighter Sun.

    Returns the Path actually written. For inline notebook playback,
    keep the file next to the notebook and reference it by RELATIVE
    path (``IPython.display.Video("movie.mp4")``). JupyterLab's HTML sanitizer
    strips base64-embedded ``data:`` video.
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation

    if scale not in ("frame", "fixed"):
        raise ValueError(f"unknown scale {scale!r} (use 'frame' or 'fixed')")
    output_path = Path(output_path)
    shared_norm = (allsky_norm(snapshots, percentile_scale=percentile_scale)
                   if scale == "fixed" else None)

    fig, ax = plt.subplots(figsize=(7.4, 7.4))
    cbar = {}

    def draw(k):
        ax.clear()
        im = plot_allsky_frame(ax, snapshots[k], norm=shared_norm,
                               cmap=cmap, time_tz=time_tz)
        when = datetime.fromtimestamp(snapshots[k]["time_unix"],
                                      tz=ZoneInfo(time_tz))
        ax.set_title(f"CASM all-sky | {when:%Y-%m-%d %H:%M %Z}", fontsize=11)
        if not cbar:
            cbar["bar"] = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                                       label="beam response")
        else:
            # per-frame scaling: retarget the colorbar to this frame's im
            cbar["bar"].update_normal(im)
        return [im]

    anim = animation.FuncAnimation(fig, draw, frames=len(snapshots),
                                   blit=False)
    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2000)
        out = output_path.with_suffix(".mp4")
        anim.save(out, writer=writer, dpi=dpi)
    except (FileNotFoundError, RuntimeError):
        writer = animation.PillowWriter(fps=fps)
        out = output_path.with_suffix(".gif")
        anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out
