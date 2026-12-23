#!/usr/bin/env python
"""Cross-day baseline-phase sawtooth: several calibrations against one day's data.

Fringe-stop a Sun window from day B, and for
every reference baseline show the FULL-BAND phase versus frequency (the
sawtooth, grey) with each calibration's predicted phase overlaid on top, and
the residual after each calibration below. One baseline per column. Full-band
residual rms per (baseline, cal) goes to a CSV. Every cal is a day-A solve;
the day-B data are independent unless you point ``--day`` at the solve day.

Example::

    casm-bf-sawtooth --day 2026-09-16 \\
        --cal new=<new_cal.h5> \\
        --cal deployed=<deployed_cal.h5> \\
        --static <static.npz> \\
        --baselines longest:3 --out <out_dir>

Prints the ``imgcat`` command for the figure at the end. Read-only on the data.
Library functions only (casm_io, casm_vis_analysis); no signal processing of
its own beyond ``V_ij * w_ref * conj(w_target)``.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from casm_io.constants import resolve_layout_path
from casm_io.site import site_path

DEFAULT_STATIC_LINES = [(462.0, 464.0), (450.0, 452.0), (436.5, 438.5), (400.0, 402.0)]


def sun_peak_window(day: str, minutes: float = 60.0):
    """1-min grid over day-B daylight; a window of ``minutes`` centred on the Sun peak."""
    from casm_vis_analysis.sources import source_altaz

    d = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    grid = np.array([(d + timedelta(minutes=m)).timestamp() for m in range(14 * 60, 24 * 60)])
    alt, _ = source_altaz("sun", grid)
    peak = datetime.fromtimestamp(grid[int(np.argmax(alt))], timezone.utc)
    half = timedelta(minutes=minutes / 2)
    return peak - half, peak + half, float(np.max(alt))


def load_cal(path: str, freq_mhz: np.ndarray):
    """Return (row-by-antenna dict, weights aligned to ``freq_mhz`` order, ref ant, antennas)."""
    from bf_weights_generator.snap_weights import load_calibration_weights

    cal = load_calibration_weights(path)
    w = cal.weights
    if np.allclose(cal.frequencies_hz / 1e6, freq_mhz):
        pass
    elif np.allclose(cal.frequencies_hz[::-1] / 1e6, freq_mhz):
        w = w[:, ::-1]
    else:
        raise ValueError(f"{path}: frequency grid does not match the data")
    ants = [int(a) for a in cal.ant_ids]
    return {a: i for i, a in enumerate(ants)}, w, int(cal.ref_ant_id), ants


def choose_baselines(spec: str, ref: int, ants, layout: pd.DataFrame):
    """``longest:N`` / ``shortest:N`` / comma list of target antenna ids."""
    others = [a for a in ants if a != ref]
    if spec.startswith(("longest:", "shortest:")):
        kind, n = spec.split(":")
        p0 = layout.loc[ref, ["x", "y", "z"]].to_numpy(float)
        dist = {a: float(np.linalg.norm(layout.loc[a, ["x", "y", "z"]].to_numpy(float) - p0)) for a in others}
        order = sorted(dist, key=dist.get, reverse=(kind == "longest"))
        return order[: int(n)], dist
    p0 = layout.loc[ref, ["x", "y", "z"]].to_numpy(float)
    chosen = [int(x) for x in spec.split(",")]
    dist = {a: float(np.linalg.norm(layout.loc[a, ["x", "y", "z"]].to_numpy(float) - p0)) for a in chosen}
    return chosen, dist


def run(day, cals, static, baselines, out, layout_csv=None, minutes=60.0, tag=None, ref_ant=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from casm_io.correlator import AntennaMapping, load_format, read_visibilities
    from casm_vis_analysis.fringe_stop import fringe_stop
    from casm_vis_analysis.offsource import load_static_visibility, subtract_static_visibility

    layout_csv = str(resolve_layout_path(layout_csv))
    os.makedirs(out, exist_ok=True)
    t0, t1, alt_max = sun_peak_window(day, minutes)
    fmt = load_format("layout_64ant")
    data = read_visibilities(f"{t0:%Y-%m-%d %H:%M:%S}", f"{t1:%Y-%m-%d %H:%M:%S}", time_tz="UTC",
                             data_root=str(site_path("data_root")), fmt=fmt, verbose=False)
    freq = np.asarray(data["freq_mhz"])
    loaded = {name: load_cal(p, freq) for name, p in cals.items()}
    # The stored reference antenna only fixes a per-channel global phase, which
    # cancels in w_ref * conj(w_target); any common antenna can be the plot ref.
    ref = ref_ant if ref_ant is not None else loaded[next(iter(loaded))][2]
    common = sorted(set.intersection(*(set(v[3]) for v in loaded.values())))
    if ref not in common:
        raise ValueError(f"reference antenna {ref} is not in every cal: {common}")
    if static:
        data = subtract_static_visibility(data, load_static_visibility(static)["static_vis"])
    mapping = AntennaMapping.load(layout_csv)
    mapping = mapping.with_inactive([a for a in mapping.active_antennas() if a not in common])
    fs = fringe_stop(data, mapping, ref_ant=ref, source="sun", sign=-1, min_alt_deg=10.0)
    fmhz = np.asarray(fs["freq_mhz"])
    assert np.allclose(fmhz, freq)
    tgt = list(fs["target_aids"])
    nt = int(np.asarray(fs["vis_for_calibration"]).shape[0])
    V = np.asarray(fs["vis_for_calibration"]).mean(axis=0)  # (F, n_bl)
    layout = pd.read_csv(layout_csv).set_index("antenna")
    chosen, dist = choose_baselines(baselines, ref, common, layout)

    rows = []
    colors = ["C3", "C0", "C2", "C1", "C4", "C5"]
    n = len(chosen)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 6.6), squeeze=False, sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1.0]})
    for c, t in enumerate(chosen):
        k = tgt.index(t)
        top, bot = axes[0][c], axes[1][c]
        top.plot(freq, np.degrees(np.angle(V[:, k])), ".", ms=1.0, color="0.45", rasterized=True,
                 label=f"data {day} fringe-stopped ({nt} int.)")
        for col, (name, (row, w, _, _)) in zip(colors, loaded.items()):
            corr = w[row[ref]] * np.conj(w[row[t]])
            res = np.angle(V[:, k] * corr)
            rms = float(np.degrees(np.sqrt(np.mean(res ** 2))))
            med = float(np.degrees(np.median(np.abs(res))))
            rows.append(dict(baseline=f"{ref}-{t}", length_m=round(dist[t], 2), cal=name,
                             cal_path=cals[name], rms_full_deg=rms, median_abs_deg=med))
            top.plot(freq, np.degrees(np.angle(np.conj(corr))), "-", lw=0.5, color=col, alpha=0.8,
                     label=f"{name} cal prediction")
            bot.plot(freq, np.degrees(res), ".", ms=1.0, color=col, rasterized=True,
                     label=f"{name}: rms {rms:.1f} deg, median|res| {med:.1f}")
        top.set_ylim(-185, 185); top.set_yticks([-180, -90, 0, 90, 180])
        top.set_title(f"baseline {ref}-{t} ({dist[t]:.1f} m)", fontsize=10)
        top.legend(fontsize=6.5, loc="lower left"); top.grid(alpha=0.25)
        bot.axhline(0, color="k", lw=0.6); bot.set_ylim(-90, 90); bot.grid(alpha=0.25)
        bot.legend(fontsize=6.5, loc="lower left"); bot.set_xlabel("frequency (MHz)")
        if c == 0:
            top.set_ylabel("fringe-stopped phase (deg)"); bot.set_ylabel("residual after cal (deg)")
    fig.suptitle(f"Sun {day} {t0:%H:%M}-{t1:%H:%M} UTC (alt {alt_max:.1f}), ref {ref}, "
                 f"static {'subtracted' if static else 'none'}: " + " vs ".join(cals), fontsize=11)
    fig.tight_layout()
    tag = tag or f"{day}_" + "_vs_".join(cals)
    png = os.path.join(out, f"sawtooth_{tag}.png")
    fig.savefig(png, dpi=130); plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f"sawtooth_{tag}.csv"), index=False, float_format="%.2f")
    json.dump(dict(day=day, window=[t0.isoformat(), t1.isoformat()], n_integrations=nt, cals=cals,
                   static=static, layout=layout_csv, baselines=[f"{ref}-{t}" for t in chosen]),
              open(os.path.join(out, f"sawtooth_{tag}.json"), "w"), indent=1)
    print(df.to_string(index=False))
    print(f"\nimgcat {png}")
    return png, df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True, help="day-B date, UTC (YYYY-MM-DD); 1 h Sun window centred on the peak")
    ap.add_argument("--cal", action="append", required=True, metavar="NAME=PATH",
                    help="calibration h5 to test, repeatable; NAME is the legend label")
    ap.add_argument("--static", default=None, help="night static npz to subtract from the day-B data")
    ap.add_argument("--baselines", default="longest:3",
                    help="'longest:N', 'shortest:N', or a comma list of target antennas (default longest:3)")
    ap.add_argument("--layout")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ref", type=int, default=None, help="plot reference antenna (default: first cal's ref)")
    a = ap.parse_args(argv)
    cals = {}
    for item in a.cal:
        name, path = item.split("=", 1)
        cals[name] = path
    run(a.day, cals, a.static, a.baselines, a.out, a.layout, a.minutes, a.tag, a.ref)


if __name__ == "__main__":
    main()
