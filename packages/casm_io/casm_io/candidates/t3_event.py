"""T3 event folders: reader for schema 1 and 2, and the schema-2 writer helpers.

Layout and field definitions: docs/t3_events.md. The writer helpers keep the
schema in one place; casm_t3 builds an event folder by calling them.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from casm_io.candidates import hella_mask as _hm

__all__ = [
    "T3Event", "load_event", "summary_from_card", "write_sidecars", "write_summary",
    "write_manifest", "product_names", "hella_mask_block", "parse_slack",
    "trials_table", "clusters_table", "beams_table", "cluster_beams",
    "T1_COLUMNS", "CLUSTER_COLUMNS", "BEAM_COLUMNS",
]

SCHEMA = 2
KINDS = ("candidate", "synthetic_replay")

T1_COLUMNS = ["dt_s", "beam", "dm", "snr", "width_idx", "cluster_id", "in_trigger_gulp",
              "origin"]
CLUSTER_COLUMNS = ["id", "peak_dt_s", "peak_beam", "peak_dm", "peak_snr", "peak_width_idx",
                   "n_trials", "n_beams", "beams", "sky_extent_deg", "dm_lo", "dm_hi",
                   "outcome", "detail"]
BEAM_COLUMNS = ["beam", "alt_deg", "az_deg"]
_STR_COLUMNS = {"origin", "beams", "outcome", "detail"}
_INT_COLUMNS = {"beam", "width_idx", "cluster_id", "in_trigger_gulp", "id", "peak_beam",
                "peak_width_idx", "n_trials", "n_beams"}

# card keys the summary keeps under their card names (Slack caption, casm_monitor read them)
CARD_FIELDS = ("candname", "event_utc", "snr", "dm", "width", "beam", "local_beam", "stream",
               "samp", "n_beams", "n_members", "sky_extent_deg", "trigger_reason", "source",
               "sky", "data_available")
PROVENANCE_KEYS = ("obs_utc_start", "weights_id", "beam_fwhm_x_deg", "beam_fwhm_y_deg",
                   "t2d_commit", "t3_commit", "hella_binary_md5", "hella_cfg_sha256",
                   "hella_flag", "sub_incoh", "utc_clock")
DUMP_KEYS = ("utc_start", "utc_stop", "sample0", "nsamp", "host")


@dataclass(eq=False)
class T3Event:
    """One event folder, schema 1 or 2, in the schema-2 shapes."""
    path: Path
    candname: str
    schema: int
    summary: dict               # schema-2 summary keys; built from the card for schema 1
    trials: pd.DataFrame        # T1_COLUMNS
    clusters: pd.DataFrame      # CLUSTER_COLUMNS
    beams: pd.DataFrame         # BEAM_COLUMNS
    mask: Optional[_hm.MaskWindow]
    slack: list                 # one dict per .slack line, see parse_slack
    fil: Optional[Path]
    png: Optional[Path]
    raw_png: Optional[Path]
    manifest: Optional[dict]    # schema 2 only
    complete: bool              # schema 2: manifest present and every file in it checks out
    problems: list = field(default_factory=list)   # why complete is False, or other findings


# ---------------------------------------------------------------------------
# tables from the card
# ---------------------------------------------------------------------------

def trials_table(card: dict) -> pd.DataFrame:
    """T1 table from `gulp.trials` and `context.members`, sorted by dt_s.

    A row in both arrays appears once with origin "both"; a repeated identical
    row inside one array stays repeated, so cluster n_trials still add up.
    Rows only in `context.members` get cluster_id -1 and in_trigger_gulp 0.
    """
    trials = (card.get("gulp") or {}).get("trials") or []
    members = (card.get("context") or {}).get("members") or []
    avail = Counter(tuple(m[:5]) for m in members)
    rows = []
    for t in trials:
        key = tuple(t[:5])
        if avail[key] > 0:
            avail[key] -= 1
            origin = "both"
        else:
            origin = "gulp"
        rows.append((*key, int(t[5]), 1, origin))
    for m in members:
        key = tuple(m[:5])
        if avail[key] > 0:
            avail[key] -= 1
            rows.append((*key, -1, 0, "context"))
    df = pd.DataFrame(rows, columns=T1_COLUMNS)
    return _typed(df).sort_values("dt_s", kind="stable").reset_index(drop=True)


def clusters_table(card: dict) -> pd.DataFrame:
    """Cluster table of the trigger gulp, in the card's order (descending peak S/N)."""
    rows = []
    for cl in (card.get("gulp") or {}).get("clusters") or []:
        dt, beam, dm, snr, width = cl["peak"]
        rows.append((cl["id"], dt, beam, dm, snr, width, cl["n_trials"], len(cl["beams"]),
                     ";".join(f"{int(b)}:{float(s)!r}" for b, s in cl["beams"]),
                     cl.get("sky_extent_deg"), cl.get("dm_lo"), cl.get("dm_hi"),
                     cl.get("outcome", ""), cl.get("detail", "")))
    return _typed(pd.DataFrame(rows, columns=CLUSTER_COLUMNS))


def beams_table(card: dict) -> pd.DataFrame:
    """Beam pointings of the weights in force: beam, alt_deg, az_deg."""
    pt = card.get("pointings") or {}
    alt, az = pt.get("alt_deg") or [], pt.get("az_deg") or []
    if len(alt) != len(az):
        raise ValueError(f"pointings alt_deg ({len(alt)}) and az_deg ({len(az)}) differ")
    return _typed(pd.DataFrame({"beam": np.arange(len(alt)), "alt_deg": alt, "az_deg": az},
                               columns=BEAM_COLUMNS))


def cluster_beams(beams_field: str) -> list:
    """Parse a clusters.csv `beams` cell into [(beam, snr), ...]."""
    out = []
    for item in str(beams_field).split(";"):
        if item:
            b, s = item.split(":")
            out.append((int(b), float(s)))
    return out


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c in _STR_COLUMNS:
            df[c] = df[c].fillna("").astype(str)
        elif c in _INT_COLUMNS:
            df[c] = df[c].astype("int64")
        else:
            df[c] = df[c].astype("float64")
    return df


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def product_names(candname: str, *, mask: bool = True) -> dict:
    """The schema-2 file names of an event; `mask` False when no hella record covered it."""
    return {
        "png": f"{candname}.png", "raw_png": f"{candname}_raw.png",
        "json": f"{candname}.json", "fil": f"{candname}.fil",
        "mask": f"{candname}.mask.npz" if mask else None,
        "t1": f"{candname}.t1.csv", "clusters": f"{candname}.clusters.csv",
        "beams": f"{candname}.beams.csv", "manifest": f"{candname}.manifest.json",
    }


def hella_mask_block(win: Optional[_hm.MaskWindow], file: Optional[str] = None,
                     reason: str = "no hella record covered the dump") -> dict:
    """The summary's `hella_mask` entry for a window, or the null form when nothing is covered."""
    if win is None or not win.coverage.any():
        return {"file": None, "reason": reason}
    return {"file": file, **_hm.summarize(win)}


def summary_from_card(card: dict, *, products: dict, dump: dict, provenance: dict,
                      hella_mask: Optional[dict], kind: str = "candidate") -> dict:
    """The schema-2 summary dict for a trigger card.

    `products` maps role to file name (see `product_names`); `dump` carries
    utc_start, utc_stop, sample0, nsamp, host; `provenance` the keys of
    PROVENANCE_KEYS the caller knows (obs_utc_start, weights_id and the beam
    FWHMs default to the card's values); `hella_mask` is `hella_mask_block`'s
    result. Cards without a `gulp` block (fast path, before the v2 card) give
    None for the trigger counts.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    gulp = card.get("gulp")
    pt = card.get("pointings") or {}
    sky = card.get("sky") or {}
    out = {"schema": SCHEMA}
    for k in CARD_FIELDS:
        out[k] = card.get(k)
    width = card.get("width")
    tsamp = (gulp or {}).get("tsamp_s", _hm.TSAMP_S)
    out["width_ms"] = None if width is None else round(2 ** int(width) * tsamp * 1e3, 6)
    g = gulp or {}
    clusters = g.get("clusters")
    out["trigger"] = {
        "gulp": g.get("gulp"),
        "n_trials_total": g.get("n_trials_total"),
        "n_clusters_total": g.get("n_clusters_total"),
        "n_gulp_dup": (None if clusters is None else
                       sum(1 for c in clusters if c.get("outcome") == "also_triggerable")),
        "trials_truncated": g.get("trials_truncated"),
        "clusters_truncated": g.get("clusters_truncated"),
        "n_raw": g.get("n_raw"),
        "n_width_dropped": g.get("n_width_dropped"),
        "n_shed": g.get("n_shed"),
        "samp_lo": g.get("samp_lo"),
        "samp_hi": g.get("samp_hi"),
        "context_window_s": (card.get("context") or {}).get("window_s"),
    }
    out["rules"] = g.get("rules")
    out["storm"] = g.get("storm")
    out["dump"] = {**{k: None for k in DUMP_KEYS}, **dump}
    out["products"] = dict(products)
    prov = {
        "obs_utc_start": g.get("utc_start"),
        "weights_id": g.get("weights_id") or pt.get("weights_id") or sky.get("weights_id"),
        "beam_fwhm_x_deg": pt.get("beam_fwhm_x_deg"),
        "beam_fwhm_y_deg": pt.get("beam_fwhm_y_deg"),
    }
    prov = {**{k: None for k in PROVENANCE_KEYS}, **prov}
    prov.update({k: v for k, v in provenance.items() if v is not None})
    out["provenance"] = prov
    out["hella_mask"] = hella_mask if hella_mask is not None else {
        "file": None, "reason": "not recorded"}
    out["kind"] = kind
    return out


def _legacy_summary(card: dict, names: dict) -> dict:
    """Schema-2 shaped summary of a schema-1 card: what the card holds, None for the rest."""
    dump = {"utc_start": card.get("dump_utc_start"), "utc_stop": card.get("dump_utc_stop"),
            "sample0": None, "nsamp": card.get("n_samples"), "host": card.get("host")}
    return summary_from_card(
        card, products=names, dump=dump, provenance={},
        hella_mask={"file": None, "reason": "schema 1 event, no hella record"})


# ---------------------------------------------------------------------------
# writer helpers
# ---------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


def _atomic_write(path: Path, data: bytes) -> Path:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    return _atomic_write(path, df.to_csv(index=False, lineterminator="\n").encode())


def write_sidecars(event_dir, candname: str, card: dict) -> list:
    """Write `<candname>.t1.csv`, `.clusters.csv`, `.beams.csv` from a trigger card.

    Returns the three paths.
    """
    d = Path(event_dir)
    names = product_names(candname)
    return [_write_csv(d / names["t1"], trials_table(card)),
            _write_csv(d / names["clusters"], clusters_table(card)),
            _write_csv(d / names["beams"], beams_table(card))]


def write_summary(event_dir, candname: str, summary: dict) -> Path:
    """Write `<candname>.json` (indent 2); the summary's candname must match."""
    if summary.get("candname") not in (None, candname):
        raise ValueError(f"summary candname {summary.get('candname')!r} != {candname!r}")
    text = json.dumps(summary, indent=2, default=_json_default)
    return _atomic_write(Path(event_dir) / f"{candname}.json", (text + "\n").encode())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(event_dir, candname: str) -> Path:
    """Write `<candname>.manifest.json` last: size and sha256 of every `<candname>*` file.

    Skips the manifest itself and `.tmp` files. Call after every other product.
    """
    d = Path(event_dir)
    own = f"{candname}.manifest.json"
    files = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.name.startswith(candname) and p.name != own \
                and not p.name.endswith(".tmp"):
            files[p.name] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    text = json.dumps({"schema": SCHEMA, "files": files}, indent=2)
    return _atomic_write(d / own, (text + "\n").encode())


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------

def parse_slack(text: str) -> list:
    """Parse `.slack` text, one dict per non-empty line.

    Keys: status ("posted", "skipped" or "unknown"), time (ISO string), ts,
    channel, kind ("main", "raw" or "raw_unthreaded"), reason ("stale" for skipped
    lines), line.
    A posted line without `kind=` is a schema-1 marker and reads kind "main".
    """
    out = []
    for line in text.splitlines():
        tok = line.split()
        if not tok:
            continue
        rec = {"status": "unknown", "time": None, "ts": None, "channel": None, "kind": None,
               "reason": None, "line": line}
        if tok[0] == "posted" and len(tok) >= 2:
            kv = dict(t.split("=", 1) for t in tok[2:] if "=" in t)
            rec.update(status="posted", time=tok[1], ts=kv.get("ts"),
                       channel=kv.get("channel"), kind=kv.get("kind", "main"))
        elif tok[0] == "skipped" and len(tok) >= 2:
            rec.update(status="skipped", reason=tok[1], time=tok[2] if len(tok) > 2 else None)
        out.append(rec)
    return out


def _read_csv(path: Path, columns: list, problems: list) -> pd.DataFrame:
    if not path.is_file():
        problems.append(f"missing {path.name}")
        return _typed(pd.DataFrame({c: [] for c in columns}))
    df = pd.read_csv(path, float_precision="round_trip", keep_default_na=False,
                     na_values=[""])
    missing = [c for c in columns if c not in df.columns]
    if missing:
        problems.append(f"{path.name} lacks columns {missing}")
        return _typed(pd.DataFrame({c: [] for c in columns}))
    return _typed(df[columns])


def _check_manifest(d: Path, candname: str, summary: dict, verify: bool, problems: list):
    """Load the manifest and append a problem per mismatch. Returns the manifest or None."""
    mpath = d / f"{candname}.manifest.json"
    if not mpath.is_file():
        problems.append("no manifest: the folder is incomplete")
        return None
    try:
        manifest = json.loads(mpath.read_text())
        files = manifest["files"]
    except (ValueError, KeyError, TypeError):
        problems.append("manifest unreadable")
        return None
    for name, info in sorted(files.items()):
        p = d / name
        if not p.is_file():
            problems.append(f"missing {name}")
        elif p.stat().st_size != info.get("bytes"):
            problems.append(f"{name} has {p.stat().st_size} bytes, manifest says {info.get('bytes')}")
        elif verify and _sha256(p) != info.get("sha256"):
            problems.append(f"{name} sha256 differs from the manifest")
    if f"{candname}.json" not in files:
        problems.append("manifest does not list the summary json")
    for role, name in (summary.get("products") or {}).items():
        if name and role != "manifest" and name not in files:
            problems.append(f"product {name} is not in the manifest")
    return manifest


def load_event(event_dir, *, verify: bool = False, load_mask: bool = True) -> T3Event:
    """Load an event folder of schema 1 or 2.

    `verify` re-hashes every manifest file (the .fil is large); without it the
    manifest check compares sizes. `load_mask` False skips reading mask.npz.
    Raises FileNotFoundError when `<candname>.json` is absent.
    """
    d = Path(event_dir)
    cand = d.name
    jpath = d / f"{cand}.json"
    if not jpath.is_file():
        raise FileNotFoundError(f"{jpath}: no event summary or card")
    doc = json.loads(jpath.read_text())
    schema = int(doc.get("schema", 1))
    if schema not in (1, 2):
        raise ValueError(f"{jpath}: unsupported event schema {schema}")
    problems: list = []
    if doc.get("candname") not in (None, cand):
        problems.append(f"folder name {cand} differs from json candname {doc.get('candname')}")

    def exists(name):
        return d / name if name and (d / name).is_file() else None

    names = product_names(cand)
    if schema == 1:
        present = {k: (v if exists(v) else None) for k, v in names.items()
                   if k in ("png", "json", "fil")}
        summary = _legacy_summary(doc, {**{k: None for k in names}, **present})
        summary["schema"] = 1
        trials, clusters, beams = trials_table(doc), clusters_table(doc), beams_table(doc)
        mask, manifest = None, None
        png, fil, raw_png = exists(names["png"]), exists(names["fil"]), None
        if png is None:
            problems.append(f"missing {names['png']}")
        complete = png is not None
    else:
        summary = doc
        listed = summary.get("products") or {}

        def pname(role):
            return listed.get(role) or names[role]

        trials = _read_csv(d / pname("t1"), T1_COLUMNS, problems)
        clusters = _read_csv(d / pname("clusters"), CLUSTER_COLUMNS, problems)
        beams = _read_csv(d / pname("beams"), BEAM_COLUMNS, problems)
        mask_name = (summary.get("hella_mask") or {}).get("file")
        mask = None
        if mask_name and load_mask:
            if exists(mask_name):
                mask = _hm.load_event_mask(d / mask_name)
            else:
                problems.append(f"missing {mask_name}")
        png, fil, raw_png = (exists(pname("png")), exists(pname("fil")),
                             exists(pname("raw_png")))
        manifest = _check_manifest(d, cand, summary, verify, problems)
        complete = not problems
    slack = parse_slack((d / ".slack").read_text()) if (d / ".slack").is_file() else []
    return T3Event(d, cand, schema, summary, trials, clusters, beams, mask, slack,
                   fil, png, raw_png, manifest, complete, problems)
