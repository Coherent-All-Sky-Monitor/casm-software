"""Tests for casm_io.candidates.t3_event: schema 1 and 2 loading and the schema-2 writers."""

import hashlib
import json
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from casm_io.candidates import hella_mask as hm
from casm_io.candidates import load_event, t3_event as t3
from casm_io.site import site_path
from tests.hmask_builders import UTC, gulp, make_header, write_chunk

CAND = "test_event"
SLACK_V1 = "posted 2026-10-13T19:26:07+00:00 ts=1791919554.587949\n"
SLACK_V2 = ("posted 2026-10-14T01:00:00+00:00 ts=1791919554.587949 channel=C0123ABC kind=main\n"
            "posted 2026-10-14T01:00:05+00:00 ts=1791919560.000100 channel=C0123ABC kind=raw\n")


@pytest.fixture
def card():
    repeated = [-3.9374, 387, 101.0, 9.0, 1, 1]
    trials = [repeated, repeated.copy()] + [
        [i / 4, 285, 100.0 + i, 14.0, 5, i % 4] for i in range(11)]
    members = [row[:5] for row in trials[:9]] + [
        [-i / 2, 12, 80.0, 8.0, 2] for i in range(1, 5)]
    clusters = [
        dict(id=0, peak=[0.0, 285, 188.983, 14.0, 5], n_trials=271,
             beams=[[285, 14.0], [327, 13.19]], sky_extent_deg=5.0,
             dm_lo=132.164, dm_hi=213.695, outcome="triggered"),
        *[dict(id=i, peak=[float(i), 12, 80.0, 8.0, 2], n_trials=3,
               beams=[[12, 8.0]], sky_extent_deg=0.0, dm_lo=79.0, dm_hi=81.0,
               outcome="also_triggerable" if i < 3 else "rejected", detail="gulp_dup")
          for i in range(1, 4)],
    ]
    return dict(
        candname=CAND, event_utc="2026-10-13T19:24:35.960+00:00", snr=14.0, dm=188.983,
        width=5, beam=285, local_beam=29, stream=4, samp=3545723, n_beams=2,
        n_members=271, sky_extent_deg=5.0, trigger_reason="test", source="blind",
        sky={}, data_available=False, host="test-node", n_samples=5568,
        dump_utc_start="2026-10-13-19:24:33.960", dump_utc_stop="2026-10-13-19:24:39.789",
        pointings=dict(alt_deg=[60.0] * 512, az_deg=[i * 360 / 512 for i in range(512)],
                       weights_id="test-weights", beam_fwhm_x_deg=19.326, beam_fwhm_y_deg=4.131),
        gulp=dict(utc_start=UTC, gulp=432, trials=trials, clusters=clusters,
                  n_trials_total=2243, n_clusters_total=190, trials_truncated=False,
                  clusters_truncated=False, n_raw=3669, n_width_dropped=1426, n_shed=0,
                  samp_lo=3537984, samp_hi=3546175, rules={"tiers": {"B": 12.0}}, storm=False),
        context=dict(window_s=4.0, members=members),
    )


def schema1_dir(tmp_path, card, *, png=True, fil=True, slack=SLACK_V1):
    d = tmp_path / card["candname"]
    d.mkdir()
    (d / f"{card['candname']}.json").write_text(json.dumps(card))
    if png:
        (d / f"{card['candname']}.png").write_bytes(b"\x89PNG fake")
    if fil:
        (d / f"{card['candname']}.fil").write_bytes(b"fil bytes")
    if slack:
        (d / ".slack").write_text(slack)
    return d


def expected_rows(card):
    """(both, gulp_only, context_only) row counts per distinct trial, from the multisets."""
    t = Counter(tuple(r[:5]) for r in card["gulp"]["trials"])
    m = Counter(tuple(r[:5]) for r in card["context"]["members"])
    both = {k: min(t[k], m[k]) for k in t.keys() & m.keys()}
    return (both, {k: t[k] - both.get(k, 0) for k in t if t[k] > both.get(k, 0)},
            {k: m[k] - both.get(k, 0) for k in m if m[k] > both.get(k, 0)})


def make_mask_root(tmp_path):
    """Synthetic hella records for beam 285 (stream beams 284-287), returns the window."""
    h = make_header(beam0=284)
    per = lambda g: {285: dict(reasons={9: 1}, st=[(5, g + 1)], whole=[4] if g else [])}
    write_chunk(tmp_path / "hmask", h, [gulp(h, g, 9003 + g * 128, per(g)) for g in range(2)])
    return hm.window_mask(tmp_path / "hmask", UTC, 285, 9003 + 30, 200), h


def build_schema2(tmp_path, card, win, kind="candidate", manifest=True):
    cand = card["candname"]
    d = tmp_path / "out" / cand
    d.mkdir(parents=True)
    names = t3.product_names(cand, mask=win is not None)
    t3.write_sidecars(d, cand, card)
    if win is not None:
        hm.save_event_mask(d / names["mask"], win)
    for role in ("png", "raw_png", "fil"):
        (d / names[role]).write_bytes(f"{role} bytes".encode() * 10)
    block = t3.hella_mask_block(win, names["mask"])
    prov = {"t2d_commit": "abc123", "t3_commit": "def456", "hella_binary_md5": "f" * 32,
            "hella_cfg_sha256": win.headers[0].cfg_sha256 if win else None,
            "hella_flag": {"flag1": 0, "flag2": 3, "st_mmin": 16}, "sub_incoh": False,
            "utc_clock": "test system clock"}
    dump = {"utc_start": card["dump_utc_start"], "utc_stop": card["dump_utc_stop"],
            "sample0": 9033, "nsamp": 200, "host": card["host"]}
    summary = t3.summary_from_card(card, products=names, dump=dump, provenance=prov,
                                   hella_mask=block, kind=kind)
    t3.write_summary(d, cand, summary)
    if manifest:
        t3.write_manifest(d, cand)
    return d, summary


# ---------------------------------------------------------------------------
# schema 1
# ---------------------------------------------------------------------------

def test_schema1_summary_built_from_card(tmp_path, card):
    ev = load_event(schema1_dir(tmp_path, card))
    s = ev.summary
    assert (ev.schema, s["schema"], ev.candname) == (1, 1, CAND)
    for k in t3.CARD_FIELDS:
        assert s[k] == card[k], k
    assert s["data_available"] is False and s["candname"] == CAND
    assert s["width_ms"] == 33.554432
    assert s["trigger"] == {
        "gulp": 432, "n_trials_total": 2243, "n_clusters_total": 190, "n_gulp_dup": 2,
        "trials_truncated": False, "clusters_truncated": False, "n_raw": 3669,
        "n_width_dropped": 1426, "n_shed": 0, "samp_lo": 3537984, "samp_hi": 3546175,
        "context_window_s": 4.0}
    assert s["rules"] == card["gulp"]["rules"] and s["storm"] == card["gulp"]["storm"]
    assert s["dump"] == {"utc_start": "2026-10-13-19:24:33.960", "utc_stop": "2026-10-13-19:24:39.789",
                         "sample0": None, "nsamp": 5568, "host": "test-node"}
    assert s["products"]["png"] == f"{CAND}.png" and s["products"]["fil"] == f"{CAND}.fil"
    assert s["products"]["raw_png"] is None and s["products"]["mask"] is None
    p = s["provenance"]
    assert p["obs_utc_start"] == "2026-10-13-18:22:38" and p["weights_id"] == "test-weights"
    assert (p["beam_fwhm_x_deg"], p["beam_fwhm_y_deg"]) == (19.326, 4.131)
    assert set(p) == set(t3.PROVENANCE_KEYS) and p["t2d_commit"] is None
    assert s["hella_mask"]["file"] is None and "schema 1" in s["hella_mask"]["reason"]
    assert s["kind"] == "candidate"
    assert ev.mask is None and ev.raw_png is None and ev.manifest is None
    assert ev.png.name == f"{CAND}.png" and ev.fil.name == f"{CAND}.fil"
    assert ev.complete and ev.problems == []


def test_schema1_trials_dedupe_gulp_and_context(tmp_path, card):
    ev = load_event(schema1_dir(tmp_path, card))
    df = ev.trials
    assert list(df.columns) == ["dt_s", "beam", "dm", "snr", "width_idx", "cluster_id",
                                "in_trigger_gulp", "origin"]
    both, gonly, conly = expected_rows(card)
    assert sum(both.values()) == 9 and sum(gonly.values()) == 4 and sum(conly.values()) == 4
    assert len(df) == 17
    assert df["dt_s"].is_monotonic_increasing
    assert df["origin"].value_counts().to_dict() == {"both": 9, "gulp": 4, "context": 4}
    key = lambda r: (r.dt_s, r.beam, r.dm, r.snr, r.width_idx)
    for origin, exp in (("both", both), ("gulp", gonly), ("context", conly)):
        got = Counter(key(r) for r in df[df["origin"] == origin].itertuples())
        assert got == Counter(exp), origin
    ctx = df[df["origin"] == "context"]
    assert (ctx["cluster_id"] == -1).all() and (ctx["in_trigger_gulp"] == 0).all()
    ing = df[df["origin"] != "context"]
    assert (ing["in_trigger_gulp"] == 1).all() and (ing["cluster_id"] >= 0).all()
    ids = {tuple(r[:5]): r[5] for r in card["gulp"]["trials"]}
    for r in ing.itertuples():
        assert r.cluster_id == ids[key(r)]
    # identical rows repeated inside one array stay repeated
    rep = df[(df.dt_s == -3.9374) & (df.beam == 387)]
    assert len(rep) == 2 and (rep["origin"] == "both").all()
    assert str(df["beam"].dtype) == "int64" and str(df["dm"].dtype) == "float64"


def test_schema1_clusters_and_beams(tmp_path, card):
    ev = load_event(schema1_dir(tmp_path, card))
    cl = ev.clusters
    assert list(cl.columns) == t3.CLUSTER_COLUMNS and len(cl) == 4
    top = cl.iloc[0]
    assert (top["id"], top["peak_dt_s"], top["peak_beam"], top["peak_dm"], top["peak_snr"],
            top["peak_width_idx"], top["n_trials"], top["n_beams"]) == (0, 0.0, 285, 188.983, 14.0, 5, 271, 2)
    assert top["beams"] == "285:14.0;327:13.19" and t3.cluster_beams(top["beams"]) == [(285, 14.0), (327, 13.19)]
    assert top["outcome"] == "triggered" and top["dm_lo"] == 132.164 and top["dm_hi"] == 213.695
    assert cl.iloc[1]["outcome"] == "also_triggerable" and "gulp_dup" in cl.iloc[1]["detail"]
    bm = ev.beams
    assert list(bm.columns) == ["beam", "alt_deg", "az_deg"] and len(bm) == 512
    assert bm["beam"].tolist() == list(range(512))
    assert bm["alt_deg"].tolist() == card["pointings"]["alt_deg"]
    assert bm["az_deg"].tolist() == card["pointings"]["az_deg"]


def test_schema1_slack_marker_and_missing_pieces(tmp_path, card):
    d = schema1_dir(tmp_path, card, png=False, fil=False)
    ev = load_event(d)
    assert ev.slack == [{"status": "posted", "time": "2026-10-13T19:26:07+00:00",
                         "ts": "1791919554.587949", "channel": None, "kind": "main",
                         "reason": None, "line": SLACK_V1.strip()}]
    assert ev.png is None and ev.fil is None and not ev.complete
    assert any("png" in p for p in ev.problems)
    shutil.rmtree(d)
    d = schema1_dir(tmp_path, card, slack=None)
    assert load_event(d).slack == []


@pytest.mark.site
def test_schema1_real_card(tmp_path):
    name = "261013nnuclj"
    path = site_path("events_dir") / name / f"{name}.json"
    real = json.loads(path.read_text())
    d = tmp_path / name
    d.mkdir()
    shutil.copyfile(path, d / path.name)
    ev = load_event(d)
    both, gonly, conly = expected_rows(real)
    assert len(ev.trials) == sum(both.values()) + sum(gonly.values()) + sum(conly.values())
    assert len(ev.trials) < 2243 + 2653
    assert len(ev.clusters) == 190 and len(ev.beams) == 512
    assert ev.summary["trigger"]["n_gulp_dup"] == int(
        (ev.clusters["outcome"] == "also_triggerable").sum())
    assert (ev.trials["origin"] == "both").sum() == sum(both.values())


# ---------------------------------------------------------------------------
# schema 2
# ---------------------------------------------------------------------------

def test_schema2_write_then_load_roundtrip(tmp_path, card):
    win, _ = make_mask_root(tmp_path)
    d, summary = build_schema2(tmp_path, card, win)
    (d / ".slack").write_text(SLACK_V2)
    ev = load_event(d, verify=True)
    assert ev.schema == 2 and ev.complete and ev.problems == []
    assert ev.summary == json.loads(json.dumps(summary))
    assert ev.summary["schema"] == 2 and ev.summary["kind"] == "candidate"
    pd.testing.assert_frame_equal(ev.trials, t3.trials_table(card), check_exact=True)
    pd.testing.assert_frame_equal(ev.clusters, t3.clusters_table(card), check_exact=True)
    pd.testing.assert_frame_equal(ev.beams, t3.beams_table(card), check_exact=True)
    assert len(ev.trials) == 17 and len(ev.beams) == 512
    for k in ("combined", "static", "channel_flags", "sumthreshold", "whole_channel",
              "channel_reasons", "coverage", "searched"):
        np.testing.assert_array_equal(getattr(ev.mask, k), getattr(win, k), err_msg=k)
    assert ev.mask.gulps == win.gulps
    hmask = ev.summary["hella_mask"]
    assert hmask["file"] == f"{CAND}.mask.npz" and hmask["gulps"] == 2
    assert hmask["coverage"] == 1.0 and 0 < hmask["flagged_fraction"] < 1
    assert hmask["channels_fully_flagged"] >= 1 and hmask["static_channels"] == 3
    for k in ("png", "raw_png", "fil"):
        assert getattr(ev, k) == d / t3.product_names(CAND)[k]
    assert [s["kind"] for s in ev.slack] == ["main", "raw"]
    assert ev.slack[1]["channel"] == "C0123ABC" and ev.slack[1]["ts"] == "1791919560.000100"
    assert set(ev.manifest["files"]) == {f"{CAND}{x}" for x in (
        ".png", "_raw.png", ".json", ".fil", ".mask.npz", ".t1.csv", ".clusters.csv", ".beams.csv")}
    assert ev.manifest["schema"] == 2
    for name, info in ev.manifest["files"].items():
        raw = (d / name).read_bytes()
        assert info == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    assert load_event(d, load_mask=False).mask is None


def test_schema2_keeps_the_names_the_slack_caption_and_monitor_read(tmp_path, card):
    _, summary = build_schema2(tmp_path, card, make_mask_root(tmp_path)[0])
    for k in ("candname", "event_utc", "snr", "dm", "width", "beam", "local_beam", "stream",
              "samp", "n_beams", "n_members", "sky_extent_deg", "trigger_reason", "source",
              "sky", "data_available"):
        assert summary[k] == card[k], k
    assert summary["data_available"] is False
    dropped = {"gulp", "context", "pointings", "dump_dir", "dump_files"}
    assert not dropped & set(summary)
    assert summary["trigger"]["n_gulp_dup"] == 2 and summary["provenance"]["t2d_commit"] == "abc123"
    assert summary["dump"]["sample0"] == 9033 and summary["rules"]["tiers"]["B"] == 12.0


def test_schema2_without_mask(tmp_path, card):
    d, summary = build_schema2(tmp_path, card, None)
    assert summary["hella_mask"] == {"file": None, "reason": "no hella record covered the dump"}
    assert summary["products"]["mask"] is None
    ev = load_event(d, verify=True)
    assert ev.mask is None and ev.complete and ev.problems == []
    assert f"{CAND}.mask.npz" not in ev.manifest["files"]


def test_synthetic_replay_kind_and_bad_kind(tmp_path, card):
    _, summary = build_schema2(tmp_path, card, None, kind="synthetic_replay")
    assert summary["kind"] == "synthetic_replay"
    with pytest.raises(ValueError, match="kind"):
        t3.summary_from_card(card, products={}, dump={}, provenance={}, hella_mask=None, kind="x")


def test_manifest_missing_means_incomplete(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None, manifest=False)
    ev = load_event(d)
    assert not ev.complete and ev.manifest is None and "no manifest" in ev.problems[0]
    assert ev.summary["schema"] == 2 and len(ev.trials) == 17      # still readable


def test_manifest_detects_missing_resized_and_corrupt_files(tmp_path, card):
    win, _ = make_mask_root(tmp_path)
    d, _ = build_schema2(tmp_path, card, win)
    assert load_event(d, verify=True).complete
    raw = d / f"{CAND}_raw.png"
    data = raw.read_bytes()
    raw.write_bytes(bytes([data[0] ^ 1]) + data[1:])          # same size, one bit flipped
    assert load_event(d).complete                              # sizes only
    ev = load_event(d, verify=True)
    assert not ev.complete and ev.problems == [f"{CAND}_raw.png sha256 differs from the manifest"]
    raw.write_bytes(data[:-1])
    ev = load_event(d)
    assert not ev.complete and "bytes" in ev.problems[0]
    raw.unlink()
    ev = load_event(d)
    assert not ev.complete and ev.problems == [f"missing {CAND}_raw.png"] and ev.raw_png is None
    (d / f"{CAND}.mask.npz").unlink()
    assert any("mask.npz" in p for p in load_event(d).problems)


def test_manifest_written_before_a_product_leaves_it_unlisted(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None, manifest=False)
    raw = d / f"{CAND}_raw.png"
    saved = raw.read_bytes()
    raw.unlink()
    t3.write_manifest(d, CAND)
    raw.write_bytes(saved)                                     # arrives after the manifest
    ev = load_event(d)
    assert not ev.complete
    assert ev.problems == [f"product {CAND}_raw.png is not in the manifest"]


def test_manifest_unreadable(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None)
    (d / f"{CAND}.manifest.json").write_text("{not json")
    ev = load_event(d)
    assert not ev.complete and ev.problems == ["manifest unreadable"]


def test_manifest_skips_slack_itself_tmp_and_foreign_files(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None, manifest=False)
    (d / ".slack").write_text(SLACK_V2)
    (d / "notes.txt").write_text("x")
    (d / f"{CAND}.png.tmp").write_text("half")
    t3.write_manifest(d, CAND)
    t3.write_manifest(d, CAND)                                 # rewriting does not list itself
    files = json.loads((d / f"{CAND}.manifest.json").read_text())["files"]
    assert set(files) == {f"{CAND}{x}" for x in (
        ".png", "_raw.png", ".json", ".fil", ".t1.csv", ".clusters.csv", ".beams.csv")}
    assert not list(d.glob("*.manifest.json.tmp"))


def test_missing_csv_is_reported_not_fatal(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None)
    (d / f"{CAND}.beams.csv").unlink()
    ev = load_event(d)
    assert ev.beams.empty and list(ev.beams.columns) == t3.BEAM_COLUMNS
    assert f"missing {CAND}.beams.csv" in ev.problems and not ev.complete


# ---------------------------------------------------------------------------
# writers and tables
# ---------------------------------------------------------------------------

def test_csv_roundtrip_keeps_floats_commas_and_empty_fields(tmp_path, card):
    # the default pandas float parser misreads these three by one ulp
    card["gulp"]["trials"] += [[-0.1234567890123, 7, 1 / 3, 11.115, 2, 3],
                               [0.1, 8, 912.7555772777217, 175.65562060255903, 2, 3],
                               [0.2, 9, 299.71189053738476, 10.0, 2, 3]]
    card["gulp"]["clusters"].append({
        "id": 3, "peak": [0.5, 7, 333.3, 12.0, 2], "n_trials": 1, "beams": [],
        "sky_extent_deg": 0.0, "dm_lo": None, "dm_hi": 340.0, "outcome": "dm_below",
        "detail": 'tier B, peak "S/N" 12; rule, with comma'})
    card["gulp"]["clusters"].append({
        "id": 4, "peak": [0.6, 7, 333.3, 12.0, 2], "n_trials": 1, "beams": [[7, 12.0]],
        "sky_extent_deg": 0.0, "dm_lo": 1.0, "dm_hi": 2.0, "outcome": "NA", "detail": "None"})
    d = tmp_path / CAND
    d.mkdir()
    paths = t3.write_sidecars(d, CAND, card)
    assert [p.name for p in paths] == [f"{CAND}.t1.csv", f"{CAND}.clusters.csv", f"{CAND}.beams.csv"]
    assert not list(d.glob("*.tmp"))
    assert (d / f"{CAND}.t1.csv").read_text().splitlines()[0] == (
        "dt_s,beam,dm,snr,width_idx,cluster_id,in_trigger_gulp,origin")
    assert (d / f"{CAND}.clusters.csv").read_text().splitlines()[0] == (
        "id,peak_dt_s,peak_beam,peak_dm,peak_snr,peak_width_idx,n_trials,n_beams,beams,"
        "sky_extent_deg,dm_lo,dm_hi,outcome,detail")
    (d / f"{CAND}.json").write_text(json.dumps({**t3.summary_from_card(
        card, products={}, dump={}, provenance={}, hella_mask=None), "schema": 2}))
    ev = load_event(d)
    pd.testing.assert_frame_equal(ev.trials, t3.trials_table(card), check_exact=True)
    pd.testing.assert_frame_equal(ev.clusters, t3.clusters_table(card), check_exact=True)
    last = ev.clusters.iloc[-2]
    assert last["beams"] == "" and last["detail"] == 'tier B, peak "S/N" 12; rule, with comma'
    assert np.isnan(last["dm_lo"]) and last["n_beams"] == 0
    assert (ev.trials["dm"] == 1 / 3).sum() == 1
    assert ev.clusters.iloc[-1]["detail"] == "None" and ev.clusters.iloc[-1]["outcome"] == "NA"
    assert 912.7555772777217 in ev.trials["dm"].tolist()


def test_summary_without_gulp_block(tmp_path, card):
    old = {k: v for k, v in card.items() if k not in ("gulp", "data_available")}
    old["context"] = {"window_s": 4.0, "members": [[-1.0, 3, 100.0, 9.0, 4], [0.5, 4, 101.0, 8.0, 3]]}
    s = t3.summary_from_card(old, products={}, dump={"host": "h"}, provenance={}, hella_mask=None)
    assert s["trigger"]["gulp"] is None and s["trigger"]["n_gulp_dup"] is None
    assert s["rules"] is None and s["storm"] is None and s["data_available"] is None
    assert s["provenance"]["weights_id"] == "test-weights"      # from pointings
    assert s["provenance"]["obs_utc_start"] is None
    assert s["dump"] == {"utc_start": None, "utc_stop": None, "sample0": None, "nsamp": None, "host": "h"}
    assert s["hella_mask"] == {"file": None, "reason": "not recorded"}
    tr = t3.trials_table(old)
    assert tr["origin"].tolist() == ["context", "context"] and tr["cluster_id"].tolist() == [-1, -1]
    assert t3.clusters_table(old).empty and list(t3.clusters_table(old).columns) == t3.CLUSTER_COLUMNS
    assert width_ms_none({**old, "width": None}) is None


def width_ms_none(card):
    return t3.summary_from_card(card, products={}, dump={}, provenance={},
                                hella_mask=None)["width_ms"]


def test_provenance_caller_values_win_but_none_does_not_erase(card):
    s = t3.summary_from_card(card, products={}, dump={}, hella_mask=None, provenance={
        "weights_id": "override", "obs_utc_start": None, "t3_commit": "c0ffee", "extra": 1})
    p = s["provenance"]
    assert p["weights_id"] == "override" and p["obs_utc_start"] == "2026-10-13-18:22:38"
    assert p["t3_commit"] == "c0ffee" and p["extra"] == 1


def test_write_summary_checks_name_and_handles_numpy(tmp_path):
    with pytest.raises(ValueError):
        t3.write_summary(tmp_path, "a", {"candname": "b"})
    out = t3.write_summary(tmp_path, "a", {"candname": "a", "n": np.int64(3), "x": np.float32(0.5),
                                           "ok": np.bool_(True), "arr": np.arange(2)})
    assert json.loads(out.read_text()) == {"candname": "a", "n": 3, "x": 0.5, "ok": True, "arr": [0, 1]}
    assert out.read_text().startswith("{\n  ")


def test_hella_mask_block_null_when_uncovered(tmp_path):
    win, _ = make_mask_root(tmp_path)
    assert t3.hella_mask_block(win, "x.mask.npz")["file"] == "x.mask.npz"
    empty = hm.window_mask(tmp_path / "hmask", UTC, 285, 10**9, 50)
    assert t3.hella_mask_block(empty, "x.mask.npz") == {
        "file": None, "reason": "no hella record covered the dump"}
    assert t3.hella_mask_block(None, reason="why") == {"file": None, "reason": "why"}


def test_beams_table_validates_lengths():
    with pytest.raises(ValueError):
        t3.beams_table({"pointings": {"alt_deg": [1.0], "az_deg": []}})
    assert t3.beams_table({}).empty


# ---------------------------------------------------------------------------
# .slack and load errors
# ---------------------------------------------------------------------------

def test_parse_slack_both_formats_and_oddities():
    v1 = t3.parse_slack(SLACK_V1)
    assert [(r["status"], r["kind"], r["ts"], r["channel"]) for r in v1] == [
        ("posted", "main", "1791919554.587949", None)]
    v2 = t3.parse_slack(SLACK_V2)
    assert [(r["status"], r["kind"], r["ts"], r["channel"]) for r in v2] == [
        ("posted", "main", "1791919554.587949", "C0123ABC"),
        ("posted", "raw", "1791919560.000100", "C0123ABC")]
    assert v2[1]["time"] == "2026-10-14T01:00:05+00:00"
    stale = t3.parse_slack("skipped stale 2026-10-14T01:00:00+00:00\n")
    assert stale == [{"status": "skipped", "time": "2026-10-14T01:00:00+00:00", "ts": None,
                      "channel": None, "kind": None, "reason": "stale",
                      "line": "skipped stale 2026-10-14T01:00:00+00:00"}]
    odd = t3.parse_slack("posted 2026-10-14T01:00:00+00:00 ts=unknown\n\n???\n")
    assert [r["status"] for r in odd] == ["posted", "unknown"]
    assert odd[0]["ts"] == "unknown" and odd[1]["line"] == "???"
    assert t3.parse_slack("") == []


def test_slack_formats_load_from_disk(tmp_path, card):
    d, _ = build_schema2(tmp_path, card, None)
    (d / ".slack").write_text("skipped stale 2026-10-14T01:00:00+00:00\n")
    assert load_event(d).slack[0]["status"] == "skipped"
    (d / ".slack").write_text(SLACK_V2)
    assert [r["kind"] for r in load_event(d).slack] == ["main", "raw"]


def test_load_event_errors(tmp_path, card):
    with pytest.raises(FileNotFoundError):
        load_event(tmp_path / "nothing")
    d = tmp_path / "x"
    d.mkdir()
    (d / "x.json").write_text(json.dumps({"schema": 3}))
    with pytest.raises(ValueError, match="schema"):
        load_event(d)
    other = tmp_path / "renamed"
    other.mkdir()
    (other / "renamed.json").write_text(json.dumps(card))
    assert any("differs" in p for p in load_event(other).problems)
