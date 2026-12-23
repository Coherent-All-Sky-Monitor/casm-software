"""Tests for CandidateMatcher time-window matching and the expected-sample
prediction used by HellaRunner.

The time window exists so a same-DM noise peak elsewhere in the file does
not count as a recovered injection; these tests pin that behaviour.
"""

import numpy as np
import pandas as pd
import pytest

from casm_offline_frb_injector.inject_frb import GaussianPulse
from casm_offline_frb_injector.run_hella import CandidateMatcher, HellaRunner


def _cand(dm: float, sample_index: int, snr: float) -> dict:
    return {"dm": dm, "sample_index": sample_index, "snr": snr}


class TestCandidateMatcher:
    def test_matches_candidate_inside_time_window(self):
        matcher = CandidateMatcher()
        df = pd.DataFrame([_cand(dm=100.0, sample_index=5000, snr=12.0)])
        result = matcher.match(df, dm_true=100.0, expected_sample=5010, fwhm_samples=16.0)
        assert result["detected"] == 1
        assert result["best"]["snr"] == 12.0

    def test_rejects_same_dm_candidate_outside_time_window(self):
        # Right DM, wrong place in the file: a noise peak, not the injection.
        matcher = CandidateMatcher()
        df = pd.DataFrame([_cand(dm=100.0, sample_index=20000, snr=12.0)])
        result = matcher.match(df, dm_true=100.0, expected_sample=5000, fwhm_samples=16.0)
        assert result["detected"] == 0
        assert result["best"] is None

    def test_falls_back_to_dm_only_without_expected_sample(self):
        # Old manifests have no position column; DM-only matching remains.
        matcher = CandidateMatcher()
        df = pd.DataFrame([_cand(dm=100.0, sample_index=20000, snr=12.0)])
        result = matcher.match(df, dm_true=100.0)
        assert result["detected"] == 1

    def test_picks_highest_snr_within_windows(self):
        matcher = CandidateMatcher()
        df = pd.DataFrame([
            _cand(dm=100.0, sample_index=4990, snr=8.0),
            _cand(dm=101.0, sample_index=5005, snr=15.0),
            _cand(dm=100.0, sample_index=30000, snr=50.0),  # out of window
        ])
        result = matcher.match(df, dm_true=100.0, expected_sample=5000, fwhm_samples=16.0)
        assert result["n_matches"] == 2
        assert result["best"]["snr"] == 15.0


class TestExpectedSample:
    def _runner(self, tmp_path) -> HellaRunner:
        return HellaRunner(input_dir=tmp_path, versions=[], gpu_list=[0])

    def test_matches_injector_pulse_center(self, tmp_path, monkeypatch):
        runner = self._runner(tmp_path)
        nsamples = 32768

        # The runner reads nsamples from the filterbank header; stand in
        # for that so the test needs no file on disk.
        class _FakeFil:
            def __init__(self, path, verbose=False):
                self.nsamples = nsamples

        monkeypatch.setattr("casm_offline_frb_injector.run_hella.FilterbankFile", _FakeFil)

        row = pd.Series({"dm": 150.0, "fwhm_samples": 8.0, "position": 0.3})
        expected = runner._expected_sample(tmp_path / "fake.fil", row)

        reference = GaussianPulse(
            fwhm_samples=8.0, dm=150.0, nsamples=nsamples, position=0.3
        ).pulse_center
        assert expected == reference

    def test_returns_none_for_legacy_manifest_without_position(self, tmp_path):
        runner = self._runner(tmp_path)
        row = pd.Series({"dm": 150.0, "fwhm_samples": 8.0})
        assert runner._expected_sample(tmp_path / "fake.fil", row) is None

    def test_returns_none_for_nan_position(self, tmp_path):
        runner = self._runner(tmp_path)
        row = pd.Series({"dm": 150.0, "fwhm_samples": 8.0, "position": np.nan})
        assert runner._expected_sample(tmp_path / "fake.fil", row) is None
