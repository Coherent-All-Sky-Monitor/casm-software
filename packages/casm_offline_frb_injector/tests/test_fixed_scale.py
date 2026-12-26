"""Fixed-scale injection puts the pulse in at the given scale, with no SNR correction."""

from __future__ import annotations

import pytest

from casm_io.filterbank import FilterbankFile, write_filterbank
from casm_offline_frb_injector.inject_frb_dedigitized import inject_into_file, inject_synthetic
from casm_offline_frb_injector.reference_scales import compute_scale_table

# A small band keeps each injection under a second.
SMALL = dict(fch1=470.0, foff=-0.5, nchans=64, tsamp=1e-3, nsamples=4096, verbose=False)
PULSE = dict(dm=50.0, target_snr=20.0, fwhm_samples=4)


@pytest.fixture
def noise_file(tmp_path):
    """A filterbank of noise with a weak pulse, written by the injector itself."""
    data, _, header = inject_synthetic(**PULSE, fixed_scale=0.0, seed=1, **SMALL)
    path = tmp_path / "noise.fil"
    write_filterbank(filepath=str(path), data=data, header=header, nbits=8)
    return path


def test_fixed_scale_is_used_as_given():
    _, meta, _ = inject_synthetic(**PULSE, fixed_scale=3.0, seed=2, **SMALL)
    assert meta["fixed_scale_mode"]
    assert meta["scale_factor"] == 3.0


def test_snr_follows_the_fixed_scale():
    # The scale that fb_std predicts for the target SNR, then twice that.
    _, meta, _ = inject_synthetic(**PULSE, fixed_scale=1.0, seed=3, **SMALL)
    scale = meta["fb_std"] / meta["noise_std_float"]
    _, low, _ = inject_synthetic(**PULSE, fixed_scale=scale, seed=3, **SMALL)
    _, high, _ = inject_synthetic(**PULSE, fixed_scale=2 * scale, seed=3, **SMALL)
    assert high["measured_snr"] / low["measured_snr"] == pytest.approx(2.0, rel=0.15)


def test_adaptive_mode_still_reaches_the_target():
    _, meta, _ = inject_synthetic(**PULSE, seed=4, **SMALL)
    assert not meta["fixed_scale_mode"]
    assert meta["measured_snr"] == pytest.approx(PULSE["target_snr"], rel=0.05)


def test_reference_scale_gives_the_target_snr_on_its_file(noise_file):
    table = compute_scale_table(str(noise_file), snrs=[20.0], fwhms=[4], dm=50.0)
    assert table["scales"].shape == (1, 1)
    scale = float(table["scales"][0, 0])
    _, meta, _ = inject_into_file(str(noise_file), **PULSE, fixed_scale=scale, seed=5,
                                  verbose=False)
    assert meta["measured_snr"] == pytest.approx(20.0, rel=0.2)


def test_injected_file_header_round_trips(noise_file, tmp_path):
    data, _, header = inject_into_file(str(noise_file), **PULSE, fixed_scale=2.0, seed=6,
                                       verbose=False)
    out = tmp_path / "injected.fil"
    write_filterbank(filepath=str(out), data=data, header=header, nbits=8)
    reread = FilterbankFile(str(out), verbose=False)
    assert reread.nchans == SMALL["nchans"]
    assert reread.header["tsamp"] == pytest.approx(SMALL["tsamp"])
