"""Regression and quality gates for generate_beam_grid_exact.

Reference geometry: the deployed 2026-08-20 all-sky weights file (16 active
antennas, band 390-484 MHz). Requires CASM_SITE_TESTS=1 and reference_weights.

Deployed-grid baseline, exact model (casm-wiki beam-grid-coverage.md,
2026-08-20): rate efficiency 0.72, worst point 0.28 at alt 83.5, 3.9% of the
alt>20 sky below best-response 0.5, zenith cap above alt ~83. The new
generator must beat all of that.
"""

import os

import numpy as np
import pytest

from casm_io.site import site_path

pytestmark = [
    pytest.mark.site,
    pytest.mark.skipif(os.getenv("CASM_SITE_TESTS") != "1", reason="requires site data"),
]


@pytest.fixture(scope="module")
def deployed():
    import h5py
    with h5py.File(site_path("reference_weights"), "r") as f:
        active = f["array_config/active_mask"][:].astype(bool)
        return dict(
            pos=f["array_config/positions_enu"][:][active],
            freqs=f["frequencies_hz"][:],
            alt=f["pointings/alt_deg"][:],
            az=f["pointings/az_deg"][:],
        )


@pytest.fixture(scope="module")
def exact_grid_16(deployed):
    from bf_weights_generator.exact_grid import generate_beam_grid_exact
    return generate_beam_grid_exact(deployed["pos"], deployed["freqs"],
                                    n_beams=512, alt_min_deg=20.0,
                                    criterion="rate", verbose=False)


def _altaz(grid):
    return (np.array([b.alt_deg for b in grid]),
            np.array([b.az_deg for b in grid]))


def test_returns_pointing_objects(exact_grid_16):
    from bf_weights_generator.weights import StationaryPointing
    assert len(exact_grid_16) == 512
    assert all(isinstance(b, StationaryPointing) for b in exact_grid_16)
    alt, az = _altaz(exact_grid_16)
    assert len({(a, z) for a, z in zip(alt, az)}) == 512


def test_beats_deployed_grid(deployed, exact_grid_16):
    from bf_weights_generator.exact_grid import coverage_metrics
    alt, az = _altaz(exact_grid_16)
    m_new = coverage_metrics(deployed["pos"], deployed["freqs"], alt, az)
    m_dep = coverage_metrics(deployed["pos"], deployed["freqs"],
                             deployed["alt"], deployed["az"])
    # Deployed baseline sanity: reproduce the wiki numbers with this metric.
    assert m_dep["rate_eff"] == pytest.approx(0.72, abs=0.02)
    assert m_dep["worst"] == pytest.approx(0.28, abs=0.02)
    # Gates: beat the deployed grid on BOTH metrics.
    assert m_new["rate_eff"] > 0.72
    assert m_new["rate_eff"] > m_dep["rate_eff"]
    assert m_new["worst"] > 0.28
    assert m_new["worst"] > m_dep["worst"]
    # No zenith cap: median best-response above alt 83 must be within 0.1
    # of the alt 70-80 median (the deployed grid fails this: 0.52 vs 0.76).
    assert m_new["median_alt_gt83"] >= m_new["median_alt_70_80"] - 0.1
    assert m_new["frac_below_05"] < m_dep["frac_below_05"]


def test_32ant_flexibility(deployed):
    """The generator must adapt to whatever antenna set is active.

    Synthetic 32-antenna config: the 16 real positions plus 16 copies
    jittered by a few metres. More antennas make each synthesized beam
    NARROWER, so at a fixed budget of 512 beams the solid angle covered
    per beam shrinks and the rate efficiency at fixed n_beams can
    legitimately drop below the 16-antenna value. Asserting
    eff_32 >= eff_16 would therefore punish the generator for correct
    physics. The physically right assertions are structural: it runs,
    returns 512 distinct pointings, leaves no >5 deg altitude band between
    alt_min and 90 devoid of pointings, and has no zenith cap by the same
    relative-median test as the 16-antenna gate.
    """
    from bf_weights_generator.exact_grid import generate_beam_grid_exact, coverage_metrics
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-3.0, 3.0, size=(16, 3))
    jitter[:, 2] = 0.0  # keep the array planar
    pos32 = np.vstack([deployed["pos"], deployed["pos"] + jitter])
    grid = generate_beam_grid_exact(pos32, deployed["freqs"], n_beams=512,
                                    alt_min_deg=20.0, verbose=False)
    alt, az = _altaz(grid)
    assert len(grid) == 512
    assert len({(a, z) for a, z in zip(alt, az)}) == 512
    # Coverage of the full altitude range: every 5 deg band alt_min..90
    # contains at least one pointing.
    for lo in np.arange(20.0, 90.0, 5.0):
        assert ((alt >= lo) & (alt <= lo + 5.0)).any(), \
            f"no pointing in alt band {lo}-{lo + 5}"
    # No zenith cap on the 32-antenna grid's own coverage.
    m = coverage_metrics(pos32, deployed["freqs"], alt, az)
    assert m["median_alt_gt83"] >= m["median_alt_70_80"] - 0.1


def test_min_criterion_runs(deployed):
    from bf_weights_generator.exact_grid import generate_beam_grid_exact
    grid = generate_beam_grid_exact(deployed["pos"], deployed["freqs"],
                                    n_beams=32, alt_min_deg=20.0,
                                    criterion="min", verbose=False)
    assert len(grid) == 32
    alt, az = _altaz(grid)
    assert len({(a, z) for a, z in zip(alt, az)}) == 32
