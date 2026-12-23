"""Regression test: exact array-factor peak times vs measured 2026-08-20
transits (casm-wiki solar-run-2026-08-20.md, detections.md).

The measured peaks come from on-sky band-mean light curves (10 s bins, 5 min
running median). The ellipse model was off by 15-45 min on the solar beams;
the exact model must stay within 6 min. Requires the deployed weights file.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from casm_io.site import site_path

PDT = ZoneInfo("America/Los_Angeles")

# beam -> (source, measured peak PDT on 2026-08-20)
MEASURED = {
    68:  ("sun", "09:10:18"),
    125: ("sun", "09:33:08"),
    435: ("sun", "12:51:36"),
    449: ("sun", "13:31:15"),
    478: ("b0329+54", "06:28:40"),   # exact-model check vs fold window;
                                     # fold succeeded (detections.md)
}

pytestmark = [
    pytest.mark.site,
    pytest.mark.skipif(os.getenv("CASM_SITE_TESTS") != "1", reason="requires site data"),
]


@pytest.mark.parametrize("beam", sorted(MEASURED))
def test_exact_peak_within_6_min(beam):
    from bf_weights_generator.plot_transit import array_factor_response, exact_transit_report
    source, hms = MEASURED[beam]
    res = array_factor_response(site_path("reference_weights"), source, date="2026-08-20",
                                time_tz="America/Los_Angeles",
                                time_start="05:00", time_end="15:00",
                                dt_minutes=0.5, beams=[beam])
    rows = exact_transit_report(res, threshold=0.3)
    assert rows, f"beam {beam}: no peak above threshold"
    pk = rows[0]["peak_time"].to_datetime(timezone=PDT)
    h, m, s = map(int, hms.split(":"))
    meas = datetime(2026, 8, 20, h, m, s, tzinfo=PDT)
    err_min = abs((pk - meas).total_seconds()) / 60
    assert err_min <= 6.0, (f"beam {beam}: exact-model peak {pk:%H:%M:%S} vs "
                            f"measured {hms}, error {err_min:.1f} min")
