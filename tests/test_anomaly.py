import numpy as np
import pandas as pd
import pytest

from solarmind.anomaly import inverter, plant
from solarmind.anomaly.events import performance_severity, segment
from solarmind.data.database import DB_PATH


def test_segment_merges_short_gaps():
    days = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-20"])
    runs = segment(days, max_gap_days=3)
    assert [(s.day, e.day, n) for s, e, n in runs] == [(1, 5, 3), (20, 20, 1)]


def test_segment_empty():
    assert segment(pd.DatetimeIndex([])) == []


def test_severity_bands():
    assert performance_severity(0.4) == "critical"
    assert performance_severity(0.65) == "serious"
    assert performance_severity(0.8) == "warning"


def _inverter_days(ratios, inv="invX"):
    n = len(ratios)
    return pd.DataFrame({
        "day": pd.date_range("2024-01-01", periods=n),
        "inverter_id": inv,
        "coverage": 1.0,
        "peer_yield_kwh_per_kw": 5.0,
        "ratio_vs_peers": ratios,
        "actual_kwh": 50.0 * np.array(ratios),
        "expected_kwh": 50.0,
        "capacity_kw": 10.0,
        "temp_offset_c": 0.0,
        "dcv_offset": 0.0,
    })


def test_inverter_rules_find_outage_and_sustained_underperformance():
    ratios = [1.0] * 40 + [0.0] + [1.0] * 20 + [0.6] * 20 + [1.0] * 40
    d = inverter.classify(_inverter_days(ratios))
    events = inverter.detect_events(d)
    types = sorted(e.event_type for e in events)
    assert types == ["outage", "underperformance"]
    under = next(e for e in events if e.event_type == "underperformance")
    assert under.severity == "serious" and under.likely_cause == "equipment"


def test_inverter_rules_ignore_single_bad_day():
    ratios = [1.0] * 40 + [0.7] + [1.0] * 40
    events = inverter.detect_events(inverter.classify(_inverter_days(ratios)))
    assert events == []


def test_low_coverage_is_telemetry_not_fault():
    d = _inverter_days([1.0] * 30)
    d.loc[10:14, "coverage"] = 0.1
    d.loc[10:14, "ratio_vs_peers"] = 0.0
    events = inverter.detect_events(inverter.classify(d))
    assert [e.event_type for e in events] == ["no_data"]


def test_plant_rules_flag_sustained_shortfall():
    n = 60
    d = pd.DataFrame({
        "day": pd.date_range("2024-05-01", periods=n), "plant_id": 2107,
        "actual_kwh": 4000.0, "expected_kwh": 4000.0, "hours": 14, "outage_hours": 0,
        "clear_sky_index": 0.9, "energy_lost_kwh": 0.0,
    })
    d.loc[20:39, "actual_kwh"] = 3000.0
    d["performance"] = d["actual_kwh"] / d["expected_kwh"]
    d["energy_lost_kwh"] = d["expected_kwh"] - d["actual_kwh"]
    d = plant.apply_rules(d)
    d["onsite_pr_norm"] = np.where(d["performance"] < 0.9, 0.75, 1.0)   # sensor: sunlight was normal
    events = plant.detect_events(d)
    under = [e for e in events if e.event_type == "underperformance"]
    assert len(under) == 1 and under[0].likely_cause == "equipment"


def test_plant_shortfall_with_low_measured_sun_is_weather():
    n = 60
    d = pd.DataFrame({
        "day": pd.date_range("2024-05-01", periods=n), "plant_id": 2107,
        "actual_kwh": 4000.0, "expected_kwh": 4000.0, "hours": 14, "outage_hours": 0,
        "clear_sky_index": 0.9,
    })
    d.loc[20:39, "actual_kwh"] = 3000.0
    d["performance"] = d["actual_kwh"] / d["expected_kwh"]
    d["energy_lost_kwh"] = d["expected_kwh"] - d["actual_kwh"]
    d = plant.apply_rules(d)
    d["onsite_pr_norm"] = 1.0                                          # output normal for the light received
    events = plant.detect_events(d)
    assert [e.event_type for e in events] == ["weather_shortfall"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
def test_known_inverter_faults_are_in_the_database():
    from solarmind.data.database import query
    try:
        ev = query("SELECT * FROM anomaly_events WHERE event_type = 'underperformance'")
    except Exception:
        pytest.skip("anomaly pipeline not run")
    inv04 = ev[(ev.inverter_id == "inv04") & (ev.start_date.str[:7] == "2022-06")]
    inv09 = ev[(ev.inverter_id == "inv09") & (ev.start_date.str[:4] == "2021")]
    assert len(inv04) == 1 and len(inv09) == 1
