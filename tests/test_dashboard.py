"""Dashboard tests with Streamlit's AppTest (in-process, no browser, no servers).

The dashboard talks to the API only through `api_client.get` and `api_client.ask_stream`,
so both are replaced with fakes serving small synthetic payloads.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
ENTRY = str(APP_DIR / "streamlit_app.py")
sys.path.insert(0, str(APP_DIR))

import api_client  # noqa: E402
import charts  # noqa: E402

PLANTS = [
    {"plant_id": 2105, "name": "Maui Ocean Center", "location": "Maui, HI", "first_day": "2019-06-21",
     "last_day": "2023-11-14", "has_inverter_data": True, "has_onsite_sensor": False, "capacity_kw_dc": 110.0,
     "inverter_count": 11, "forecast_test_metrics": {
         "persistence": {"daily_energy_error_pct": 13.6}, "climatology": {"daily_energy_error_pct": 12.8},
         "linear": {"daily_energy_error_pct": 14.3},
         "xgboost": {"daily_energy_error_pct": 10.3, "skill_vs_persistence_pct": 23.6, "r2": 0.82}}},
    {"plant_id": 2107, "name": "Arbuckle Farm Solar Array", "location": "Arbuckle, CA", "first_day": "2017-11-01",
     "last_day": "2025-12-31", "has_inverter_data": False, "has_onsite_sensor": True, "capacity_kw_dc": 893.0,
     "inverter_count": 24},
]


def _daily(start, end):
    days = pd.date_range(start, end)
    return [{"day": str(d.date()), "actual_kwh": 3000.0, "expected_kwh": 3200.0, "energy_lost_kwh": 200.0,
             "performance_pct": 94.0, "clear_sky_index": 0.9, "onsite_pr_pct": 99.0, "outage_hours": 0,
             "status": "ok"} for d in days]


EVENTS = [
    {"event_id": 1, "plant": "Maui Ocean Center", "plant_id": 2105, "inverter_id": "inv04",
     "event_type": "underperformance", "severity": "serious", "start_date": "2022-06-20", "end_date": "2023-11-15",
     "days": 501, "mean_performance_pct": 68.0, "energy_lost_mwh": 37.9, "likely_cause": "equipment",
     "detector": "peer_comparison", "description": "inv04 ran at about 68%."},
    {"event_id": 2, "plant": "Arbuckle Farm Solar Array", "plant_id": 2107, "inverter_id": None,
     "event_type": "weather_shortfall", "severity": "info", "start_date": "2025-11-17", "end_date": "2025-12-18",
     "days": 30, "mean_performance_pct": 62.0, "energy_lost_mwh": None, "likely_cause": "weather",
     "detector": "expected_vs_actual", "description": "Fog."},
]


def fake_get(path, **params):
    if path == "/health":
        return {"status": "ok", "assistant_credentials": "api_key"}
    if path == "/plants":
        return PLANTS
    if path.endswith("/summary"):
        return {"last_day": next(p["last_day"] for p in PLANTS if str(p["plant_id"]) in path),
                "energy_kwh": 90000.0, "energy_prev_kwh": 100000.0, "median_performance_pct": 96.0,
                "energy_lost_kwh": 3000.0, "daily_energy_kwh": [3000.0] * 30, "recent_actionable_events": 1,
                "days_by_status": {"ok": 24, "underperforming": 3, "outage": 1, "dark": 2}}
    if path.endswith("/daily"):
        return _daily(params.get("start") or "2025-01-01", params.get("end") or "2025-12-31")
    if path.endswith("/hourly"):
        return [{"hour": f"{params['date']} {h:02d}:00", "actual_kw": max(0, 500 - 60 * abs(h - 12))}
                for h in range(24)]
    if path.endswith("/inverters/monthly"):
        return [{"inverter_id": inv, "month": m, "performance_pct": p, "energy_lost_kwh": 10.0,
                 "judged_days": 30, "fault_days": 0}
                for inv, p in (("inv01", 100.0), ("inv04", 68.0)) for m in ("2023-01", "2023-02")]
    if path == "/anomalies":
        pid = params.get("plant_id")
        return [e for e in EVENTS if pid is None or e["plant_id"] == pid]
    if path.startswith("/forecast/") and path.endswith("/explain"):
        return {"baseline_kwh": 3000.0, "contributions_kwh": {"Sunlight (irradiance)": 400.0, "Temperature": -150.0}}
    if path.startswith("/forecast/"):
        hourly = [{"hour_start_local": f"{params['date']} {h:02d}:00", "predicted_kw": max(0.0, 480 - 60 * abs(h - 12)),
                   "ghi_wm2": 500.0, "cloud_cover_pct": 10, "air_temp_c": 20.0} for h in range(24)]
        return {"date": str(params["date"]), "weather_source": "archive", "total_kwh": 4200.0, "peak_kw": 480.0,
                "peak_hour": "12:00", "hourly": hourly,
                "summary": {"mean_cloud_cover_pct": 10, "clear_sky_potential_pct": 95, "capacity_factor_pct": 20}}
    raise AssertionError(f"unexpected API call {path} {params}")


def fake_stream(question, session_id):
    yield {"type": "session", "session_id": "s1"}
    yield {"type": "text", "text": "Let me check. "}
    yield {"type": "tool", "name": "run_sql", "input": {"sql": "SELECT 1"}, "summary": "run_sql: SELECT 1",
           "is_error": False}
    yield {"type": "text", "text": "Arbuckle produced "}
    yield {"type": "text", "text": "150 MWh."}
    yield {"type": "done", "session_id": "s1", "answer": "Arbuckle produced 150 MWh.", "sources": ["knowledge/x.md"],
           "usage": {}, "tool_calls": []}


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(api_client, "get", fake_get)
    monkeypatch.setattr(api_client, "ask_stream", fake_stream)


def chart(at: AppTest, key: str):
    return next(c for c in at.echarts_chart if c.key == key)


def app(**query) -> AppTest:
    at = AppTest.from_file(ENTRY, default_timeout=30)
    for k, v in query.items():
        at.query_params[k] = v
    return at.run()


def html_text(at: AppTest) -> str:
    return " ".join(h.proto.body for h in at.get("html"))


def test_dashboard_defaults_to_arbuckle():
    at = app()
    assert not at.exception
    assert at.segmented_control(key="plant").value == "Arbuckle"
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Energy, last 30 days", "Forecast, tomorrow", "Carbon avoided", "Output vs model"]
    assert at.metric[0].value == "90.0 MWh"
    assert at.metric[2].value == "33.3 t CO₂"                              # 90 MWh x 0.37 kg/kWh
    assert "Arbuckle Farm Solar Array" in html_text(at)                    # hero names the plant
    donut = chart(at, "dash_health").spec["series"][0]["data"]
    assert [d["name"] for d in donut] == ["Normal", "Underperforming", "Outage"]
    assert chart(at, "dash_trend").spec["series"][0]["name"] == "Actual"


def test_plant_from_url_and_span_switch():
    at = app(plant="Maui")
    assert not at.exception and at.segmented_control(key="plant").value == "Maui"
    assert "1 equipment event needs attention" in html_text(at)            # inv04 is still active
    at.segmented_control(key="dash_span").set_value("30D").run()
    assert not at.exception
    trend = chart(at, "dash_trend")
    assert len(trend.datasets[trend.spec["dataset"]["source"]["name"]]) == 30


def test_alerts_bell_lists_active_equipment_events():
    at = app()
    assert not at.exception
    alerts = api_client.alerts()
    assert [a["inverter_id"] for a in alerts] == ["inv04"]                 # weather shortfalls are not alerts
    assert any("**Maui Ocean Center** · inv04" in m.value for m in at.markdown)   # listed in the bell


def test_search_box_hands_question_to_assistant():
    at = app()
    at.text_input(key="search").set_value("Why was output low last week?").run()
    assert not at.exception
    assert at.session_state["chat"]["messages"][0]["content"] == "Why was output low last week?"
    assert at.text_input(key="search").value == ""


def test_dashboard_suggestion_asks_about_the_plant_on_screen():
    at = app(plant="Maui")
    chip = next(o for o in at.pills(key="dash_chips").options if "Predict tomorrow" in o)
    at.pills(key="dash_chips").set_value(chip).run()
    assert not at.exception
    assert at.session_state["chat"]["messages"][0]["content"].startswith("For Maui Ocean Center:")


def test_weather_page_outlook_and_maintenance_window():
    at = app()
    at.switch_page("app_pages/weather.py").run()
    assert not at.exception
    assert chart(at, "weather_outlook").spec["series"][0]["name"] == "Forecast energy"
    heat = chart(at, "weather_heat").spec
    assert heat["yAxis"]["data"][0] == "Today" and len(heat["yAxis"]["data"]) == 7
    assert "Recommended day" in html_text(at)


def test_settings_change_units_everywhere():
    at = app()
    at.switch_page("app_pages/settings.py").run()
    assert not at.exception
    at.segmented_control(key="set_temp_unit").set_value("°C").run()
    at.number_input(key="set_emission_kg_per_kwh").set_value(0.5).run()
    at.switch_page("app_pages/dashboard.py").run()
    assert not at.exception
    assert at.metric[2].value == "45.0 t CO₂"
    assert "20°C" in html_text(at)                                          # fake weather is 20 °C


def test_forecast_compares_with_measured_on_past_days():
    at = app()
    at.switch_page("app_pages/forecast.py").run()
    assert not at.exception
    assert "Measured energy" not in [m.label for m in at.metric]           # tomorrow: nothing measured yet
    at.date_input(key="forecast_day").set_value(date(2024, 7, 15)).run()
    assert not at.exception
    assert "Measured energy" in [m.label for m in at.metric]
    series = [s["name"] for s in chart(at, "forecast_hourly").spec["series"]]
    assert series == ["Forecast", "Measured"]


def test_health_page_per_plant():
    at = app(plant="Maui")
    at.switch_page("app_pages/health.py").run()
    assert not at.exception
    assert chart(at, "health_heatmap").spec["series"][0]["type"] == "heatmap"
    assert chart(at, "health_timeline").spec["yAxis"]["data"] == ["inv04"]
    at.segmented_control(key="plant").set_value("Arbuckle").run()
    assert not at.exception
    assert at.metric[3].value == "1"                                       # one weather shortfall
    assert chart(at, "health_trend").spec["series"][-1]["name"] == "Output vs measured sunlight"
    assert "Whole plant" in chart(at, "health_timeline").spec["yAxis"]["data"]


def test_assistant_streams_steps_and_answer():
    at = app()
    at.switch_page("app_pages/assistant.py").run()
    assert not at.exception and at.pills(key="suggestion_0")
    at.chat_input[0].set_value("How much did Arbuckle produce?").run()
    assert not at.exception
    texts = [m.value for m in at.markdown]
    assert "Arbuckle produced 150 MWh." in texts
    assert at.session_state["chat"]["api_session"] == "s1"
    steps = at.session_state["chat"]["messages"][1]["steps"]
    assert steps[0]["label"].endswith("Queried the plant database") and "Let me check." in steps[0]["detail"]


def test_api_down_shows_error(monkeypatch):
    def down(path, **params):
        raise api_client.ApiError(0, "Cannot reach the SolarMind API")
    monkeypatch.setattr(api_client, "get", down)
    at = app()
    assert not at.exception and at.error and "Cannot reach" in at.error[0].value


# ---------------------------------------------------------------------------- chart builders

def test_shap_chart_bars_grow_right_with_direction_series():
    spec = charts.shap_compact({"Sunlight": 400.0, "Temperature": -150.0, "Wind": 0.0})
    assert spec["yAxis"]["data"] == ["Wind", "Temperature", "Sunlight"]    # largest at the top
    raises, lowers = spec["series"]
    assert raises["name"] == "Raises forecast" and raises["data"] == [None, None, 400]
    assert lowers["name"] == "Lowers forecast" and lowers["data"] == [None, 150, None]   # length, not sign


def test_actual_vs_predicted_pins_the_actual_peak():
    d = pd.DataFrame({"hour": ["10:00", "11:00", "12:00"], "Actual": [10.0, 30.0, 20.0],
                      "Predicted": [12.0, 25.0, 22.0]})
    spec = charts.actual_vs_predicted(d, "hour", "kW", time_axis=False)
    (point,) = spec["series"][0]["markPoint"]["data"]
    assert point["coord"] == ["11:00", 30.0]


def test_heatmap_bands_have_labels():
    spec = charts.inverter_heatmap(pd.DataFrame(fake_get("/plants/2105/inverters/monthly")))
    assert all("label" in p for p in spec["visualMap"]["pieces"])
    assert spec["dataset"]["source"].columns[spec["visualMap"]["dimension"]] == "performance_pct"


def test_timeline_one_series_per_severity_with_numeric_coords():
    ev = pd.DataFrame(EVENTS)
    spec = charts.event_timeline(ev)
    assert [s["name"] for s in spec["series"]] == ["Critical", "Serious", "Warning", "Info"]
    assert spec["yAxis"]["data"] == ["Whole plant", "inv04"]
    (serious,) = spec["series"][1]["data"]
    (start, row), (end, _) = serious["coords"]
    assert row == 1 and isinstance(start, int) and end > start           # lines needs numbers, not strings
    assert spec["xAxis"]["min"] < start and spec["xAxis"]["max"] > end


def test_calendar_and_model_accuracy():
    cal = charts.production_calendar(pd.DataFrame(_daily("2025-01-01", "2025-12-31")), dark=False)
    assert cal["calendar"]["range"] == ["2025-01-01", "2025-12-31"] and len(cal["series"][0]["data"]) == 365
    acc = charts.model_accuracy(PLANTS[0]["forecast_test_metrics"], dark=True)
    assert acc["yAxis"]["data"][-1] == "XGBoost · SolarMind"              # best (lowest error) at the top
