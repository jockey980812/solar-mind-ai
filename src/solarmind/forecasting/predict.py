"""Forecast a plant's production for a given day and explain the forecast.

    from solarmind.forecasting.predict import forecast_day, explain_day
    fc = forecast_day(2107)               # tomorrow, from the live weather forecast
    fc = forecast_day(2107, "2024-07-15")  # a past day, from archived weather
    ex = explain_day(2107)                # kWh contribution of each weather factor

Usage:
    python -m solarmind.forecasting.predict 2107 [YYYY-MM-DD]
"""

import json
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb

from solarmind.config import MODELS_DIR, SYSTEMS
from solarmind.data.weather import archive_range, live_forecast
from solarmind.forecasting.features import FEATURE_GROUPS, FEATURES, build_features

ARCHIVE_LAG_DAYS = 6  # the observed-weather archive trails real time by a few days


@lru_cache(maxsize=None)
def load_model(plant_id: int) -> tuple[xgb.XGBRegressor, dict]:
    path = MODELS_DIR / f"forecast_{plant_id}.ubj"
    if not path.exists():
        raise FileNotFoundError(f"No model for plant {plant_id}: run `python -m solarmind.forecasting.train`")
    model = xgb.XGBRegressor()
    model.load_model(path)
    meta = json.loads((MODELS_DIR / f"forecast_{plant_id}.meta.json").read_text())
    return model, meta


@dataclass
class DayForecast:
    plant_id: int
    day: date
    weather_source: str               # "forecast" or "archive"
    hourly: pd.DataFrame              # one row per local hour
    total_kwh: float
    peak_kw: float
    peak_hour: str
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        hourly = self.hourly.copy()
        # Keep plant-local wall-clock time; to_json would otherwise convert to UTC ("...Z").
        hourly.index = hourly.index.strftime("%Y-%m-%d %H:%M")
        hourly = hourly.reset_index()
        return {
            "plant_id": self.plant_id,
            "plant_name": SYSTEMS[self.plant_id]["name"],
            "date": self.day.isoformat(),
            "weather_source": self.weather_source,
            "total_kwh": self.total_kwh,
            "peak_kw": self.peak_kw,
            "peak_hour": self.peak_hour,
            "summary": self.summary,
            "hourly": json.loads(hourly.to_json(orient="records", date_format="iso")),
        }


def _today_local(tz: str) -> date:
    return pd.Timestamp.now(tz=tz).date()


def _features_for_day(plant_id: int, day: date) -> tuple[pd.DataFrame, str]:
    cfg = SYSTEMS[plant_id]
    tz = cfg["timezone"]
    today = _today_local(tz)
    if day >= today - timedelta(days=ARCHIVE_LAG_DAYS):
        ahead = (day - today).days
        if ahead > 15:
            raise ValueError("Weather forecasts only reach about 16 days ahead")
        wx, source = live_forecast(cfg["latitude"], cfg["longitude"], days=max(ahead + 2, 2)), "forecast"
    else:
        pad = timedelta(days=1)  # local day spans two UTC dates
        wx = archive_range(cfg["latitude"], cfg["longitude"], (day - pad).isoformat(), (day + pad).isoformat())
        source = "archive"

    feats = build_features(wx, cfg)
    # Hour-ending timestamps -> keep the 24 hours whose *start* falls on the local day.
    start_local = (feats.index - pd.Timedelta(hours=1)).tz_convert(tz)
    feats = feats[start_local.date == day].copy()
    feats.index = start_local[start_local.date == day]
    feats.index.name = "hour_start_local"
    if len(feats) < 20:
        raise ValueError(f"Weather data not available for {day}")
    return feats, source


def _predict(model, feats: pd.DataFrame, cap: float) -> np.ndarray:
    pred = model.predict(feats[FEATURES]).astype("float64").clip(0, cap)
    return np.where(feats["solar_zenith_deg"] < 90, pred, 0.0)


def forecast_day(plant_id: int, day: str | date | None = None) -> DayForecast:
    """Hourly production forecast for one local calendar day (default: tomorrow)."""
    cfg = SYSTEMS[plant_id]
    model, meta = load_model(plant_id)
    day = pd.Timestamp(day).date() if day else _today_local(cfg["timezone"]) + timedelta(days=1)
    feats, source = _features_for_day(plant_id, day)

    hourly = pd.DataFrame(index=feats.index)
    hourly["predicted_kw"] = _predict(model, feats, meta["capacity_kw"]).round(1)
    hourly["ghi_wm2"] = feats["ghi_wm2"].round(0)
    hourly["cloud_cover_pct"] = feats["cloud_cover_pct"].round(0)
    hourly["air_temp_c"] = feats["air_temp_c"].round(1)

    total = float(hourly["predicted_kw"].sum())  # kW over 1-hour steps = kWh
    peak_idx = hourly["predicted_kw"].idxmax()
    daylight = feats[feats["solar_zenith_deg"] < 90]
    summary = {
        "mean_cloud_cover_pct": round(float(daylight["cloud_cover_pct"].mean()), 0),
        "max_air_temp_c": round(float(feats["air_temp_c"].max()), 1),
        "total_precip_mm": round(float(feats["precip_mm"].sum()), 1),
        "clear_sky_potential_pct": round(
            100 * float(daylight["ghi_wm2"].sum() / max(daylight["clearsky_ghi_wm2"].sum(), 1)), 0),
        "capacity_factor_pct": round(100 * total / (meta["capacity_kw"] * 24), 1),
    }
    return DayForecast(plant_id, day, source, hourly, round(total, 1),
                       round(float(hourly["predicted_kw"].max()), 1), peak_idx.strftime("%H:%M"), summary)


def explain_day(plant_id: int, day: str | date | None = None) -> dict:
    """Break a day's forecast into contributions per weather factor (TreeSHAP, in kWh).

    Uses XGBoost's built-in exact TreeSHAP (identical to shap.TreeExplainer) so the API
    does not need to load the SHAP library at request time.
    """
    cfg = SYSTEMS[plant_id]
    model, meta = load_model(plant_id)
    day = pd.Timestamp(day).date() if day else _today_local(cfg["timezone"]) + timedelta(days=1)
    feats, source = _features_for_day(plant_id, day)
    daylight = feats[feats["solar_zenith_deg"] < 90]

    contribs = model.get_booster().predict(xgb.DMatrix(daylight[FEATURES]), pred_contribs=True)
    contribs = pd.DataFrame(contribs, columns=FEATURES + ["bias"], index=daylight.index)

    groups = {g: round(float(contribs[cols].sum().sum()), 1) for g, cols in FEATURE_GROUPS.items()}
    baseline = round(float(contribs["bias"].sum()), 1)
    return {
        "plant_id": plant_id,
        "date": day.isoformat(),
        "weather_source": source,
        "baseline_kwh": baseline,
        "contributions_kwh": dict(sorted(groups.items(), key=lambda kv: -abs(kv[1]))),
        "forecast_kwh_before_clipping": round(baseline + sum(groups.values()), 1),
        "note": ("baseline = the model's average hourly output x daylight hours; each contribution "
                 "says how much that factor moves this day's forecast up or down"),
    }


if __name__ == "__main__":
    pid = int(sys.argv[1]) if len(sys.argv) > 1 else 2107
    d = sys.argv[2] if len(sys.argv) > 2 else None
    fc = forecast_day(pid, d)
    print(f"{SYSTEMS[pid]['name']} · {fc.day} · weather: {fc.weather_source}")
    print(fc.hourly[fc.hourly.predicted_kw > 0].to_string())
    print(f"Total {fc.total_kwh:,.0f} kWh · peak {fc.peak_kw:.0f} kW at {fc.peak_hour} · {fc.summary}")
    print(json.dumps(explain_day(pid, d), indent=2))
