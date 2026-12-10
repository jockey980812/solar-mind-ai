"""Plant-level detection by comparing actual with expected production.

Expected output comes from the Phase 2 model (same features and tuned hyperparameters),
re-fitted **leave-one-year-out**: every year is predicted by a model that never saw that
year. Otherwise the model would partly learn the very faults we want to detect.

Observed (archived) weather is used, not forecasts: the question is "given the weather that
actually happened, how much should the plant have produced?"

Daily performance index (PI) = actual kWh / expected kWh.
  * outage hours:      strong sun, expected > 20% of capacity, actual < 2%
  * outage day:        PI < 0.2
  * underperformance:  trailing 7-day median PI on clear-ish days < 0.90, and the day < 0.95
Cloudy days are noisy (the weather input can't place clouds precisely), so sustained
underperformance is judged on clear-ish days only, as in standard PV monitoring practice.

Root cause check with the on-site irradiance sensor (plant 2107):
A shortfall against the *weather model* can mean the equipment failed, or that less sunlight
arrived than the model assumed (wildfire smoke, haze, valley fog). The on-site plane-of-array
sensor settles it: if output relative to *measured* sunlight is normal for the season, the
cause is atmospheric, not the plant.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from solarmind.anomaly.events import Event, outage_severity, performance_severity, segment
from solarmind.config import SYSTEMS
from solarmind.data.database import query
from solarmind.forecasting.dataset import modelling_table
from solarmind.forecasting.features import FEATURES
from solarmind.forecasting.predict import load_model

OUTAGE_PI = 0.2
UNDER_PI = 0.90
DAY_PI = 0.95
CLEAR_DAY_CSI = 0.6           # daily GHI / clear-sky GHI
MIN_EXPECTED_FRAC = 0.25      # skip days whose expected energy is < 25% of a typical good day
ROLL_DAYS = 7
WEATHER_PR = 0.95             # output vs measured sunlight >= 95% of normal -> atmospheric cause
EQUIPMENT_PR = 0.90           # < 90% of normal -> equipment


def expected_hourly(plant_id: int) -> pd.DataFrame:
    """Hourly actual vs leave-one-year-out expected power."""
    _, meta = load_model(plant_id)
    df, cap = modelling_table(plant_id)          # daylight hours, all splits
    tz = SYSTEMS[plant_id]["timezone"]
    year = df.index.tz_convert(tz).year
    df["expected_kw"] = np.nan

    for y in sorted(set(year)):
        train = df[(year != y) & ~df["outage"]]
        model = xgb.XGBRegressor(n_estimators=meta["n_estimators"], learning_rate=meta["learning_rate"],
                                 tree_method="hist", random_state=42, n_jobs=-1, **meta["params"])
        model.fit(train[FEATURES], train["ac_power_kw"], verbose=False)
        mask = year == y
        df.loc[mask, "expected_kw"] = model.predict(df.loc[mask, FEATURES]).clip(0, cap)

    df["outage_hour"] = (df["expected_kw"] > 0.2 * cap) & (df["ac_power_kw"] < 0.02 * cap)
    df.attrs["capacity_kw"] = cap
    return df


def daily_table(plant_id: int, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    h = expected_hourly(plant_id) if hourly is None else hourly
    tz = SYSTEMS[plant_id]["timezone"]
    day = pd.DatetimeIndex(h.index.tz_convert(tz).date, name="day")
    d = h.groupby(day).agg(
        actual_kwh=("ac_power_kw", "sum"),
        expected_kwh=("expected_kw", "sum"),
        hours=("ac_power_kw", "size"),
        outage_hours=("outage_hour", "sum"),
        ghi=("ghi_wm2", "sum"),
        ghi_clear=("clearsky_ghi_wm2", "sum"),
    )
    d["clear_sky_index"] = d["ghi"] / d["ghi_clear"].replace(0, np.nan)
    d["performance"] = d["actual_kwh"] / d["expected_kwh"].replace(0, np.nan)
    d["energy_lost_kwh"] = (d["expected_kwh"] - d["actual_kwh"]).clip(lower=0)
    d["plant_id"] = plant_id
    return d.drop(columns=["ghi", "ghi_clear"]).reset_index()


def add_onsite_check(d: pd.DataFrame) -> pd.DataFrame:
    """Daily output per unit of *measured* plane-of-array sunlight, relative to the seasonal norm."""
    d = d.copy()
    pid = int(d["plant_id"].iloc[0])
    o = query("SELECT timestamp_local, poa_irradiance_wm2 FROM onsite_weather WHERE plant_id = ?", (pid,))
    d["onsite_pr_norm"] = np.nan
    if o.empty:
        return d
    o["day"] = pd.to_datetime(o["timestamp_local"].str[:10])
    daily = o.groupby("day").agg(poa_kwh_m2=("poa_irradiance_wm2", lambda s: s.sum() * 0.25 / 1000),
                                 n=("poa_irradiance_wm2", "count"))
    daily = daily[daily["n"] >= 80]                         # most of the day's 96 readings present
    d = d.join(daily["poa_kwh_m2"], on="day")
    pr = d["actual_kwh"] / d["poa_kwh_m2"]
    month = d["day"].dt.month
    good = d["status"].isin(["ok", "underperforming"]) & (d["clear_sky_index"] >= CLEAR_DAY_CSI)
    norm = pr[good].groupby(month[good]).median()
    d["onsite_pr_norm"] = pr / month.map(norm)
    return d


def _cause(window: pd.DataFrame) -> tuple[str, float | None]:
    pr = window["onsite_pr_norm"].dropna()
    if len(pr) < max(2, 0.5 * len(window)):
        return "unknown", None
    m = float(pr.median())
    if m >= WEATHER_PR:
        return "weather", m
    if m < EQUIPMENT_PR:
        return "equipment", m
    return "mixed", m


CAUSE_TEXT = {
    "weather": ("The on-site sensor measured correspondingly less sunlight (output vs measured sunlight "
                "{pr:.0f}% of normal), so the shortfall is atmospheric, e.g. smoke, haze or fog. The equipment "
                "performed normally."),
    "equipment": ("Output was also low relative to the sunlight measured on site ({pr:.0f}% of normal), "
                  "which points to the plant itself: failed inverters or strings, soiling, or degradation."),
    "mixed": ("Output relative to measured sunlight was {pr:.0f}% of normal: partly atmospheric, "
              "partly the plant."),
    "unknown": "No on-site irradiance data to separate weather from equipment causes.",
}


def classify(d: pd.DataFrame) -> pd.DataFrame:
    """Daily status from the rules, plus the on-site sunlight check used for root cause."""
    return add_onsite_check(apply_rules(d))


def apply_rules(d: pd.DataFrame) -> pd.DataFrame:
    """Status per day: no_data | dark | outage | underperforming | ok (re-runnable on edited data)."""
    d = d.copy()
    typical = d["expected_kwh"].quantile(0.9)
    full_day = d["hours"] >= d["hours"].rolling(15, center=True, min_periods=1).max() - 1
    d["status"] = "ok"
    d.loc[~full_day, "status"] = "no_data"
    d.loc[(d["status"] == "ok") & (d["expected_kwh"] < MIN_EXPECTED_FRAC * typical), "status"] = "dark"
    d.loc[(d["status"] == "ok") & (d["performance"] < OUTAGE_PI), "status"] = "outage"

    judged = (d["status"] == "ok") & (d["clear_sky_index"] >= CLEAR_DAY_CSI)
    d["perf_roll7"] = d["performance"].where(judged).rolling(ROLL_DAYS, min_periods=3).median()
    d["perf_roll7"] = d["perf_roll7"].where(judged)
    d.loc[judged & (d["perf_roll7"] < UNDER_PI) & (d["performance"] < DAY_PI), "status"] = "underperforming"
    return d


def detect_events(d: pd.DataFrame) -> list[Event]:
    pid = int(d["plant_id"].iloc[0])
    name = SYSTEMS[pid]["name"]
    g = d.set_index("day")
    events: list[Event] = []

    for start, end, n in segment(g.index[g["status"] == "outage"], max_gap_days=1):
        w = g.loc[start:end]
        cause, pr = _cause(w)
        if cause == "weather":   # heavy fog / storm the model missed, not a plant outage
            events.append(Event(pid, None, "weather_shortfall", "info", str(start.date()), str(end.date()), n,
                                round(100 * float(w["performance"].mean()), 1), None, "expected_vs_actual",
                                f"{name} produced under 20% of expected output for {n} day(s). "
                                + CAUSE_TEXT[cause].format(pr=100 * pr), cause))
            continue
        events.append(Event(pid, None, "outage", outage_severity(n), str(start.date()), str(end.date()), n,
                            round(100 * float(w["performance"].mean()), 1),
                            round(float(w["energy_lost_kwh"].sum()), 1), "expected_vs_actual",
                            f"{name} produced under 20% of expected output for {n} day(s).",
                            cause))

    for start, end, n in segment(g.index[g["status"] == "underperforming"], max_gap_days=10):
        if n < 3:
            continue
        w = g.loc[start:end]
        w_ok = w[w["status"].isin(["ok", "underperforming"])]
        perf = float((w_ok["actual_kwh"].sum()) / w_ok["expected_kwh"].sum())
        cause, pr = _cause(w_ok)
        text = (f"{name} produced about {100 * perf:.0f}% of its weather-expected energy between "
                f"{start.date()} and {end.date()} ({n} flagged days). ")
        text += CAUSE_TEXT[cause].format(pr=100 * pr if pr else 0)
        if cause == "weather":
            events.append(Event(pid, None, "weather_shortfall", "info", str(start.date()), str(end.date()), n,
                                round(100 * perf, 1), None, "expected_vs_actual", text, cause))
            continue
        events.append(Event(pid, None, "underperformance", performance_severity(perf),
                            str(start.date()), str(end.date()), n, round(100 * perf, 1),
                            round(float(w_ok["energy_lost_kwh"].sum()), 1), "expected_vs_actual", text, cause))

    # Partial outages: whole hours lost on days that were otherwise judged fine.
    partial = g[(g["outage_hours"] >= 2) & g["status"].isin(["ok", "underperforming", "dark"])]
    for start, end, n in segment(partial.index, max_gap_days=0):
        w = g.loc[start:end]
        hrs = int(w["outage_hours"].sum())
        events.append(Event(pid, None, "outage", "warning", str(start.date()), str(end.date()), n,
                            round(100 * float(w["performance"].mean()), 1),
                            round(float(w["energy_lost_kwh"].sum()), 1), "expected_vs_actual",
                            f"{name} was down for {hrs} sunny hour(s) over {n} day(s) (partial outage).",
                            "equipment"))
    return events
