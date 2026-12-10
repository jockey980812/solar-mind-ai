"""Read-only data access for the API.

Every query goes through the same guarded read-only connection as the assistant's SQL
tool (solarmind.assistant.sql), and every value is passed as a parameter, never pasted
into SQL text. Functions return plain DataFrames; main.py turns them into JSON.
"""

import json
from contextlib import closing
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from solarmind.assistant.sql import connect_readonly
from solarmind.assistant.tools import anomaly_events_sql
from solarmind.config import MODELS_DIR, SYSTEMS

ACTIONABLE = ("outage", "underperformance")


def read(sql: str, params: tuple | list = ()) -> pd.DataFrame:
    with closing(connect_readonly()) as conn:
        return pd.read_sql_query(sql, conn, params=list(params))


def _records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe records: NaN -> None, numpy scalars -> Python."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


# ---------------------------------------------------------------------------- plants

@lru_cache(maxsize=1)
def plants() -> list[dict]:
    """Plant metadata plus data coverage and the capacity the models actually use."""
    meta = read("SELECT * FROM plants ORDER BY plant_id")
    cover = read("SELECT plant_id, MIN(day) AS first_day, MAX(day) AS last_day "
                 "FROM plant_daily_performance GROUP BY plant_id")
    df = meta.merge(cover, on="plant_id", how="left")
    out = []
    for row in _records(df):
        pid = row["plant_id"]
        meta_path = MODELS_DIR / f"forecast_{pid}.meta.json"
        model = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        row["observed_capacity_kw"] = model.get("capacity_kw")
        row["has_inverter_data"] = pid == 2105
        row["has_onsite_sensor"] = pid == 2107
        row["forecast_test_metrics"] = model.get("test_metrics")
        out.append(row)
    return out


def plant(plant_id: int) -> dict | None:
    return next((p for p in plants() if p["plant_id"] == plant_id), None)


# ---------------------------------------------------------------------------- production

def daily(plant_id: int, start: date, end: date) -> pd.DataFrame:
    """Daily actual vs expected energy, performance and status."""
    return read(
        "SELECT day, actual_kwh, expected_kwh, energy_lost_kwh, performance_pct, "
        "clear_sky_index, onsite_pr_pct, outage_hours, status "
        "FROM plant_daily_performance WHERE plant_id = ? AND day BETWEEN ? AND ? ORDER BY day",
        (plant_id, str(start), str(end)),
    )


def hourly(plant_id: int, day: date) -> pd.DataFrame:
    """Measured hourly mean AC power (kW) for one local day, keyed by hour start."""
    df = read(
        "SELECT substr(timestamp_local, 1, 13) AS hour, AVG(ac_power_kw) AS actual_kw, "
        "COUNT(ac_power_kw) AS intervals "
        "FROM plant_production WHERE plant_id = ? AND timestamp_local >= ? AND timestamp_local < ? "
        "GROUP BY hour ORDER BY hour",
        (plant_id, str(day), str(day + timedelta(days=1))),
    )
    df["hour"] = df["hour"] + ":00"
    df["actual_kw"] = df["actual_kw"].round(1)
    return df[df["intervals"] >= 3].drop(columns="intervals")


def summary(plant_id: int) -> dict:
    """Headline numbers for the last 30 days of data (the datasets end in the past)."""
    last = read("SELECT MAX(day) AS d FROM plant_daily_performance WHERE plant_id = ?", (plant_id,))["d"][0]
    if last is None:
        return {"plant_id": plant_id, "last_day": None}
    last_day = date.fromisoformat(last)
    d = daily(plant_id, last_day - timedelta(days=59), last_day)
    d["day"] = pd.to_datetime(d["day"])
    cur = d[d["day"] > pd.Timestamp(last_day - timedelta(days=30))]
    prev = d[d["day"] <= pd.Timestamp(last_day - timedelta(days=30))]
    judged = cur[cur["status"].isin(["ok", "underperforming", "outage"])]
    ev = read(
        "SELECT event_type, severity, COUNT(*) AS n, SUM(energy_lost_kwh) AS lost "
        "FROM anomaly_events WHERE plant_id = ? AND event_type IN (?, ?) AND end_date >= ? "
        "GROUP BY event_type, severity",
        (plant_id, *ACTIONABLE, str(last_day - timedelta(days=30))),
    )
    return {
        "plant_id": plant_id,
        "last_day": last,
        "window_days": 30,
        "energy_kwh": round(float(cur["actual_kwh"].sum()), 1),
        "energy_prev_kwh": round(float(prev["actual_kwh"].sum()), 1) if len(prev) else None,
        "expected_kwh": round(float(cur["expected_kwh"].sum()), 1),
        "median_performance_pct": round(float(judged["performance_pct"].median()), 1) if len(judged) else None,
        "energy_lost_kwh": round(float(cur["energy_lost_kwh"].sum()), 1),
        "days_by_status": cur["status"].value_counts().to_dict(),
        "daily_energy_kwh": [round(float(v), 1) for v in cur["actual_kwh"].fillna(0)],
        "recent_actionable_events": int(ev["n"].sum()) if len(ev) else 0,
    }


# ---------------------------------------------------------------------------- equipment

def inverter_monthly(plant_id: int) -> pd.DataFrame:
    """Per inverter and month: median performance on judged days and energy lost."""
    df = read(
        "SELECT inverter_id, substr(day, 1, 7) AS month, performance_pct, energy_lost_kwh, status "
        "FROM inverter_daily_performance WHERE plant_id = ?",
        (plant_id,),
    )
    if df.empty:
        return pd.DataFrame(columns=["inverter_id", "month", "performance_pct", "energy_lost_kwh",
                                     "judged_days", "fault_days"])
    judged = df[df["status"].isin(["ok", "underperforming", "outage"])]
    g = judged.groupby(["inverter_id", "month"])
    out = pd.DataFrame({
        "performance_pct": g["performance_pct"].median().round(1),
        "energy_lost_kwh": g["energy_lost_kwh"].sum().round(1),
        "judged_days": g.size(),
        "fault_days": g["status"].apply(lambda s: int(s.isin(["underperforming", "outage"]).sum())),
    }).reset_index()
    return out.sort_values(["inverter_id", "month"]).reset_index(drop=True)


def anomalies(**filters) -> pd.DataFrame:
    q, params = anomaly_events_sql(**filters, max_limit=500)
    return read(q, params)


def plant_ids() -> list[int]:
    return sorted(SYSTEMS)
