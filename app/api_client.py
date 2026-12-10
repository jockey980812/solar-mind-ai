"""The dashboard's only way to data: the SolarMind REST API.

The dashboard never opens the database or loads a model itself, so it can run on a
different machine from the API and shows exactly what other API clients see.
Responses are cached briefly (the history data is static; forecasts change with the
weather forecast, so they expire sooner).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any, Iterator

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("SOLARMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_S = 60


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _detail(r: requests.Response) -> str:
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    return detail if isinstance(detail, str) else json.dumps(detail)


def get(path: str, **params: Any) -> Any:
    try:
        r = requests.get(f"{API_URL}{path}", params={k: v for k, v in params.items() if v is not None},
                         timeout=TIMEOUT_S)
    except requests.ConnectionError:
        raise ApiError(0, f"Cannot reach the SolarMind API at {API_URL}. Start it with "
                          "`uvicorn solarmind.api.main:app`.") from None
    if r.status_code >= 400:
        raise ApiError(r.status_code, _detail(r))
    return r.json()


# ---------------------------------------------------------------------------- cached loaders

@st.cache_data(ttl="30s", show_spinner=False)
def health() -> dict:
    return get("/health")


@st.cache_data(ttl="1h", show_spinner=False)
def plants() -> list[dict]:
    return get("/plants")


@st.cache_data(ttl="1h", show_spinner=False)
def summary(plant_id: int) -> dict:
    return get(f"/plants/{plant_id}/summary")


@st.cache_data(ttl="1h", show_spinner="Loading daily production…")
def daily(plant_id: int, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    df = pd.DataFrame(get(f"/plants/{plant_id}/daily", start=start, end=end))
    if not df.empty:
        df["day"] = pd.to_datetime(df["day"])
    return df


@st.cache_data(ttl="1h", show_spinner=False)
def hourly(plant_id: int, day: date) -> pd.DataFrame:
    return pd.DataFrame(get(f"/plants/{plant_id}/hourly", date=day), columns=["hour", "actual_kw"])


@st.cache_data(ttl="1h", show_spinner="Loading inverter health…")
def inverter_monthly(plant_id: int) -> pd.DataFrame:
    return pd.DataFrame(get(f"/plants/{plant_id}/inverters/monthly"))


@st.cache_data(ttl="1h", show_spinner=False)
def anomalies(plant_id: int | None = None, **filters: Any) -> pd.DataFrame:
    return pd.DataFrame(get("/anomalies", plant_id=plant_id, limit=500, **filters))


@st.cache_data(ttl="30m", show_spinner="Forecasting…")
def forecast(plant_id: int, day: date) -> dict:
    return get(f"/forecast/{plant_id}", date=day)


@st.cache_data(ttl="30m", show_spinner=False)
def explain(plant_id: int, day: date) -> dict:
    return get(f"/forecast/{plant_id}/explain", date=day)


def _forecast_or_none(plant_id: int, day: date) -> dict | None:
    try:
        return get(f"/forecast/{plant_id}", date=day)
    except ApiError:
        return None


@st.cache_data(ttl="30m", show_spinner="Building the 7-day outlook…")
def outlook(plant_id: int, start: date, days: int = 7) -> list[dict]:
    """Forecasts for `days` consecutive days, fetched in parallel; days the API cannot forecast are dropped."""
    wanted = [start + timedelta(days=i) for i in range(days)]
    with ThreadPoolExecutor(max_workers=days) as pool:
        results = list(pool.map(lambda d: _forecast_or_none(plant_id, d), wanted))
    return [r for r in results if r is not None]


@st.cache_data(ttl="1h", show_spinner=False)
def alerts(window_days: int = 30) -> list[dict]:
    """Outages and underperformance still active in the last `window_days` of each plant's data.

    The public datasets end in the past, so "active" is judged against each plant's last day of data.
    """
    last_day = {p["plant_id"]: date.fromisoformat(p["last_day"]) for p in plants()}
    out = []
    for e in get("/anomalies", limit=500):
        if e["event_type"] not in ("outage", "underperformance") or e["plant_id"] not in last_day:
            continue
        if date.fromisoformat(str(e["end_date"])[:10]) >= last_day[e["plant_id"]] - timedelta(days=window_days):
            out.append(e)
    return sorted(out, key=lambda e: -(e.get("energy_lost_mwh") or 0))


# ---------------------------------------------------------------------------- assistant

def ask_stream(question: str, session_id: str | None) -> Iterator[dict]:
    """Yield the API's NDJSON events: session, tool, text, done, error."""
    try:
        with requests.post(f"{API_URL}/ask/stream", json={"question": question, "session_id": session_id},
                           stream=True, timeout=(10, 600)) as r:
            if r.status_code >= 400:
                yield {"type": "error", "status": r.status_code, "message": _detail(r)}
                return
            for line in r.iter_lines(decode_unicode=True):
                if line:
                    yield json.loads(line)
    except requests.ConnectionError:
        yield {"type": "error", "status": 0, "message": f"Cannot reach the SolarMind API at {API_URL}."}
