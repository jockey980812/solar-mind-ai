
"""Local data client for the SolarMind Streamlit dashboard.

The dashboard calls the existing data and forecasting modules directly.
A separate FastAPI server is no longer required.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile

import json
from datetime import date, timedelta
from typing import Any, Iterator

import anthropic
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solarmind.api import chat, queries


import shutil
import tempfile
import zipfile
import requests

from solarmind.config import DB_PATH, MODELS_DIR, SYSTEMS


DATABASE_URL = (
    "https://github.com/jockey980812/solar-mind-ai/"
    "releases/download/v1.0.0/solarmind.zip"
)


def ensure_database():
    """Download and extract the SQLite database if it is missing."""

    if DB_PATH.is_file() and DB_PATH.stat().st_size > 0:
        return

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    archive_path = None
    database_temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".zip",
            dir=DB_PATH.parent,
            delete=False,
        ) as temp:
            archive_path = temp.name

        with requests.get(
            DATABASE_URL,
            stream=True,
            timeout=(20, 180),
        ) as response:
            response.raise_for_status()

            with open(archive_path, "wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)

        with zipfile.ZipFile(archive_path, "r") as archive:
            matches = [
                name for name in archive.namelist()
                if name.split("/")[-1] == DB_PATH.name
            ]

            if len(matches) != 1:
                raise RuntimeError(
                    "Expected exactly one solarmind.db file in the ZIP archive."
                )

            with tempfile.NamedTemporaryFile(
                dir=DB_PATH.parent,
                delete=False,
            ) as temp:
                database_temp_path = temp.name

            with archive.open(matches[0]) as source:
                with open(database_temp_path, "wb") as destination:
                    shutil.copyfileobj(source, destination)

        if os.path.getsize(database_temp_path) == 0:
            raise RuntimeError("Downloaded database is empty.")

        os.replace(database_temp_path, DB_PATH)
        database_temp_path = None

    except Exception as error:
        raise RuntimeError(
            f"Could not download SolarMind database: {error}"
        ) from error

    finally:
        for path in (archive_path, database_temp_path):
            if path and os.path.exists(path):
                os.remove(path)


ensure_database()

from solarmind.api import chat, queries
from solarmind.assistant.env import load_env
from solarmind.forecasting.predict import forecast_day, explain_day



class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# Load local environment settings and maintain assistant sessions.
load_env()
_sessions = chat.SessionStore()


def _date_range(
    plant_id: int,
    start: date | None,
    end: date | None,
    default_days: int = 365,
) -> tuple[date, date]:
    plant = queries.plant(plant_id)
    last = (
        date.fromisoformat(plant["last_day"])
        if plant and plant.get("last_day")
        else date.today()
    )
    end = end or last
    start = start or end - timedelta(days=default_days - 1)

    if start > end:
        raise ApiError(422, "Start date must be on or before end date.")

    return start, end


def _classify_error(error: BaseException) -> tuple[int, str]:
    if isinstance(error, anthropic.AuthenticationError):
        return 503, chat.SIGN_IN_HELP

    if isinstance(error, anthropic.RateLimitError):
        return 429, "The Claude API is rate limiting requests. Try again in a minute."

    if isinstance(error, anthropic.APIConnectionError):
        return 502, "Could not reach the Claude API."

    if isinstance(error, anthropic.APIStatusError):
        return 502, f"Claude API error {error.status_code}."

    return 500, f"Assistant failed: {type(error).__name__}"


# ---------------------------------------------------------------------
# Cached dashboard data
# ---------------------------------------------------------------------

@st.cache_data(ttl="30s", show_spinner=False)
def health() -> dict:
    models = {
        pid: (MODELS_DIR / f"forecast_{pid}.ubj").exists()
        for pid in SYSTEMS
    }
    database = DB_PATH.exists()

    return {
        "status": "ok" if database and all(models.values()) else "degraded",
        "version": "1.0.0",
        "database": database,
        "forecast_models": models,
        "assistant_credentials": chat.credentials_status(),
    }


@st.cache_data(ttl="1h", show_spinner=False)
def plants() -> list[dict]:
    return queries.plants()


@st.cache_data(ttl="1h", show_spinner=False)
def summary(plant_id: int) -> dict:
    return queries.summary(plant_id)


@st.cache_data(ttl="1h", show_spinner="Loading daily production…")
def daily(
    plant_id: int,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    start, end = _date_range(plant_id, start, end)
    df = queries.daily(plant_id, start, end).copy()

    if not df.empty:
        df["day"] = pd.to_datetime(df["day"])

    return df


@st.cache_data(ttl="1h", show_spinner=False)
def hourly(plant_id: int, day: date) -> pd.DataFrame:
    df = queries.hourly(plant_id, day).copy()

    if df.empty:
        return pd.DataFrame(columns=["hour", "actual_kw"])

    return df


@st.cache_data(ttl="1h", show_spinner="Loading inverter health…")
def inverter_monthly(plant_id: int) -> pd.DataFrame:
    return queries.inverter_monthly(plant_id).copy()


@st.cache_data(ttl="1h", show_spinner=False)
def anomalies(plant_id: int | None = None, **filters: Any) -> pd.DataFrame:
    filters.pop("limit", None)
    filters = {key: value for key, value in filters.items() if value is not None}

    return queries.anomalies(
        plant_id=plant_id,
        limit=500,
        **filters,
    ).copy()


@st.cache_data(ttl="30m", show_spinner="Forecasting…")
def forecast(plant_id: int, day: date) -> dict:
    try:
        return forecast_day(plant_id, day).to_dict()
    except FileNotFoundError as error:
        raise ApiError(503, str(error)) from None
    except ValueError as error:
        raise ApiError(422, str(error)) from None
    except Exception as error:
        raise ApiError(
            502,
            f"Forecast failed: {type(error).__name__}: {error}",
        ) from None


@st.cache_data(ttl="30m", show_spinner=False)
def explain(plant_id: int, day: date) -> dict:
    try:
        return explain_day(plant_id, day)
    except FileNotFoundError as error:
        raise ApiError(503, str(error)) from None
    except ValueError as error:
        raise ApiError(422, str(error)) from None
    except Exception as error:
        raise ApiError(
            502,
            f"Forecast explanation failed: {type(error).__name__}: {error}",
        ) from None


def _forecast_or_none(plant_id: int, day: date) -> dict | None:
    try:
        return forecast(plant_id, day)
    except ApiError:
        return None


@st.cache_data(ttl="30m", show_spinner="Building the 7-day outlook…")
def outlook(plant_id: int, start: date, days: int = 7) -> list[dict]:
    wanted = [start + timedelta(days=i) for i in range(days)]
    return [
        result
        for day in wanted
        if (result := _forecast_or_none(plant_id, day)) is not None
    ]


@st.cache_data(ttl="1h", show_spinner=False)
def alerts(window_days: int = 30) -> list[dict]:
    """Return recent actionable events relative to each plant's last data day."""

    last_day = {
        plant["plant_id"]: date.fromisoformat(plant["last_day"])
        for plant in plants()
        if plant.get("last_day")
    }

    events = queries.anomalies(limit=500)
    records = queries._records(events)
    result = []

    for event in records:
        plant_id = event["plant_id"]

        if event["event_type"] not in ("outage", "underperformance"):
            continue

        if plant_id not in last_day:
            continue

        event_end = date.fromisoformat(str(event["end_date"])[:10])

        if event_end >= last_day[plant_id] - timedelta(days=window_days):
            result.append(event)

    return sorted(
        result,
        key=lambda event: -(event.get("energy_lost_mwh") or 0),
    )


# ---------------------------------------------------------------------
# Local AI assistant
# ---------------------------------------------------------------------

def ask_stream(
    question: str,
    session_id: str | None,
) -> Iterator[dict]:
    """Yield the same session/tool/text/done/error events as the REST API."""

    try:
        session = _sessions.get(session_id)

        for line in chat.ask_stream(session, question, _classify_error):
            if line:
                yield json.loads(line)

    except chat.SessionBusy:
        yield {
            "type": "error",
            "status": 409,
            "message": "This conversation is still answering a previous question.",
        }

    except Exception as error:
        status, message = _classify_error(error)
        yield {
            "type": "error",
            "status": status,
            "message": message,
        }
