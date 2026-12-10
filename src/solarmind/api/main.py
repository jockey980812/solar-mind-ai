"""SolarMind AI REST API.

    uvicorn solarmind.api.main:app --reload        # http://127.0.0.1:8000/docs

Endpoints
---------
GET  /health                              service, database, models, assistant credentials
GET  /plants                              plants with coverage and capacity
GET  /plants/{id}/summary                 last-30-days KPIs
GET  /plants/{id}/daily                   daily actual vs expected energy and status
GET  /plants/{id}/hourly?date=            measured hourly power for one day
GET  /plants/{id}/inverters/monthly       inverter performance by month (plant 2105)
GET  /forecast/{id}?date=                 hourly production forecast (default: tomorrow)
GET  /forecast/{id}/explain?date=         weather-factor contributions (SHAP, kWh)
GET  /anomalies                           detected events, filterable
POST /ask                                 ask the Claude assistant (JSON answer)
POST /ask/stream                          same, streamed as NDJSON events
DELETE /ask/{session_id}                  forget a conversation

The API is read-only over the data: there is no endpoint that writes to the database.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Annotated, Literal

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from solarmind.api import chat, queries
from solarmind.assistant.env import load_env
from solarmind.assistant.sql import QueryError
from solarmind.assistant.tools import CAUSES, EVENT_TYPES, SEVERITIES
from solarmind.config import DB_PATH, MODELS_DIR, SYSTEMS

API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_env()
    if not hasattr(app.state, "sessions"):      # tests may install their own store first
        app.state.sessions = chat.SessionStore()
    yield


app = FastAPI(
    title="SolarMind AI API",
    version=API_VERSION,
    description="Forecasts, equipment health and a Claude assistant for two NREL PVDAQ solar plants.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------- helpers

def plant_id_param(plant_id: Annotated[int, Path(description="2105 (Maui) or 2107 (Arbuckle)")]) -> int:
    if plant_id not in SYSTEMS:
        raise HTTPException(404, f"Unknown plant {plant_id}. Known plants: {sorted(SYSTEMS)}")
    return plant_id


PlantId = Annotated[int, Depends(plant_id_param)]


@app.exception_handler(QueryError)
async def query_error(_: Request, exc: QueryError):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _date_range(plant_id: int, start: date | None, end: date | None, default_days: int) -> tuple[date, date]:
    p = queries.plant(plant_id)
    last = date.fromisoformat(p["last_day"]) if p and p.get("last_day") else date.today()
    end = end or last
    start = start or end - timedelta(days=default_days - 1)
    if start > end:
        raise HTTPException(422, "start must be on or before end")
    if (end - start).days > 366 * 10:
        raise HTTPException(422, "Range too long (max 10 years)")
    return start, end


def classify_error(e: BaseException) -> tuple[int, str]:
    """Map assistant failures to an HTTP status and a message that is safe to show."""
    if isinstance(e, anthropic.AuthenticationError) or (
            isinstance(e, TypeError) and "authentication" in str(e).lower()):
        return 503, chat.SIGN_IN_HELP
    if isinstance(e, anthropic.RateLimitError):
        return 429, "The Claude API is rate limiting requests. Try again in a minute."
    if isinstance(e, anthropic.APIConnectionError):
        return 502, "Could not reach the Claude API."
    if isinstance(e, anthropic.APIStatusError):
        return 502, f"Claude API error {e.status_code}."
    return 500, f"Assistant failed: {type(e).__name__}"


# ---------------------------------------------------------------------------- models

class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    database: bool
    forecast_models: dict[int, bool]
    assistant_credentials: Literal["api_key", "profile", "none"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000, examples=["Which inverter lost the most energy?"])
    session_id: str | None = Field(None, description="Send back to continue a conversation.")


class ToolCallOut(BaseModel):
    name: str
    input: dict
    is_error: bool
    summary: str


class AskResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[ToolCallOut]
    sources: list[str]
    refused: bool
    served_by: str | None
    fallback_used: bool
    usage: dict[str, int]


# ---------------------------------------------------------------------------- service

@app.get("/health", response_model=Health, tags=["service"])
def health() -> Health:
    models = {pid: (MODELS_DIR / f"forecast_{pid}.ubj").exists() for pid in SYSTEMS}
    db = DB_PATH.exists()
    return Health(status="ok" if db and all(models.values()) else "degraded", version=API_VERSION,
                  database=db, forecast_models=models, assistant_credentials=chat.credentials_status())


# ---------------------------------------------------------------------------- plants

@app.get("/plants", tags=["plants"])
def list_plants() -> list[dict]:
    return queries.plants()


@app.get("/plants/{plant_id}/summary", tags=["plants"])
def plant_summary(plant_id: PlantId) -> dict:
    return queries.summary(plant_id)


@app.get("/plants/{plant_id}/daily", tags=["plants"])
def plant_daily(plant_id: PlantId, start: date | None = None, end: date | None = None) -> list[dict]:
    """Daily actual vs expected energy (kWh), performance (%) and status. Default: last 365 days of data."""
    start, end = _date_range(plant_id, start, end, 365)
    return queries._records(queries.daily(plant_id, start, end))


@app.get("/plants/{plant_id}/hourly", tags=["plants"])
def plant_hourly(plant_id: PlantId, date_: Annotated[date, Query(alias="date")]) -> list[dict]:
    """Measured hourly mean AC power (kW) for one local day; empty if there is no data."""
    return queries._records(queries.hourly(plant_id, date_))


@app.get("/plants/{plant_id}/inverters/monthly", tags=["equipment"])
def inverter_monthly(plant_id: PlantId) -> list[dict]:
    """Median monthly performance per inverter (100 = normal vs its peers). Plant 2105 only."""
    if plant_id != 2105:
        raise HTTPException(404, "Inverter-level data is only available for plant 2105.")
    return queries._records(queries.inverter_monthly(plant_id))


# ---------------------------------------------------------------------------- forecasts

def _forecast_call(fn, plant_id: int, day: date | None):
    try:
        return fn(plant_id, day)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from None
    except ValueError as e:                     # outside the weather data's range
        raise HTTPException(422, str(e)) from None
    except Exception as e:                      # weather service down, etc.
        raise HTTPException(502, f"Forecast failed: {type(e).__name__}: {e}") from None


@app.get("/forecast/{plant_id}", tags=["forecasts"])
def forecast(plant_id: PlantId, date_: Annotated[date | None, Query(alias="date")] = None) -> dict:
    """Hourly production forecast for one local day (default: tomorrow), from the XGBoost model."""
    from solarmind.forecasting.predict import forecast_day
    return _forecast_call(lambda p, d: forecast_day(p, d).to_dict(), plant_id, date_)


@app.get("/forecast/{plant_id}/explain", tags=["forecasts"])
def forecast_explain(plant_id: PlantId, date_: Annotated[date | None, Query(alias="date")] = None) -> dict:
    """How much each weather factor group moves that day's forecast, in kWh (TreeSHAP)."""
    from solarmind.forecasting.predict import explain_day
    return _forecast_call(explain_day, plant_id, date_)


# ---------------------------------------------------------------------------- anomalies

@app.get("/anomalies", tags=["equipment"])
def anomalies(
    plant_id: Annotated[int | None, Query()] = None,
    inverter_id: Annotated[str | None, Query(max_length=10)] = None,
    event_type: Annotated[Literal[tuple(EVENT_TYPES)] | None, Query()] = None,          # type: ignore[valid-type]
    likely_cause: Annotated[Literal[tuple(CAUSES)] | None, Query()] = None,              # type: ignore[valid-type]
    min_severity: Annotated[Literal[tuple(SEVERITIES)] | None, Query()] = None,          # type: ignore[valid-type]
    start_date: date | None = None,
    end_date: date | None = None,
    order_by: Literal["energy_lost", "start_date", "severity"] | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[dict]:
    """Detected outages, underperformance, weather shortfalls, telemetry gaps and unusual patterns."""
    if plant_id is not None:
        plant_id_param(plant_id)
    df = queries.anomalies(plant_id=plant_id, inverter_id=inverter_id, event_type=event_type,
                           likely_cause=likely_cause, min_severity=min_severity,
                           start_date=str(start_date) if start_date else None,
                           end_date=str(end_date) if end_date else None, order_by=order_by,
                           limit=limit)
    return queries._records(df)


# ---------------------------------------------------------------------------- assistant

def _session(request: Request, session_id: str | None):
    return request.app.state.sessions.get(session_id)


@app.post("/ask", response_model=AskResponse, tags=["assistant"])
def ask(body: AskRequest, request: Request) -> dict:
    """Ask SolarMind AI a question. Send the returned session_id with follow-ups."""
    session = _session(request, body.session_id)
    try:
        return chat.ask(session, body.question)
    except chat.SessionBusy:
        raise HTTPException(409, "This conversation is still answering a previous question.") from None
    except Exception as e:
        status, message = classify_error(e)
        raise HTTPException(status, message) from None


@app.post("/ask/stream", tags=["assistant"],
          responses={200: {"content": {"application/x-ndjson": {}},
                           "description": "One JSON event per line: session, tool, text, done or error."}})
def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
    """Same as /ask, but streams tool calls and answer text as they happen (NDJSON)."""
    session = _session(request, body.session_id)
    try:
        events = chat.ask_stream(session, body.question, classify_error)
    except chat.SessionBusy:
        raise HTTPException(409, "This conversation is still answering a previous question.") from None
    return StreamingResponse(events, media_type="application/x-ndjson")


@app.delete("/ask/{session_id}", status_code=204, tags=["assistant"])
def forget(session_id: str, request: Request) -> None:
    request.app.state.sessions.delete(session_id)
