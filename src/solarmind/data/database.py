"""SQLite schema and helpers.

The schema is deliberately simple and well-commented, because the LLM assistant
will read it (via `schema_description()`) to write its own SQL queries.
"""

import sqlite3
from contextlib import contextmanager

import pandas as pd

from solarmind.config import DB_PATH, SYSTEMS

SCHEMA = """
-- One row per solar plant.
CREATE TABLE IF NOT EXISTS plants (
    plant_id        INTEGER PRIMARY KEY,   -- NREL PVDAQ system id (2105, 2107)
    name            TEXT NOT NULL,
    location        TEXT,
    latitude        REAL,
    longitude       REAL,
    timezone        TEXT,                  -- IANA timezone of the plant
    capacity_kw_dc  REAL,                  -- nameplate DC capacity
    inverter_count  INTEGER
);

-- One row per inverter (only plant 2105 has inverter-level data).
CREATE TABLE IF NOT EXISTS inverters (
    inverter_id     TEXT,                  -- e.g. 'inv01'
    plant_id        INTEGER REFERENCES plants(plant_id),
    status          TEXT,                  -- 'ok' | 'flagged' | 'dropped'
    notes           TEXT,
    PRIMARY KEY (plant_id, inverter_id)
);

-- 15-minute inverter readings (plant 2105).
CREATE TABLE IF NOT EXISTS inverter_readings (
    plant_id        INTEGER,
    inverter_id     TEXT,
    timestamp_utc   TEXT,                  -- 'YYYY-MM-DD HH:MM:SS', start of 15-min interval
    timestamp_local TEXT,                  -- same instant in the plant's local time
    ac_power_kw     REAL,                  -- mean AC power over the interval
    ac_voltage_v    REAL,
    dc_voltage_v    REAL,
    inverter_temp_c REAL
);

-- 15-minute plant-level production.
CREATE TABLE IF NOT EXISTS plant_production (
    plant_id            INTEGER,
    timestamp_utc       TEXT,
    timestamp_local     TEXT,
    ac_power_kw         REAL,              -- mean AC power over the interval
    energy_kwh          REAL,              -- ac_power_kw * 0.25 h
    inverters_reporting INTEGER,           -- 2105 only: healthy inverters with data
    inverters_total     INTEGER
);

-- 15-minute modelled weather from the Open-Meteo archive (both plants).
CREATE TABLE IF NOT EXISTS weather (
    plant_id        INTEGER,
    timestamp_utc   TEXT,
    timestamp_local TEXT,
    ghi_wm2         REAL,                  -- global horizontal irradiance
    dni_wm2         REAL,                  -- direct normal irradiance
    dhi_wm2         REAL,                  -- diffuse horizontal irradiance
    air_temp_c      REAL,
    humidity_pct    REAL,
    cloud_cover_pct REAL,
    wind_speed_kmh  REAL,
    precip_mm       REAL
);

-- 15-minute on-site sensor readings (plant 2107).
CREATE TABLE IF NOT EXISTS onsite_weather (
    plant_id            INTEGER,
    timestamp_utc       TEXT,
    timestamp_local     TEXT,
    poa_irradiance_wm2  REAL,              -- plane-of-array irradiance
    ambient_temp_c      REAL,
    wind_speed_ms       REAL
);

CREATE INDEX IF NOT EXISTS ix_inv_ts   ON inverter_readings (plant_id, inverter_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS ix_prod_ts  ON plant_production  (plant_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS ix_wx_ts    ON weather           (plant_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS ix_onsite_ts ON onsite_weather   (plant_id, timestamp_utc);

-- Daily energy per plant, by local calendar day.
CREATE VIEW IF NOT EXISTS daily_production AS
SELECT plant_id,
       date(timestamp_local)      AS day,
       ROUND(SUM(energy_kwh), 1)  AS energy_kwh,
       ROUND(MAX(ac_power_kw), 1) AS peak_power_kw,
       COUNT(ac_power_kw)         AS intervals_with_data
FROM plant_production
GROUP BY plant_id, day;

-- Daily energy per inverter, by local calendar day.
CREATE VIEW IF NOT EXISTS daily_inverter_energy AS
SELECT plant_id, inverter_id,
       date(timestamp_local)            AS day,
       ROUND(SUM(ac_power_kw) * 0.25, 2) AS energy_kwh,
       ROUND(MAX(ac_power_kw), 2)       AS peak_power_kw
FROM inverter_readings
GROUP BY plant_id, inverter_id, day;
"""

TABLES = ["plants", "inverters", "inverter_readings", "plant_production", "weather", "onsite_weather"]


@contextmanager
def connect(path=DB_PATH):
    conn = sqlite3.connect(path)
    try:
        yield conn
    finally:
        conn.close()


def _with_time_columns(df: pd.DataFrame, plant_id: int) -> pd.DataFrame:
    """Replace the UTC `timestamp` column with text UTC + local-time columns."""
    ts = pd.to_datetime(df.pop("timestamp"), utc=True)
    local = ts.dt.tz_convert(SYSTEMS[plant_id]["timezone"])
    df.insert(0, "timestamp_local", local.dt.strftime("%Y-%m-%d %H:%M:%S"))
    df.insert(0, "timestamp_utc", ts.dt.strftime("%Y-%m-%d %H:%M:%S"))
    return df


def write_timeseries(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    parts = []
    for plant_id, part in df.groupby("plant_id"):
        part = _with_time_columns(part.copy(), int(plant_id))
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    out[cols].to_sql(table, conn, if_exists="append", index=False, chunksize=50_000)


def reset(conn: sqlite3.Connection) -> None:
    for view in ["daily_production", "daily_inverter_energy"]:
        conn.execute(f"DROP VIEW IF EXISTS {view}")
    for table in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.executescript(SCHEMA)


def query(sql: str, params=None) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def schema_description() -> str:
    """The schema DDL, for prompting the LLM."""
    return SCHEMA
