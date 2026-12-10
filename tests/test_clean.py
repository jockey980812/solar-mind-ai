import sqlite3

import pandas as pd
import pytest

from solarmind.data import clean, database


def _frame(stamps):
    return pd.DataFrame({"v": range(len(stamps))}, index=pd.to_datetime(stamps))


def test_to_utc_hawaii_has_no_dst():
    df = clean._to_utc(_frame(["2022-01-01 12:00", "2022-07-01 12:00"]), "Pacific/Honolulu")
    assert [t.hour for t in df.index] == [22, 22]


def test_to_utc_pacific_observes_dst():
    df = clean._to_utc(_frame(["2022-01-01 12:00", "2022-07-01 12:00"]), "America/Los_Angeles")
    assert [t.hour for t in df.index] == [20, 19]


def test_to_utc_drops_nonexistent_spring_forward_time():
    # 02:30 on 2022-03-13 does not exist in US/Pacific.
    df = clean._to_utc(_frame(["2022-03-13 01:45", "2022-03-13 02:30", "2022-03-13 03:15"]),
                       "America/Los_Angeles")
    assert len(df) == 2


def test_schema_creates_tables_and_views():
    conn = sqlite3.connect(":memory:")
    database.reset(conn)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert set(database.TABLES) <= names
    assert {"daily_production", "daily_inverter_energy"} <= names


def test_write_timeseries_adds_local_time():
    conn = sqlite3.connect(":memory:")
    database.reset(conn)
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2022-07-01 19:00"], utc=True),
        "ac_power_kw": [100.0], "energy_kwh": [25.0],
        "inverters_reporting": [None], "inverters_total": [24], "plant_id": [2107],
    })
    database.write_timeseries(conn, "plant_production", df)
    utc, local = conn.execute("SELECT timestamp_utc, timestamp_local FROM plant_production").fetchone()
    assert utc == "2022-07-01 19:00:00"
    assert local == "2022-07-01 12:00:00"


@pytest.mark.skipif(not database.DB_PATH.exists(), reason="database not built")
def test_built_database_is_aligned():
    """Production and weather must line up in time (correlation is high at zero lag)."""
    df = database.query("""
        SELECT p.ac_power_kw, w.ghi_wm2 FROM plant_production p
        JOIN weather w USING (plant_id, timestamp_utc)
        WHERE p.plant_id = 2107 AND p.timestamp_utc LIKE '2022-06%'""")
    assert df["ac_power_kw"].corr(df["ghi_wm2"]) > 0.85
