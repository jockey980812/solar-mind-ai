"""Run all anomaly detectors and store the results for the dashboard, API and assistant.

Writes to SQLite:
  inverter_daily_performance  one row per inverter-day (plant 2105)
  plant_daily_performance     one row per plant-day (both plants)
  anomaly_events              detected events, with severity, energy lost and likely cause

Usage:
    python -m solarmind.anomaly.run
"""

import time

import pandas as pd

from solarmind.anomaly import inverter, plant
from solarmind.anomaly.events import events_frame
from solarmind.config import PROCESSED_DIR, PROJECT_ROOT, SYSTEMS
from solarmind.data.database import connect

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"

SCHEMA = """
DROP TABLE IF EXISTS inverter_daily_performance;
DROP TABLE IF EXISTS plant_daily_performance;
DROP TABLE IF EXISTS anomaly_events;

-- Daily inverter health (plant 2105), from comparison with peer inverters.
CREATE TABLE inverter_daily_performance (
    plant_id          INTEGER,
    inverter_id       TEXT,
    day               TEXT,      -- local date 'YYYY-MM-DD'
    actual_kwh        REAL,
    expected_kwh      REAL,      -- what it would have made performing like its peers (season-adjusted)
    energy_lost_kwh   REAL,
    ratio_vs_peers    REAL,      -- raw specific-output ratio to the peer median
    seasonal_norm     REAL,      -- this inverter's normal ratio for the month (roof orientation)
    performance_pct   REAL,      -- 100 * ratio_vs_peers / seasonal_norm; 100 = normal
    coverage_pct      REAL,      -- % of productive intervals with telemetry
    temp_offset_c     REAL,      -- inverter temperature minus peer median
    status            TEXT,      -- ok | underperforming | outage | no_data | dark
    anomaly_score     REAL,      -- Isolation Forest score (higher = more unusual)
    unusual           INTEGER    -- 1 if flagged by Isolation Forest
);

-- Daily plant performance against weather-expected output (both plants).
CREATE TABLE plant_daily_performance (
    plant_id          INTEGER,
    day               TEXT,
    actual_kwh        REAL,
    expected_kwh      REAL,      -- from the weather model (leave-one-year-out)
    energy_lost_kwh   REAL,
    performance_pct   REAL,      -- 100 * actual / expected
    clear_sky_index   REAL,      -- 1 = cloudless day
    onsite_pr_pct     REAL,      -- output vs on-site measured sunlight, % of seasonal normal (2107 only)
    outage_hours      INTEGER,
    status            TEXT       -- ok | underperforming | outage | no_data | dark
);

-- Detected events.
CREATE TABLE anomaly_events (
    event_id             INTEGER PRIMARY KEY,
    plant_id             INTEGER,
    inverter_id          TEXT,   -- NULL for plant-level events
    event_type           TEXT,   -- outage | underperformance | weather_shortfall | no_data | unusual_pattern
    severity             TEXT,   -- info | warning | serious | critical
    start_date           TEXT,
    end_date             TEXT,
    days                 INTEGER,
    mean_performance_pct REAL,
    energy_lost_kwh      REAL,
    likely_cause         TEXT,   -- equipment | weather | mixed | telemetry | unknown
    detector             TEXT,   -- peer_comparison | expected_vs_actual | isolation_forest
    description          TEXT
);
CREATE INDEX ix_events_plant ON anomaly_events (plant_id, start_date);
"""


def run() -> pd.DataFrame:
    t0 = time.time()
    print("Inverter peer comparison + Isolation Forest (plant 2105)...")
    inv = inverter.add_isolation_forest(inverter.classify(inverter.daily_table()))
    events = inverter.detect_events(inv)

    plant_days = []
    for pid in SYSTEMS:
        print(f"Expected-vs-actual (plant {pid}, leave-one-year-out)...")
        d = plant.classify(plant.daily_table(pid))
        events += plant.detect_events(d)
        plant_days.append(d)
    pdays = pd.concat(plant_days, ignore_index=True)
    ev = events_frame(events)

    inv_out = pd.DataFrame({
        "plant_id": inverter.PLANT_ID,
        "inverter_id": inv["inverter_id"],
        "day": pd.to_datetime(inv["day"]).dt.strftime("%Y-%m-%d"),
        "actual_kwh": inv["actual_kwh"].round(2),
        "expected_kwh": inv["expected_kwh"].round(2),
        "energy_lost_kwh": inv["energy_lost_kwh"].round(2),
        "ratio_vs_peers": inv["ratio_vs_peers"].round(4),
        "seasonal_norm": inv["seasonal_norm"].round(4),
        "performance_pct": (100 * inv["performance"]).round(1),
        "coverage_pct": (100 * inv["coverage"]).round(1),
        "temp_offset_c": inv["temp_offset_c"].round(2),
        "status": inv["status"],
        "anomaly_score": inv["if_score"].round(4),
        "unusual": inv["if_flag"].astype(int),
    })
    plant_out = pd.DataFrame({
        "plant_id": pdays["plant_id"],
        "day": pdays["day"].dt.strftime("%Y-%m-%d"),
        "actual_kwh": pdays["actual_kwh"].round(1),
        "expected_kwh": pdays["expected_kwh"].round(1),
        "energy_lost_kwh": pdays["energy_lost_kwh"].round(1),
        "performance_pct": (100 * pdays["performance"]).round(1),
        "clear_sky_index": pdays["clear_sky_index"].round(3),
        "onsite_pr_pct": (100 * pdays["onsite_pr_norm"]).round(1),
        "outage_hours": pdays["outage_hours"].astype(int),
        "status": pdays["status"],
    })

    with connect() as conn:
        conn.executescript(SCHEMA)
        inv_out.to_sql("inverter_daily_performance", conn, if_exists="append", index=False)
        plant_out.to_sql("plant_daily_performance", conn, if_exists="append", index=False)
        ev.to_sql("anomaly_events", conn, if_exists="append", index=False)
        conn.commit()

    inv.to_parquet(PROCESSED_DIR / "inverter_daily.parquet")
    pdays.to_parquet(PROCESSED_DIR / "plant_daily.parquet")
    write_report(ev)
    print(f"{len(ev)} events stored ({time.time() - t0:.0f}s)")
    return ev


def write_report(ev: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    actionable = ev[ev["event_type"].isin(["outage", "underperformance"])]
    lines = ["# Anomaly detection results", "",
             "Events found across the full history of both plants. *Actionable* = outages and "
             "underperformance that point to equipment; weather shortfalls, telemetry gaps and "
             "Isolation Forest 'unusual pattern' flags are informational.", "",
             "## Summary", "",
             "| Plant | Event type | Count | Days | Energy lost (MWh) |", "|---|---|---|---|---|"]
    summary = ev.groupby(["plant_id", "event_type"]).agg(n=("days", "size"), days=("days", "sum"),
                                                         mwh=("energy_lost_kwh", "sum"))
    for (pid, et), r in summary.iterrows():
        mwh = f"{r.mwh / 1000:.1f}" if r.mwh > 0 else "—"
        lines.append(f"| {SYSTEMS[pid]['name']} | {et} | {int(r.n)} | {int(r.days)} | {mwh} |")

    lines += ["", "## Largest actionable events", "",
              "| Plant | Inverter | Type | Severity | Period | Performance | Lost (MWh) | Cause |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in actionable.nlargest(12, "energy_lost_kwh").iterrows():
        perf = f"{r.mean_performance_pct:.0f}%" if pd.notna(r.mean_performance_pct) else "—"
        lines.append(f"| {SYSTEMS[r.plant_id]['name']} | {r.inverter_id if isinstance(r.inverter_id, str) else '(plant)'} | {r.event_type} | "
                     f"{r.severity} | {r.start_date} → {r.end_date} | {perf} | "
                     f"{r.energy_lost_kwh / 1000:.1f} | {r.likely_cause} |")
    weather = ev[ev["event_type"] == "weather_shortfall"]
    if len(weather):
        lines += ["", "## Shortfalls explained by weather (not equipment)", "",
                  "| Plant | Period | Performance vs model | Why |", "|---|---|---|---|"]
        for _, r in weather.iterrows():
            lines.append(f"| {SYSTEMS[r.plant_id]['name']} | {r.start_date} → {r.end_date} | "
                         f"{r.mean_performance_pct:.0f}% | on-site sensor measured less sunlight |")
    (RESULTS_DIR / "anomaly_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
