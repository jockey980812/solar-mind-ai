"""Build the SolarMind SQLite database from raw PVDAQ files and Open-Meteo weather.

Usage:
    python -m solarmind.data.download   # once: fetch raw PVDAQ files (~230 MB)
    python -m solarmind.data.build      # clean, merge and load into data/solarmind.db
"""

import time

import pandas as pd

from solarmind.config import DB_PATH, PROCESSED_DIR, SYSTEMS
from solarmind.data import clean, database, weather


def _years(df: pd.DataFrame) -> range:
    ts = pd.to_datetime(df["timestamp"], utc=True)
    return range(ts.min().year, ts.max().year + 1)


def build() -> None:
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Cleaning plant 2105 inverters...")
    inverters = clean.clean_inverters_2105()
    prod_2105 = clean.plant_production_2105(inverters)

    print("Cleaning plant 2107 meter and on-site sensors...")
    prod_2107 = clean.plant_production_2107()
    onsite = clean.onsite_weather_2107()

    production = pd.concat([prod_2105, prod_2107], ignore_index=True)
    production["energy_kwh"] = production["ac_power_kw"] * 0.25

    print("Fetching Open-Meteo weather...")
    wx = pd.concat(
        [
            weather.weather_15min(2105, _years(prod_2105)),
            weather.weather_15min(2107, _years(prod_2107)),
        ],
        ignore_index=True,
    )

    # Parquet copies for notebooks and model training.
    inverters.to_parquet(PROCESSED_DIR / "inverter_readings.parquet")
    production.to_parquet(PROCESSED_DIR / "plant_production.parquet")
    wx.to_parquet(PROCESSED_DIR / "weather.parquet")
    onsite.to_parquet(PROCESSED_DIR / "onsite_weather.parquet")

    print(f"Writing {DB_PATH.name}...")
    with database.connect() as conn:
        database.reset(conn)

        plants = pd.DataFrame(
            [
                {
                    "plant_id": pid,
                    "name": c["name"],
                    "location": c["location"],
                    "latitude": c["latitude"],
                    "longitude": c["longitude"],
                    "timezone": c["timezone"],
                    "capacity_kw_dc": c["capacity_kw_dc"],
                    "inverter_count": 11 if pid == 2105 else 24,
                }
                for pid, c in SYSTEMS.items()
            ]
        )
        plants.to_sql("plants", conn, if_exists="append", index=False)

        inv_rows = []
        for i in range(1, 12):
            inv = f"inv{i:02d}"
            if inv in clean.DROPPED_INVERTERS_2105:
                status, notes = "dropped", clean.DROPPED_INVERTERS_2105[inv]
            elif inv in clean.FLAGGED_INVERTERS_2105:
                status, notes = "flagged", clean.FLAGGED_INVERTERS_2105[inv]
            else:
                status, notes = "ok", ""
            inv_rows.append({"inverter_id": inv, "plant_id": 2105, "status": status, "notes": notes})
        pd.DataFrame(inv_rows).to_sql("inverters", conn, if_exists="append", index=False)

        database.write_timeseries(conn, "inverter_readings", inverters)
        database.write_timeseries(conn, "plant_production", production)
        database.write_timeseries(conn, "weather", wx)
        database.write_timeseries(conn, "onsite_weather", onsite)
        conn.commit()

        for table in database.TABLES:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:<18} {n:>10,} rows")

    print(f"Done in {time.time() - t0:.0f}s -> {DB_PATH}")


if __name__ == "__main__":
    build()
