"""Assemble the hourly modelling table: production target + weather features."""

import numpy as np
import pandas as pd

from solarmind.config import SYSTEMS
from solarmind.data.database import query
from solarmind.data.weather import hourly_weather
from solarmind.forecasting.features import build_features, is_daylight

OUTAGE_POA_WM2 = 300     # strong sun...
OUTAGE_POWER_FRAC = 0.02  # ...but under 2% of capacity -> outage / curtailment


def hourly_production(plant_id: int) -> pd.DataFrame:
    """Hourly mean AC power, labelled by hour *ending* (to match Open-Meteo radiation)."""
    df = query(
        """SELECT timestamp_utc, ac_power_kw, inverters_reporting, inverters_total
           FROM plant_production WHERE plant_id = ? AND ac_power_kw IS NOT NULL""",
        (plant_id,),
    )
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    # Plant 2105 sums its inverters: only trust intervals where every healthy inverter reported.
    if plant_id == 2105:
        df = df[df["inverters_reporting"] == df["inverters_total"]]

    df["hour_end"] = df["ts"].dt.floor("h") + pd.Timedelta(hours=1)
    hourly = df.groupby("hour_end").agg(ac_power_kw=("ac_power_kw", "mean"),
                                        intervals=("ac_power_kw", "size"))
    hourly = hourly[hourly["intervals"] >= 3].drop(columns="intervals")
    hourly.index.name = "time"
    return hourly


def capacity_kw(power: pd.Series) -> float:
    """Observed AC capacity: a high percentile of hourly power (robust to spikes)."""
    return float(power.quantile(0.999))


def modelling_table(plant_id: int) -> tuple[pd.DataFrame, float]:
    """Daylight hours with features, target, split label and an outage flag."""
    cfg = SYSTEMS[plant_id]
    prod = hourly_production(plant_id)
    years = range(prod.index.min().year, prod.index.max().year + 1)
    wx = build_features(hourly_weather(plant_id, years), cfg)

    df = wx.join(prod, how="inner")
    df = df[is_daylight(df)].copy()
    if cfg.get("data_start"):  # skip commissioning period (partial plant)
        df = df[df.index >= pd.Timestamp(cfg["data_start"], tz=cfg["timezone"])]
    cap = capacity_kw(df["ac_power_kw"])

    df["outage"] = (df["poa_wm2"] > OUTAGE_POA_WM2) & (df["ac_power_kw"] < OUTAGE_POWER_FRAC * cap)

    local_year = df.index.tz_convert(cfg["timezone"]).year
    split = np.full(len(df), "", dtype=object)
    for name in ("train", "val", "test"):
        lo, hi = cfg[f"{name}_years"]
        split[(local_year >= lo) & (local_year <= hi)] = name
    df["split"] = split
    df = df[df["split"] != ""]
    return df, cap
