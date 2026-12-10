"""Historical weather from the Open-Meteo archive API (free, no API key).

Why not only the on-site sensors? To forecast *tomorrow* we only have a weather
forecast, never tomorrow's measured irradiance. Training on modelled weather of
the same kind as the forecast keeps training and prediction consistent. On-site
sensors are kept separately for validation and analytics.
"""

import time

import pandas as pd
import requests

from solarmind.config import RAW_DIR, RESAMPLE_FREQ, SYSTEMS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARS = [
    "shortwave_radiation",        # GHI, W/m2
    "direct_normal_irradiance",   # DNI, W/m2
    "diffuse_radiation",          # DHI, W/m2
    "temperature_2m",             # C
    "relative_humidity_2m",       # %
    "cloud_cover",                # %
    "wind_speed_10m",             # km/h
    "precipitation",              # mm
]

RENAME = {
    "shortwave_radiation": "ghi_wm2",
    "direct_normal_irradiance": "dni_wm2",
    "diffuse_radiation": "dhi_wm2",
    "temperature_2m": "air_temp_c",
    "relative_humidity_2m": "humidity_pct",
    "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_kmh",
    "precipitation": "precip_mm",
}

# Open-Meteo radiation values are averages over the *preceding* hour.
RADIATION_COLS = ["ghi_wm2", "dni_wm2", "dhi_wm2"]


def _get_hourly(url: str, params: dict) -> pd.DataFrame:
    """Call an Open-Meteo endpoint and return hourly data indexed by UTC time."""
    params = {**params, "hourly": ",".join(HOURLY_VARS), "timezone": "GMT"}
    for attempt in range(5):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code == 429:  # rate-limited: back off and retry
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        df = pd.DataFrame(resp.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df.set_index("time").rename(columns=RENAME)
    raise RuntimeError("Open-Meteo rate limit: try again later")


def fetch_year(lat: float, lon: float, year: int, url: str = ARCHIVE_URL) -> pd.DataFrame:
    # Archives lag real time by a few days; never ask for dates they don't have.
    latest = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)).date()
    end = min(pd.Timestamp(f"{year}-12-31").date(), latest)
    return _get_hourly(url, {"latitude": lat, "longitude": lon,
                             "start_date": f"{year}-01-01", "end_date": end.isoformat()})


def _cached_years(system_id: int, years: range, url: str, suffix: str) -> pd.DataFrame:
    cache = RAW_DIR / "weather" / f"{system_id}{suffix}.parquet"
    have = pd.read_parquet(cache) if cache.exists() else None
    if have is not None and {*years} <= set(have.index.year):
        return have
    cfg = SYSTEMS[system_id]
    frames = [] if have is None else [have]
    for year in years:
        if have is not None and year in set(have.index.year):
            continue
        print(f"  weather{suffix} {system_id} {year}")
        frames.append(fetch_year(cfg["latitude"], cfg["longitude"], year, url))
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def hourly_weather(system_id: int, years: range) -> pd.DataFrame:
    """Hourly *observed* (reanalysis) weather for a plant, cached under data/raw/weather/."""
    return _cached_years(system_id, years, ARCHIVE_URL, "")


def historical_forecasts(system_id: int, years: range) -> pd.DataFrame:
    """Archived weather *forecasts* (what was predicted at the time), for honest evaluation.

    Open-Meteo stitches these from the first hours of successive model runs, so they are
    short-range forecasts: realistic, but slightly better than a true 24-h-ahead forecast.
    """
    return _cached_years(system_id, years, HISTORICAL_FORECAST_URL, "_forecast")


def archive_range(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Observed weather for an arbitrary date range (YYYY-MM-DD)."""
    return _get_hourly(ARCHIVE_URL, {"latitude": lat, "longitude": lon,
                                     "start_date": start, "end_date": end})


def live_forecast(lat: float, lon: float, days: int = 3) -> pd.DataFrame:
    """Current weather forecast (today + the next days), for predicting tomorrow."""
    return _get_hourly(FORECAST_URL, {"latitude": lat, "longitude": lon,
                                      "forecast_days": days, "past_days": 1})


def weather_15min(system_id: int, years: range) -> pd.DataFrame:
    """Interpolate hourly weather to 15-minute resolution.

    Radiation is a backward-looking hourly mean, so it is placed at the middle of
    its hour (t - 30 min) before interpolating; instantaneous variables stay put.
    """
    hourly = hourly_weather(system_id, years)
    rad = hourly[RADIATION_COLS].copy()
    rad.index = rad.index - pd.Timedelta(minutes=30)
    rest = hourly.drop(columns=RADIATION_COLS)

    def interp(df: pd.DataFrame) -> pd.DataFrame:
        return df.resample(RESAMPLE_FREQ).mean().interpolate(method="time", limit=4)

    out = pd.concat([interp(rad), interp(rest)], axis=1)
    out[RADIATION_COLS] = out[RADIATION_COLS].clip(lower=0)
    out["precip_mm"] = out["precip_mm"] / 4  # hourly total spread over four 15-min slots
    out.index.name = "timestamp"
    out["plant_id"] = system_id
    return out.reset_index()
