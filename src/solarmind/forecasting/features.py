"""Feature engineering for production forecasting.

Everything here can be computed from a weather forecast plus the calendar, so
the same features work for historical training and for a live "tomorrow" forecast.
"""

import numpy as np
import pandas as pd

ALBEDO = 0.2
NOCT_RISE_PER_WM2 = 25 / 800  # cell heats ~25 C above air at 800 W/m2 (NOCT-style estimate)

FEATURES = [
    # sunlight
    "ghi_wm2", "dni_wm2", "dhi_wm2", "poa_wm2", "clearsky_ghi_wm2", "clearsky_index",
    # clouds and moisture
    "cloud_cover_pct", "humidity_pct", "precip_mm",
    # temperature and wind
    "air_temp_c", "cell_temp_est_c", "wind_speed_kmh",
    # sun geometry and calendar
    "solar_zenith_deg", "solar_azimuth_deg", "cos_aoi", "hour_local", "doy_sin", "doy_cos",
]

# Groups used to answer "how much does each kind of weather matter?" with SHAP.
FEATURE_GROUPS = {
    "Sunlight (irradiance)": ["ghi_wm2", "dni_wm2", "dhi_wm2", "poa_wm2"],
    "Clouds & moisture": ["clearsky_index", "cloud_cover_pct", "humidity_pct", "precip_mm"],
    "Temperature": ["air_temp_c", "cell_temp_est_c"],
    "Wind": ["wind_speed_kmh"],
    "Sun position & season": ["clearsky_ghi_wm2", "solar_zenith_deg", "solar_azimuth_deg",
                              "cos_aoi", "hour_local", "doy_sin", "doy_cos"],
}


def solar_position(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """Solar zenith and azimuth in degrees (NOAA general solar position equations).

    Accurate to well under a degree, which is plenty for hourly modelling.
    """
    t = pd.DatetimeIndex(times_utc)
    doy = t.day_of_year.to_numpy()
    hour = (t.hour + t.minute / 60 + t.second / 3600).to_numpy()

    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)  # fractional year (rad)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))

    true_solar_min = hour * 60 + eqtime + 4 * lon
    ha = np.radians(true_solar_min / 4 - 180)  # hour angle
    phi = np.radians(lat)

    cos_z = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    cos_z = np.clip(cos_z, -1, 1)
    zenith = np.degrees(np.arccos(cos_z))

    sin_z = np.sin(np.radians(zenith))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_az = (np.sin(decl) - np.sin(phi) * cos_z) / (np.cos(phi) * sin_z)
    az = np.degrees(np.arccos(np.clip(np.nan_to_num(cos_az), -1, 1)))
    azimuth = np.where(ha > 0, 360 - az, az)  # measured clockwise from north

    return pd.DataFrame({"solar_zenith_deg": zenith, "solar_azimuth_deg": azimuth}, index=t)


def clearsky_ghi(zenith_deg: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI model (W/m2)."""
    cz = np.cos(np.radians(zenith_deg))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ghi = 1098 * cz * np.exp(-0.057 / cz)
    return np.where(cz > 0.01, ghi, 0.0)


def plane_of_array(ghi, dni, dhi, zenith, azimuth, tilt, surface_az) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic-sky transposition of irradiance onto a tilted panel. Returns (poa, cos_aoi)."""
    z, a = np.radians(zenith), np.radians(azimuth)
    if tilt is None:  # unknown/varied orientation: treat as horizontal
        cos_aoi = np.cos(z)
        tilt_r = 0.0
    else:
        tilt_r, saz = np.radians(tilt), np.radians(surface_az)
        cos_aoi = np.cos(z) * np.cos(tilt_r) + np.sin(z) * np.sin(tilt_r) * np.cos(a - saz)
    cos_aoi = np.clip(cos_aoi, 0, 1)
    beam = dni * cos_aoi
    sky = dhi * (1 + np.cos(tilt_r)) / 2
    ground = ghi * ALBEDO * (1 - np.cos(tilt_r)) / 2
    return np.clip(beam + sky + ground, 0, None), cos_aoi


def build_features(weather_hourly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add solar geometry, plane-of-array irradiance and calendar features.

    `weather_hourly` is indexed by UTC hour-ending timestamps (Open-Meteo convention:
    radiation is the mean over the preceding hour), so geometry is computed at mid-hour.
    """
    df = weather_hourly.copy()
    mid = df.index - pd.Timedelta(minutes=30)
    pos = solar_position(mid, cfg["latitude"], cfg["longitude"])
    df["solar_zenith_deg"] = pos["solar_zenith_deg"].to_numpy()
    df["solar_azimuth_deg"] = pos["solar_azimuth_deg"].to_numpy()

    df["clearsky_ghi_wm2"] = clearsky_ghi(df["solar_zenith_deg"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        csi = df["ghi_wm2"] / df["clearsky_ghi_wm2"]
    df["clearsky_index"] = csi.where(df["clearsky_ghi_wm2"] > 50).clip(0, 1.5)

    poa, cos_aoi = plane_of_array(
        df["ghi_wm2"].to_numpy(), df["dni_wm2"].to_numpy(), df["dhi_wm2"].to_numpy(),
        df["solar_zenith_deg"].to_numpy(), df["solar_azimuth_deg"].to_numpy(),
        cfg.get("tilt"), cfg.get("azimuth") or 180.0,
    )
    df["poa_wm2"] = poa
    df["cos_aoi"] = cos_aoi
    df["cell_temp_est_c"] = df["air_temp_c"] + NOCT_RISE_PER_WM2 * df["poa_wm2"]

    local = mid.tz_convert(cfg["timezone"])
    df["hour_local"] = local.hour + local.minute / 60
    doy = local.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def is_daylight(df: pd.DataFrame) -> pd.Series:
    return df["solar_zenith_deg"] < 90
