"""Clean raw PVDAQ CSVs into tidy, UTC-indexed 15-minute time series.

Every decision below comes from profiling the raw files (see notebooks/01_eda.ipynb
and docs/data_quality.md). The short version:

System 2105 (Maui Ocean Center)
  * Inverter files are in local time (Hawaii, no DST).
  * The column labelled "ac_output (kWh)" behaves like instantaneous AC power in kW.
  * inv11 duplicates inv04 (r = 0.999) and is dropped.
  * inv06 never exceeds ~0.13 kW: a dead/mis-scaled channel. Kept, but flagged.
  * Power factor contains corrupt values up to 1e41 and is dropped.
  * meter_data is an exact copy of the wind-speed channel and is dropped.
  * On-site irradiance has a time offset that changes year to year; it is not used.
    Weather comes from Open-Meteo instead (see weather.py).

System 2107 (Arbuckle Farm Solar Array)
  * Revenue meter, 15-min, local time with DST (US/Pacific). Clean, 2017-2025.
  * The 2024 and 2025 files overlap; the first value for each timestamp is kept.
  * irradiance_15m_data_2025 is genuinely UTC; the other irradiance files are local.
  * Ambient temperature is in Fahrenheit.
  * AC output is clipped at ~707 kW by the inverters; values above 750 kW are spikes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from solarmind.config import RAW_DIR, RESAMPLE_FREQ, SYSTEMS

# --- System 2105 inverter metadata -------------------------------------------------
DROPPED_INVERTERS_2105 = {"inv11": "exact duplicate of inv04 (r = 0.999)"}
FLAGGED_INVERTERS_2105 = {"inv06": "channel never exceeds 0.13 kW; dead or mis-scaled sensor"}

INVERTER_COLUMNS = {
    "ac_output_(kwh)": "ac_power_kw",
    "ac_voltage_(v)": "ac_voltage_v",
    "dc_voltage_(v)": "dc_voltage_v",
    "temperature_(c)": "inverter_temp_c",
}

SPIKE_LIMIT_KW_2107 = 750.0


def _read(path: Path) -> pd.DataFrame:
    """Read a PVDAQ CSV and return it indexed by its (naive) timestamp column."""
    df = pd.read_csv(path)
    tcol = next(c for c in df.columns if "measured_on" in c)
    df[tcol] = pd.to_datetime(df[tcol])
    df = df.set_index(tcol).sort_index()
    df.index.name = "timestamp"
    return df[~df.index.duplicated(keep="first")]


def _to_utc(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Localize naive local timestamps (handling DST gaps/overlaps) and convert to UTC."""
    idx = df.index.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    out = df.copy()
    out.index = idx
    out = out[out.index.notna()]
    out.index = out.index.tz_convert("UTC")
    return out


def _resample(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample(RESAMPLE_FREQ).mean()


# --- 2105: inverter-level data -----------------------------------------------------
def clean_inverters_2105() -> pd.DataFrame:
    """Long-format table: one row per (timestamp, inverter) at 15-minute resolution."""
    tz = SYSTEMS[2105]["timezone"]
    frames = []
    for i in range(1, 12):
        inv = f"inv{i:02d}"
        if inv in DROPPED_INVERTERS_2105:
            continue
        raw = _read(RAW_DIR / "2105" / f"2105_{inv}_data.csv")
        renamed = {}
        for col in raw.columns:
            for key, new in INVERTER_COLUMNS.items():
                if key in col:
                    renamed[col] = new
        df = raw[list(renamed)].rename(columns=renamed)

        # Physical sanity limits.
        df["ac_power_kw"] = df["ac_power_kw"].where(df["ac_power_kw"].between(0, 60))
        df["dc_voltage_v"] = df["dc_voltage_v"].where(df["dc_voltage_v"].between(0, 1000))
        df["ac_voltage_v"] = df["ac_voltage_v"].where(df["ac_voltage_v"].between(0, 300))
        df["inverter_temp_c"] = df["inverter_temp_c"].where(df["inverter_temp_c"].between(-10, 100))
        # inv07 reports AC voltage in its DC voltage column too.
        if inv == "inv07":
            df["dc_voltage_v"] = np.nan

        df = _resample(_to_utc(df, tz))
        df = df.dropna(how="all")
        df["inverter_id"] = inv
        frames.append(df.reset_index())

    out = pd.concat(frames, ignore_index=True)
    out["plant_id"] = 2105
    return out


def plant_production_2105(inverters: pd.DataFrame) -> pd.DataFrame:
    """Plant-level AC power = sum of healthy inverters, with a completeness count."""
    healthy = inverters[~inverters["inverter_id"].isin(FLAGGED_INVERTERS_2105)]
    wide = healthy.pivot_table(index="timestamp", columns="inverter_id", values="ac_power_kw")
    out = pd.DataFrame(
        {
            "ac_power_kw": wide.sum(axis=1, min_count=1),
            "inverters_reporting": wide.notna().sum(axis=1),
            "inverters_total": wide.shape[1],
        }
    )
    out["plant_id"] = 2105
    return out.reset_index()


# --- 2107: plant meter and on-site sensors -----------------------------------------
def _concat_files(names: list[str], utc_files: set[str], tz: str) -> pd.DataFrame:
    frames = []
    for name in names:
        df = _read(RAW_DIR / "2107" / name)
        if name in utc_files:
            df.index = df.index.tz_localize("UTC")
        else:
            df = _to_utc(df, tz)
        frames.append(df)
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="first")]


def plant_production_2107() -> pd.DataFrame:
    tz = SYSTEMS[2107]["timezone"]
    meter = _concat_files(
        ["2107_meter_15m_data.csv", "2107_meter_15m_data_2024.csv", "2107_meter_15m_data_2025.csv"],
        utc_files=set(),  # the 2025 file says "utc_measured_on" but is local time (peaks at local noon)
        tz=tz,
    )
    power = meter.iloc[:, 0].rename("ac_power_kw")
    power = power.where(power.between(0, SPIKE_LIMIT_KW_2107))
    out = _resample(power.to_frame())
    out["inverters_reporting"] = np.nan  # plant meter: no inverter breakdown
    out["inverters_total"] = 24
    out["plant_id"] = 2107
    return out.reset_index()


def onsite_weather_2107() -> pd.DataFrame:
    """On-site sensors for 2107: plane-of-array irradiance, ambient temperature, wind."""
    tz = SYSTEMS[2107]["timezone"]
    irr = _concat_files(
        ["2107_irradiance_data.csv", "2107_irradiance_data_2024.csv", "2107_irradiance_15m_data_2025.csv"],
        utc_files={"2107_irradiance_15m_data_2025.csv"},
        tz=tz,
    ).iloc[:, 0].rename("poa_irradiance_wm2")
    env = _concat_files(
        ["2107_environment_data.csv", "2107_environment_data_2024.csv", "2107_environment_15m_data_2025.csv"],
        utc_files=set(),
        tz=tz,
    )
    env.columns = ["ambient_temp_f", "wind_speed_mph", "wind_direction_deg"]

    irr = irr.where(irr.between(0, 1500))
    temp_c = ((env["ambient_temp_f"] - 32) * 5 / 9).rename("ambient_temp_c")
    temp_c = temp_c.where(temp_c.between(-20, 55))
    wind_ms = (env["wind_speed_mph"] * 0.44704).rename("wind_speed_ms")
    wind_ms = wind_ms.where(wind_ms.between(0, 60))

    out = _resample(pd.concat([irr, temp_c, wind_ms], axis=1))
    out["plant_id"] = 2107
    return out.reset_index()
