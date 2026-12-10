# Plant fact sheet: Arbuckle Farm Solar Array (PVDAQ 2107)

## Overview
- **Location:** Arbuckle, California, in the Sacramento Valley (38.996° N, 122.134° W), elevation about 10 m. Hot-summer Mediterranean climate (Köppen Csa): dry, sunny summers and wet winters with **tule fog** in the valley from November to February.
- **Timezone:** America/Los_Angeles. The raw data is in local time *with* daylight saving time.
- **Data available:** January 2017 to December 2025. Modelling uses data from **2017-11-01**, when the current module set was commissioned. Before that, peak output stayed below about 607 kW.
- **Operator role in this project:** the company's utility-scale site and its main production asset.

## Equipment: modules, inverters, mounting, sensors
- **Mount:** fixed ground mount (Schletter racking), **tilt 25°, azimuth 180° (due south)**, no tracking.
- **Modules:** 2,880 × Hyundai HiS-M310TI (310 W, mono-Si) in 24 blocks of 120 modules. That is **893 kW DC** of nameplate capacity.
- **Inverters:** 24 × ABB TRIO-27.6-TL-OUTD-S1B three-phase string inverters (27.6 kW nominal each). Only the plant-level revenue meter is available in PVDAQ, not per-inverter data.
- **Clipping:** the plant's AC output levels off at about **707 kW**. On clear summer middays the array could produce more DC power than the inverters can convert, so that output is clipped. The observed capacity used by the models (99.9th percentile) is about 706 kW.
- **On-site weather station:** plane-of-array (POA) irradiance, ambient temperature and wind speed.

## Using the on-site POA sensor
The on-site POA sensor measures the sunlight that actually reached the panels. That makes it the key to root-cause analysis. When production falls short of the weather model:
- If output relative to *measured* sunlight is normal (on-site performance at least 95% of its seasonal normal), the shortfall is **weather**: the model's weather input overestimated the sun, often because of local fog, smoke or haze.
- If output relative to measured sunlight is low (below 90%), the shortfall is **equipment** (or soiling).
- Values in between are labelled **mixed**. When the sensor has no data, the cause is **unknown**.

The on-site POA sensor agrees with Open-Meteo GHI at r = 0.94–0.96 in every year from 2017 to 2025.

## Known history (from the anomaly detector)
- **Full plant outage 2022-02-19 to 2022-03-06** (16 days, about **64 MWh** lost). The cause is unknown. The revenue meter kept reporting (zero output) while the on-site weather station sent no data for exactly the same days. That pattern fits a site-wide shutdown (a planned outage, a grid disconnect or loss of auxiliary power) better than a communications failure.
- **Equipment underperformance 2025-05-10 to 2025-08-20** at about 90% of expected, about **62 MWh** lost. Sunlight measured on site was normal, so the loss was at the plant (likely soiling in the dry season, or a few inverters or strings offline).
- **2018 summer (2018-07-23 to 2018-09-16)** at about 80% of expected, about 50 MWh lost, cause "mixed". Wildfire smoke from the Mendocino Complex fire overlapped this period.
- **2018-11-09 to 2018-11-20** at about 68% of the model, classified as **weather**: the on-site sensor measured less sunlight. The dates match the smoke from the Camp Fire (November 2018).
- **Autumn 2020 (2020-10-02 to 2020-11-14)**, cause mixed. The August–September 2020 wildfire smoke (2020-08-22 to 2020-09-18) is classified as **weather**.
- **Nov–Dec 2025 shortfall (2025-11-17 to 2025-12-18)** at about 62% of the model: this was **tule fog**, not equipment. The on-site sensor measured much less sunlight than the weather model assumed.
- **Short outages:** 2018-04-08/09 and 2019-02-22/23 (1–2 days each).

## Forecasting notes
- The day-ahead XGBoost model achieves nRMSE 11.9% and R² 0.85 on 2024–2025 **using archived weather forecasts** (the realistic setting), with a daily energy error of about 13%. It improves RMSE by 41% over persistence.
- The largest errors come from tule fog days, which weather models often miss, and from clipping on very clear days.
- Higher temperatures lower output by roughly 0.3% per °C of estimated cell temperature, as SHAP analysis shows. That is in line with mono-Si datasheets (about −0.35 to −0.40 %/°C).

## Data quality caveats
- The 2025 irradiance file is in UTC, while the other files use local time. The pipeline handles both.
- The 2025 meter file's header says UTC, but the data is in local time.
- Temperatures are in °F in the raw files and are converted to °C.
- A single spike of 1,783 kW (2018) is removed; any value above 750 kW is treated as invalid.
