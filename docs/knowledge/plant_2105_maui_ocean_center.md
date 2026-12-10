# Plant fact sheet: Maui Ocean Center (PVDAQ 2105)

## Overview
- **Location:** Maui, Hawaii (20.884° N, 156.341° W), elevation about 10 m. Tropical rainforest climate (Köppen Af).
- **Timezone:** Pacific/Honolulu (UTC−10, no daylight saving time).
- **Data available:** December 2018 to November 2023 (about 4.9 years).
- **Operator role in this project:** the company's small commercial rooftop site. It is the only plant with inverter-level telemetry, so inverter-level fault detection runs here.

## Equipment: modules, inverters, mounting
- **Mount:** rooftop. The roof sections face different directions, so the metadata lists tilt and azimuth as "varies". The forecasting model treats the array as horizontal.
- **Modules:** SunPower SPR-X22-360 (360 W, mono-Si).
- **Inverters:** 11 inverter channels, `inv01` to `inv11` (string inverters, 15-minute data).

## Capacity
The PVDAQ metadata gives **110 kW DC**, but that figure is out of date. The healthy inverters together peak at about **190 kW AC** and the plant averages about 1,000 kWh/day. All models use the observed capacity (99.9th percentile of hourly output, about 190 kW), not the metadata value.

## Inverter roster

| Inverter | Status | Notes |
|---|---|---|
| inv01–inv05, inv07–inv10 | ok | Used for plant totals and peer comparison |
| inv06 | flagged | Channel never exceeds 0.13 kW: a dead or mis-scaled sensor. Excluded from plant totals |
| inv11 | dropped | Exact duplicate of inv04 (r = 0.999). Removed so inv04 is not counted twice |

Plant production for 2105 is the sum of the 9 healthy inverters. Hours where any healthy inverter is missing are left out of forecast training (`inverters_reporting < inverters_total`).

## Orientation effects between inverters
The inverters sit on differently oriented roof sections, so their normal output relative to each other changes with the season. For example, inv02 normally produces about 0.80 of its peers' specific output in July and about 1.08 in December. The anomaly detector learns each inverter's normal ratio for each calendar month (the "seasonal norm") so that these seasonal swings are not reported as faults.

## Known history (from the anomaly detector)
- **inv04: long-running underperformance from 2022-06-20 until the end of the data (2023-11-15).** It ran at about 68% of its normal output relative to its peers, an estimated **38 MWh** lost. This is the largest inverter-level loss at the site. A sudden, sustained step down like this usually points to lost strings (a blown fuse, an open DC connector or a tripped DC isolator) rather than soiling, which builds up gradually.
- **inv09: underperformance 2021-06-12 to 2021-09-27** at about 62% of normal, about **10 MWh** lost. It recovered on its own or after an unrecorded repair.
- **inv05: recurring short trips.** Dozens of single-day outages totalling about 87 days and about 7 MWh. A repeating pattern like this suggests a nuisance trip (grid voltage, insulation resistance or overtemperature) rather than a failed unit.
- **inv01: outage October–November 2020.**
- Telemetry gaps (`no_data` events) happen on several inverters. They mean the data was missing, not that the inverter stopped producing.

## Weather and forecasting notes
- The plant is coastal and humid, with frequent passing clouds, so hour-to-hour output is noisy.
- For this location the archived weather *forecasts* from Open-Meteo are identical to its observed-weather archive. The realistic forecast accuracy therefore cannot be measured separately here; the reported numbers use observed weather and are an upper bound.
- Forecast accuracy on the 2023 test year: nRMSE 11.6%, R² 0.82, daily energy error about 10%, a 24% improvement over persistence.

## Data quality caveats
- The on-site "meter" file is actually a copy of the wind-speed channel and is not used.
- The on-site irradiance sensor has an unstable time offset (it shifts between years), so the project uses Open-Meteo irradiance instead.
- The inverter "ac_output (kWh)" channel is really power in kW.
- inv07's DC voltage column contains AC voltage, so it is set to null.
