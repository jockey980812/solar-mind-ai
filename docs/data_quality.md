# Data quality report

The raw NREL PVDAQ files contain several problems that would silently corrupt a model if
loaded as-is. Each one below was found by profiling the files, then confirmed and fixed
in [`src/solarmind/data/clean.py`](../src/solarmind/data/clean.py).

## Plant 2105 · Maui Ocean Center

| # | Issue | Evidence | Fix |
|---|---|---|---|
| 1 | `meter_data` is not a meter | 100% of values equal the wind-speed channel | Dropped |
| 2 | On-site irradiance has an unstable time offset | The best alignment with inverter output shifts between years (+10.5 h, −13.5 h, −10 h); correlation only 0.75–0.92 | Not used; Open-Meteo weather instead |
| 3 | `inv11` duplicates `inv04` | r = 0.999 on 80k overlapping intervals; identical statistics | `inv11` dropped |
| 4 | `inv06` is a dead/mis-scaled channel | Never exceeds 0.13 kW while peers reach 9–44 kW | Kept, flagged `status='flagged'`, excluded from plant totals |
| 5 | Power factor is corrupt | Values up to 1e41 | Column dropped |
| 6 | `inv07` DC voltage column holds AC voltage | DC = AC voltage on every row | DC voltage set to null |
| 7 | "ac_output (kWh)" is power, not energy | 5-min values up to 44 would be impossible as kWh for a ~44 kW inverter | Treated as kW |
| 8 | Metadata capacity (110 kW DC) is out of date | Inverters peak at about 190 kW combined; about 1,000 kWh/day average | Documented; models use observed capacity |
| 9 | Mixed sampling (5 and 15 min), irregular stamps | — | Resampled to 15-min means |

## Plant 2107 · Arbuckle Farm Solar Array

| # | Issue | Evidence | Fix |
|---|---|---|---|
| 1 | Timestamps are local time **with DST** | Production centroid moves +0.8 h in summer, matching solar noon (about 12:08 PST / 13:08 PDT); metadata says "actual timezone is US/Pacific" | Localised as `America/Los_Angeles`, DST gaps/overlaps dropped |
| 2 | `irradiance_15m_data_2025` is UTC | Its daily peak is at about 20:00 | Read as UTC |
| 3 | `meter_15m_data_2025` header says `utc_measured_on` but is local | Peaks at 12:00 like the other meter files | Read as local |
| 4 | Yearly files overlap (Feb–Nov 2024) | Duplicate timestamps | First value kept |
| 5 | Temperature in °F | Values 23–115 | Converted to °C |
| 6 | Spike of 1,783 kW (2018) | Inverters clip at about 707 kW | Values > 750 kW removed |

## Validation after cleaning

* Plant AC power vs Open-Meteo GHI: **r = 0.92 at zero lag** for both plants.
* 2107 on-site plane-of-array sensor vs Open-Meteo GHI: **r = 0.94–0.96 in every year**
  2017–2025. This confirms that the DST handling and the UTC file are correct.
* Both plants' mean daily profile peaks at local solar noon.
* These checks run in `tests/test_clean.py`.
