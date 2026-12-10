# Anomaly detection results

Events found across the full history of both plants. *Actionable* = outages and underperformance that point to equipment; weather shortfalls, telemetry gaps and Isolation Forest 'unusual pattern' flags are informational.

## Summary

| Plant | Event type | Count | Days | Energy lost (MWh) |
|---|---|---|---|---|
| Maui Ocean Center | no_data | 9 | 309 | — |
| Maui Ocean Center | outage | 92 | 136 | 8.5 |
| Maui Ocean Center | underperformance | 13 | 711 | 62.0 |
| Maui Ocean Center | unusual_pattern | 27 | 28 | — |
| Arbuckle Farm Solar Array | outage | 28 | 46 | 133.7 |
| Arbuckle Farm Solar Array | underperformance | 13 | 203 | 224.6 |
| Arbuckle Farm Solar Array | weather_shortfall | 7 | 66 | — |

## Largest actionable events

| Plant | Inverter | Type | Severity | Period | Performance | Lost (MWh) | Cause |
|---|---|---|---|---|---|---|---|
| Arbuckle Farm Solar Array | (plant) | outage | critical | 2022-02-19 → 2022-03-06 | 0% | 64.0 | unknown |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2025-05-10 → 2025-08-20 | 90% | 61.7 | equipment |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2018-07-23 → 2018-09-16 | 80% | 49.7 | mixed |
| Maui Ocean Center | inv04 | underperformance | serious | 2022-06-20 → 2023-11-15 | 68% | 37.9 | equipment |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2020-10-02 → 2020-11-14 | 84% | 26.9 | mixed |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2021-07-27 → 2021-09-01 | 88% | 23.1 | mixed |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2018-03-31 → 2018-04-24 | 80% | 19.4 | unknown |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2023-07-03 → 2023-07-15 | 78% | 13.6 | equipment |
| Maui Ocean Center | inv09 | underperformance | serious | 2021-06-12 → 2021-09-27 | 62% | 10.2 | equipment |
| Arbuckle Farm Solar Array | (plant) | outage | serious | 2018-04-08 → 2018-04-09 | 9% | 9.4 | equipment |
| Arbuckle Farm Solar Array | (plant) | underperformance | warning | 2018-06-09 → 2018-06-26 | 93% | 8.2 | equipment |
| Arbuckle Farm Solar Array | (plant) | outage | serious | 2019-02-22 → 2019-02-23 | 0% | 7.1 | equipment |

## Shortfalls explained by weather (not equipment)

| Plant | Period | Performance vs model | Why |
|---|---|---|---|
| Arbuckle Farm Solar Array | 2018-02-28 → 2018-03-03 | 81% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2018-11-09 → 2018-11-20 | 68% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2020-08-22 → 2020-09-18 | 83% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2024-01-14 → 2024-01-22 | 74% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2025-09-13 → 2025-09-24 | 83% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2025-11-17 → 2025-12-18 | 62% | on-site sensor measured less sunlight |
| Arbuckle Farm Solar Array | 2025-11-27 → 2025-11-29 | 17% | on-site sensor measured less sunlight |
