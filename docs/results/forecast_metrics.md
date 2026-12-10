# Forecasting results

Hourly day-ahead forecasts on held-out **test years**, normal-operation daylight hours.
Skill = RMSE improvement over persistence (higher is better).

*Observed weather* = reanalysis of what actually happened (an upper bound).
*Archived forecasts* = what weather models predicted at the time: the realistic number
for an operational forecast (short-range, so slightly optimistic for 24 h ahead).

## Maui Ocean Center (2105)
Test years 2023–2023 · 3,516 hours · capacity 190 kW

| Model | MAE (kW) | RMSE (kW) | nRMSE | R² | Daily energy error | Skill |
|---|---|---|---|---|---|---|
| Persistence | 18.45 | 28.74 | 15.13% | 0.694 | 13.62% | +0.0% |
| Climatology | 15.52 | 24.59 | 12.95% | 0.7759 | 12.84% | +14.4% |
| Linear | 18.6 | 25.43 | 13.39% | 0.7603 | 14.33% | +11.5% |
| **XGBoost** (observed weather) | 14.4 | 21.97 | 11.57% | 0.8211 | 10.32% | +23.6% |
| XGBoost (observed weather, incl. outage hours) | 14.4 | 21.97 | 11.57% | 0.8211 | 10.32% | — |

> Note: Archived forecasts are identical to the observed-weather archive at this location, so a forecast-weather evaluation is not possible here.

## Arbuckle Farm Solar Array (2107)
Test years 2024–2025 · 8,088 hours · capacity 706 kW

| Model | MAE (kW) | RMSE (kW) | nRMSE | R² | Daily energy error | Skill |
|---|---|---|---|---|---|---|
| Persistence | 81.24 | 141.61 | 20.06% | 0.5799 | 21.21% | +0.0% |
| Climatology | 90.55 | 128.24 | 18.17% | 0.6555 | 24.47% | +9.4% |
| Linear | 60.3 | 87.9 | 12.45% | 0.8382 | 13.82% | +37.9% |
| **XGBoost** (observed weather) | 55.77 | 81.15 | 11.5% | 0.8621 | 13.35% | +42.7% |
| **XGBoost** (archived weather *forecasts*) | 55.98 | 84.08 | 11.91% | 0.8519 | 12.98% | +40.6% |
| XGBoost (observed weather, incl. outage hours) | 53.21 | 82.09 | 11.63% | 0.8687 | 13.79% | — |
