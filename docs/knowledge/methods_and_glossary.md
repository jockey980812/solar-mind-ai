# How SolarMind AI works: methods and glossary

## Data
- **Production:** NREL PVDAQ (2023 Solar Data Prize) at 15-minute resolution, for two plants: Maui Ocean Center (2105, inverter level) and Arbuckle Farm Solar Array (2107, plant meter plus on-site weather station).
- **Weather:** Open-Meteo historical reanalysis (observed weather), its archive of past weather *forecasts*, and the live forecast API for upcoming days. Radiation values are the mean over the preceding hour.
- **Storage:** a SQLite database (`data/solarmind.db`) with tables for plants, inverters, readings, production, weather, on-site weather, daily performance and anomaly events. Timestamps are stored in both UTC and plant-local time.

## Forecasting (Predictive intelligence)
- **Task:** predict hourly AC power for a whole day ahead, using only weather and solar geometry. It uses no recent production, so it works for any day the weather forecast covers.
- **Model:** XGBoost gradient-boosted trees, one model per plant. Data is split by time (train on earlier years, validate on a later year, test on the most recent years). Hyperparameters are tuned with a random search and early stopping on the validation year.
- **Features (18):** irradiance (GHI, DNI, DHI), plane-of-array irradiance (isotropic transposition onto the panel tilt), Haurwitz clear-sky GHI, clear-sky index, cloud cover, humidity, precipitation, air temperature, estimated cell temperature, wind speed, solar zenith and azimuth, angle of incidence, local hour and day of year (as sine and cosine).
- **Baselines:** persistence (same hour yesterday), climatology (average for the hour and month) and a linear PVWatts-style model. "Skill" is the % reduction in RMSE versus persistence.
- **Explanations:** TreeSHAP splits each forecast into the contribution of each weather factor group (sunlight, clouds & moisture, temperature, wind, sun position & season), in kWh.
- **Outage hours** (plant producing under 2% of capacity while POA irradiance is above 300 W/m²) are removed from training, so the model learns what a healthy plant produces.

## Anomaly detection (Operational intelligence)
### Inverter level (plant 2105): peer comparison
Every inverter at a site sees the same sky. Each inverter's specific output (power / its capacity) is compared with the median of the *other* inverters at the same time. This cancels weather, season and time of day. The daily ratio is divided by that inverter's **seasonal norm** (its normal ratio for that calendar month, the median of yearly medians, only used with 3 or more years of history, clipped to 0.7–1.3).
- **outage:** ratio below 5% while peers produce
- **underperformance:** 7-day rolling median of performance below 85% and the day itself below 90%, for at least 3 flagged days
- **no_data:** less than 50% telemetry coverage while the plant produced (3 or more days)
- **dark days** (peer yield under 1 kWh/kW) are not judged, because ratios are noisy then
- **Isolation Forest** (1% contamination) on performance, its change, inverter temperature offset change, DC voltage offset change and coverage. It flags "unusual_pattern" days that the rules missed.

### Plant level (both plants): expected vs actual
An XGBoost weather model estimates expected daily energy. It is trained **leave-one-year-out**, so each year is judged by a model that never saw it. Underperformance is judged on reasonably clear days (clear-sky index 0.6 or higher). For plant 2107 the on-site POA sensor is then used to assign a **likely cause**: weather, equipment, mixed or unknown.

### Evaluation
Synthetic faults were injected into healthy data, with 40 trials per scenario:
- Trips and losses of 25% or more were detected 100% of the time. Trips were caught on the same day; sustained losses within about 3 days.
- Losses of about 15% were detected about 57–65% of the time.
- Losses under 10% were rarely detected.
- False alarm rate: about 0.12 events per inverter-year (inverter level) and about 1.6 per year (plant level).

## Glossary
- **AC / DC power:** panels produce DC; inverters convert it to grid AC. Plant output in this project is AC.
- **kW vs kWh:** kW is power (a rate); kWh is energy (power × time). 1 hour at 100 kW = 100 kWh.
- **Capacity factor:** energy produced / (capacity × hours). For solar it is typically 15–25%.
- **Specific yield:** energy per kW of capacity (kWh/kW). It lets plants or inverters of different sizes be compared.
- **Performance (%) in this project:** actual / expected × 100. 100% = normal.
- **Performance ratio (PR):** energy produced relative to what the measured sunlight should produce. It isolates equipment losses from weather.
- **GHI:** global horizontal irradiance, all sunlight on a flat surface (W/m²).
- **DNI:** direct normal irradiance, the direct beam from the sun.
- **DHI:** diffuse horizontal irradiance, scattered skylight.
- **POA:** plane-of-array irradiance, the sunlight reaching the tilted panel surface.
- **Clear-sky index:** measured GHI / clear-sky GHI. 1 = cloudless; 0.3 = heavily overcast.
- **Clipping:** when DC power exceeds the inverter's AC rating, output is capped at that rating.
- **Soiling:** dust, pollen or bird droppings on modules that reduce output.
- **Persistence forecast:** "tomorrow will be like today". A standard, hard-to-beat baseline.
- **nRMSE:** RMSE divided by plant capacity, so plants of different sizes can be compared.
- **SHAP:** a method that splits a model's prediction into contributions from each input feature.
