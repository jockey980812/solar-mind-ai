# ☀️ SolarMind AI

**An AI platform for solar farm operators: it forecasts production, detects underperforming
equipment, and answers questions about the data in plain English.**

Built on real operating data from two U.S. solar plants (NREL PVDAQ), with weather from the
Open-Meteo archive.

> 🚧 Work in progress: Phases 1–3 (data foundation, forecasting, anomaly detection) are complete.

## The business problem

A renewable energy company running several solar farms needs to:

1. Predict tomorrow's electricity production
2. Know when solar panels or inverters are underperforming
3. Understand how weather affects production
4. Analyse large volumes of energy data
5. Ask questions about production in ordinary English

## Capabilities

| Capability | Solves | Approach | Status |
|---|---|---|---|
| **Predictive intelligence** | 1, 3 | XGBoost day-ahead forecast and SHAP explanations | ✅ Phase 2 |
| **Operational intelligence** | 2 | Peer comparison, expected vs actual with root cause, Isolation Forest | ✅ Phase 3 |
| **Analytics dashboard** | 3, 4 | FastAPI service and Streamlit dashboard | ✅ Phase 5 |
| **Generative AI assistant** | 4, 5 | Claude with SQL tools and RAG over plant documentation | ✅ Phase 4 |

## Data

| Plant | PVDAQ id | Location | Size | Data | Period |
|---|---|---|---|---|---|
| Maui Ocean Center | 2105 | Maui, HI | ~190 kW AC | 10 inverters, 15-min | 2019–2023 |
| Arbuckle Farm Solar Array | 2107 | Arbuckle, CA | 893 kW DC | plant meter and on-site sensors, 15-min | 2017–2025 |

**2.4 million rows** in SQLite, including 1.1 million inverter readings.

The raw files needed significant cleaning: mixed timezones and DST, a mislabelled meter
channel, a duplicated inverter, a dead sensor, corrupt power-factor values and out-of-date
capacity metadata. All of it is documented in **[docs/data_quality.md](docs/data_quality.md)**.

## Early findings ([notebook](notebooks/01_eda.ipynb))

**Inverter inv04 at Maui has run at about 69% of its peers since July 2022**, a persistent
fault found by comparing each inverter with the others on the same day:

![Inverter health](docs/figures/inverter_health.png)

**Weather drives production.** Irradiance explains most of the variation (r ≈ 0.86–0.92).
Heavy cloud cuts daily output to 45–60% of a clear day. Arbuckle is capped at about 707 kW
by inverter clipping.

![Power vs irradiance](docs/figures/power_vs_irradiance.png)

## Forecasting results ([notebook](notebooks/02_forecasting.ipynb) · [full metrics](docs/results/forecast_metrics.md))

Hourly day-ahead forecasts on **held-out test years**, scored by RMSE improvement over persistence
("tomorrow = today"):

| Plant | Climatology | Linear (PVWatts-style) | **XGBoost** | XGBoost + *archived real forecasts* |
|---|---|---|---|---|
| Arbuckle, CA (2024–25) | +9% | +38% | **+43%** | **+41%** |
| Maui, HI (2023) | +14% | +12% | **+24%** | n/a¹ |

Arbuckle: nRMSE 11.9% of capacity, R² 0.85, daily-energy error 13% when run on real
archived weather forecasts. ¹Open-Meteo serves identical data from both archives at Maui.

**What drives production? (SHAP)** Sunlight on the panel accounts for 74% of the model's
decisions, sun position and season for 17%, and temperature and clouds about 4% each. The
model learned a temperature effect of **−0.29% per °C**, which matches the physical coefficient
of silicon panels, while naive correlation analysis gave −1.15%/°C.

![SHAP dependence](docs/figures/shap_dependence.png)

**The forecast also finds faults.** Maui produced about 7% less than forecast all through 2023,
which is exactly the share lost to the failing inverter inv04.

```bash
python -m solarmind.forecasting.train          # tune, evaluate and save models (~1 min)
python -m solarmind.forecasting.predict 2107   # tomorrow's forecast from live weather + SHAP drivers
```

## Anomaly detection ([notebook](notebooks/03_anomaly_detection.ipynb) · [event report](docs/results/anomaly_report.md) · [evaluation](docs/results/anomaly_evaluation.md))

Three layers, each answering a different question:

| Detector | Level | Method |
|---|---|---|
| **Peer comparison** | inverter | Specific output vs the median of the other inverters (same sky, so weather cancels out), adjusted for each inverter's seasonal norm (roof orientation) |
| **Expected vs actual** | plant | Leave-one-year-out XGBoost expected output, judged on clear days. **Root cause** from the on-site irradiance sensor: equipment or atmosphere? |
| **Isolation Forest** | inverter-day | Multivariate outliers in output, temperature and DC voltage vs peers |

**What it found**
* **inv04 (Maui)** ran at 68% from 20 June 2022 onward, with **38 MWh lost** over 17 months. **inv09**
  ran at 62% from June to September 2021 (10 MWh), then recovered.
* **inv05** trips to zero and stays off about every three weeks: 87 days, 7 MWh. That's likely an
  auto-restart setting.
* **Arbuckle:** a 16-day full outage in 2022 (64 MWh), and an **equipment** loss in May–August 2025
  (62 MWh).
* **Not every shortfall is a fault.** Arbuckle's late-2025 drop to about 50% of the weather model was
  **valley fog**: output was normal for the sunlight measured on site. The 2020 wildfire smoke
  was reclassified the same way. That avoids sending a crew out for nothing.

![Root cause 2025](docs/figures/anomaly_cause_2025.png)

**Measured with synthetic faults** (40 injections per scenario into healthy periods): trips and
losses of 25% or more are detected **100% of the time**, same day for trips and in 3 days for sustained
losses. About 15% losses are caught about 60% of the time. False alarms are about 0.1 per inverter-year.

```bash
python -m solarmind.anomaly.run        # run detectors, store events in SQLite (~20 s)
python -m solarmind.anomaly.evaluate   # synthetic-fault evaluation
```

## AI assistant (Claude)

Ask in plain English and get an answer grounded in the plant data (illustrative exchange):

```
you › Which inverter at Maui has lost the most energy, and what should we check?
  · get_anomaly_events: {"plant_id": 2105, "event_type": "underperformance"}
  · search_knowledge: inverter sudden drop underperformance lost strings
solarmind › inv04 has run at about 68% of its normal output since 20 June 2022, about 38 MWh lost ...
```

The assistant is an **agent loop on the Claude Messages API** (`claude-opus-5-5`). Claude decides which
tools to call, the app runs them locally, and Claude writes the answer from the results:

| Tool | What it does |
|---|---|
| `run_sql` | Text-to-SQL. Claude writes SQLite against the live schema (column comments included) |
| `search_knowledge` | **RAG** over plant fact sheets, an O&M playbook, a methods glossary and the generated reports |
| `forecast_production` | Hourly forecast for any plant and day, from the Phase 2 XGBoost model |
| `explain_forecast` | Contribution of each weather factor to that forecast, in kWh (TreeSHAP) |
| `get_anomaly_events` | Phase 3 events, filtered by plant, inverter, type, cause, severity or date |

**Design decisions**
* **Safe by construction, not by prompt.** SQL runs on a read-only connection. An SQLite authorizer
  allows only reads, and there is one statement per call, a row cap and a timeout. Even a model that
  tried to `DROP TABLE` could not. The anomaly tool uses parameterised queries.
* **Strict tool schemas plus local validation.** Tool inputs stream as they are generated
  (`eager_input_streaming`) and are validated with `jsonschema` before anything runs. A turn cut off by
  `max_tokens` or a refusal never runs tools.
* **Grounded and cited.** The system prompt requires every number to come from a tool, and answers
  must separate weather from equipment. Doc answers cite their source file.
* **Lexical RAG on purpose.** The corpus is small and full of exact terms (`inv04`, *tule fog*,
  *clipping*), so section-level TF-IDF with light stemming is fast, offline and reliable. Embeddings
  would only change one class.
* **Cost and resilience.** Prompt caching covers the system prompt and conversation between calls of
  the loop. Adaptive thinking runs with `effort` set to medium. Responses stream. There is a capped
  number of tool rounds, with a final no-tools round so there is always an answer. A server-side
  refusal fallback (`fallbacks="default"`) re-serves a declined request on Anthropic's recommended
  fallback model.
* **Tested offline.** The agent loop is unit-tested against a scripted fake client (tool rounds,
  refusal rollback, truncated inputs, round cap, fallback echo rules). An [evaluation
  script](src/solarmind/assistant/evaluate.py) grades real answers against facts computed from the
  database.

```bash
ant auth login                          # or put ANTHROPIC_API_KEY in .env
python -m solarmind.assistant           # interactive chat
python -m solarmind.assistant "What's tomorrow's forecast for Arbuckle?"
python -m solarmind.assistant.evaluate  # 8-question evaluation (calls the API)
```

## API and dashboard

A **FastAPI** service exposes everything over HTTP, and a **Streamlit** dashboard is built only on that
API. It never touches the database or the models directly, so it sees exactly what any other client
would.

| Endpoint | Returns |
|---|---|
| `GET /plants`, `/plants/{id}/summary` | Plants, coverage and last-30-day KPIs |
| `GET /plants/{id}/daily`, `/hourly` | Measured vs weather-expected energy; hourly power for a day |
| `GET /plants/{id}/inverters/monthly` | Inverter performance by month (Maui) |
| `GET /forecast/{id}`, `/forecast/{id}/explain` | Hourly forecast for any day; per-factor SHAP breakdown |
| `GET /anomalies` | Detected events, filtered by plant, type, cause, severity or date |
| `POST /ask`, `POST /ask/stream` | The Claude assistant, as one JSON answer or a stream of NDJSON events |

Interactive docs are at `http://127.0.0.1:8000/docs`. The API is **read-only over the data**: every
query uses the same guarded read-only connection as the assistant's SQL tool. Assistant conversations
are server-side sessions with an idle timeout, an LRU cap and one question at a time per session.

**Dashboard pages** (dark "night shift" theme, sidebar navigation)
* **Dashboard:** the command center. Last-30-day KPIs (energy, tomorrow's forecast, carbon avoided, output vs
  model), actual vs predicted for the latest day or the last 7/30/365 days, a plant-health donut with the
  top active alert, an assistant card, live weather, tomorrow's SHAP drivers, lifetime impact, a year
  calendar and forecast accuracy by method.
* **Forecast:** an hourly forecast for any day up to two weeks ahead, *why* it's high or low (SHAP), and
  the measured output on past days. CSV export.
* **Monitor:** events with likely cause, energy lost and its value, an inverter × month heatmap banded by
  severity (Maui), and output vs model vs measured sunlight to separate faults from fog (Arbuckle). CSV export.
* **Weather:** a 7-day production outlook, the cheapest day for planned maintenance, an hour-by-hour heat
  strip, and how much clouds have historically cost the plant.
* **AI Assistant:** chat with streamed answers. Each tool call (SQL, document search, forecast)
  appears as a step you can expand.
* **Settings:** °F/°C, grid emission factor, energy value and currency (per browser session), plus API status.

On every page, the top bar has an "ask anything" box that hands the question to the assistant, the plant
switcher, the plant's live weather, and an alerts bell listing active equipment events.

The charts use the project's colorblind-safe palette. Status bands always carry text labels, and every
chart and table has an accessible name.

```bash
uvicorn solarmind.api.main:app            # API on :8000
streamlit run app/streamlit_app.py        # dashboard on :8501
```

**Deploy with Docker:** `docker compose up --build` runs both services from one slim image. It
mounts `data/` and `models/` read-only, reads the Claude key from `.env`, and starts the dashboard
once the API's health check passes.

### Windows desktop app

SolarMind also runs as a Windows application. Double-click **SolarMind AI** in the Start menu or on the
Desktop. The launcher (`src/solarmind/desktop.py`):

1. starts the API and the dashboard in the background, with no console windows, on free local ports;
2. opens SolarMind in its own window (Microsoft Edge in app mode, built into Windows 11), with a
   splash screen until the dashboard is ready;
3. stops both servers when the window is closed. Logs go to `%LOCALAPPDATA%\SolarMind\logs`.

```powershell
pip install -e .                                              # creates .venv\Scripts\SolarMind.exe
powershell -ExecutionPolicy Bypass -File install_windows_app.ps1           # Start menu + Desktop shortcuts
powershell -ExecutionPolicy Bypass -File install_windows_app.ps1 -Uninstall
```

## Architecture

```
NREL PVDAQ (S3) ─┐
                 ├─► clean / align ─► SQLite ─┬─► XGBoost forecast ──┐
Open-Meteo API ──┘                            ├─► anomaly detection ─┼─► FastAPI ─► Streamlit
                                              └─► LLM agent (SQL + RAG) ┘
```

## Tech stack

Python · Pandas · NumPy · SQL (SQLite) · Matplotlib · Seaborn · Scikit-learn · XGBoost ·
SHAP · PyTorch (optional) · FastAPI · Claude API · RAG · Streamlit

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .

python -m solarmind.data.download   # ~230 MB from NREL PVDAQ
python -m solarmind.data.build      # clean, fetch weather, build data/solarmind.db (~1 min)
pytest

python -m solarmind.forecasting.train   # train forecast models (Phase 2)
python -m solarmind.anomaly.run         # detect anomalies (Phase 3)
uvicorn solarmind.api.main:app          # API (Phase 5)
streamlit run app/streamlit_app.py      # dashboard (Phase 5)
```

## Project structure

```
src/solarmind/
├── config.py          # paths, plant definitions
├── viz.py             # shared, colorblind-safe chart style
└── data/
    ├── download.py    # PVDAQ downloader
    ├── clean.py       # cleaning and timezone alignment
    ├── weather.py     # Open-Meteo archive client
    ├── database.py    # SQLite schema and helpers
    └── build.py       # end-to-end pipeline
└── forecasting/
    ├── features.py    # solar geometry, plane-of-array irradiance, clear-sky index
    ├── dataset.py     # hourly modelling table, time-based splits
    ├── train.py       # baselines, XGBoost tuning, evaluation, report
    └── predict.py     # forecast any day (live or archived weather) + SHAP drivers
└── anomaly/
    ├── inverter.py    # peer comparison, seasonal norm, Isolation Forest
    ├── plant.py       # expected vs actual (leave-one-year-out), on-site root cause
    ├── events.py      # event segmentation and severity
    ├── run.py         # pipeline -> SQLite tables + report
    └── evaluate.py    # synthetic fault injection
└── assistant/
    ├── agent.py       # Claude agent loop: streaming, tools, caching, refusal fallback
    ├── tools.py       # tool schemas + validated implementations
    ├── sql.py         # read-only SQL guard, live schema for the prompt
    ├── knowledge.py   # RAG retrieval over docs/ (section chunks, TF-IDF)
    ├── evaluate.py    # graded question set
    └── __main__.py    # terminal chat
└── api/
    ├── main.py        # FastAPI app: endpoints, validation, error mapping
    ├── queries.py     # read-only, parameterised data access
    └── chat.py        # assistant sessions, NDJSON streaming
app/
├── streamlit_app.py   # dashboard entrypoint and navigation
├── api_client.py      # HTTP client with caching
├── charts.py          # ECharts option builders
└── app_pages/         # overview, forecast, health, assistant
Dockerfile, docker-compose.yml   # deployment
notebooks/01_eda.ipynb                # exploratory analysis
notebooks/02_forecasting.ipynb        # forecasting results and SHAP
notebooks/03_anomaly_detection.ipynb  # detectors, root cause, evaluation
docs/                  # data quality report, results, figures
docs/knowledge/        # plant fact sheets, O&M playbook, glossary (RAG corpus)
tests/                 # unit and data-validation tests
```

## Roadmap

- [x] **Phase 1:** data pipeline, SQLite, EDA, data-quality report
- [x] **Phase 2:** day-ahead forecasting (baselines → XGBoost → SHAP), evaluated on archived real forecasts
- [ ] *Optional:* PyTorch LSTM comparison
- [x] **Phase 3:** anomaly detection: peer comparison, expected vs actual with root cause, Isolation Forest, synthetic evaluation
- [x] **Phase 4:** Claude assistant: text-to-SQL tools, forecasts and anomalies as tools, RAG over plant documentation
- [x] **Phase 5:** FastAPI service, Streamlit dashboard, Docker deployment

## Data sources

* NREL PVDAQ, 2023 Solar Data Prize datasets, via the
  [AWS Open Data Registry](https://registry.opendata.aws/nrel-pds-photovoltaic-data-lake/)
* [Open-Meteo](https://open-meteo.com/) historical weather archive (CC BY 4.0)
