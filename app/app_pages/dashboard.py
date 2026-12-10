"""Dashboard: the command center. One screen answers "how are we doing, what's coming, what needs
attention, and why?" Each card links through to the page that goes deeper."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

import api_client as api
import charts
import ui

pid: int = st.session_state.plant_id
plant = next(p for p in api.plants() if p["plant_id"] == pid)
dark = True
s = api.summary(pid)
last_day = date.fromisoformat(s["last_day"])
today = ui.plant_today(plant)
tomorrow = today + timedelta(days=1)
month = api.daily(pid, last_day - timedelta(days=29), last_day)
avg_day_kwh = s["energy_kwh"] / max(1, len(s["daily_energy_kwh"]))

ui.hero_banner(plant, "app_pages/forecast.py", "Explore insights")


def _try(fn, *args):
    try:
        return fn(*args)
    except api.ApiError:
        return None


fc_tomorrow = _try(api.forecast, pid, tomorrow)

# ---------------------------------------------------------------------------- KPI cards
energy_delta = (100 * (s["energy_kwh"] / s["energy_prev_kwh"] - 1)) if s.get("energy_prev_kwh") else None
perf = s.get("median_performance_pct")
co2 = ui.co2_tonnes(s["energy_kwh"])
KPI = {"border": True, "height": "stretch"}
with st.container(horizontal=True, key="kpis", gap="medium"):
    with st.container(key="kpi_blue"):
        st.metric("Energy, last 30 days", ui.energy(s["energy_kwh"]),
                  f"{energy_delta:+.1f}%" if energy_delta is not None else None,
                  delta_description="vs previous 30 days", icon=":material/bolt:", **KPI,
                  chart_data=s["daily_energy_kwh"], chart_type="area",
                  help=f"Measured AC energy to {last_day:%d %b %Y}. The public dataset is historical, so "
                       "“last 30 days” means the last 30 days of data.")
    with st.container(key="kpi_green"):
        if fc_tomorrow:
            vs = 100 * (fc_tomorrow["total_kwh"] / avg_day_kwh - 1) if avg_day_kwh else None
            daylight = [h["predicted_kw"] for h in fc_tomorrow["hourly"] if h["predicted_kw"] > 0]
            st.metric("Forecast, tomorrow", ui.energy(fc_tomorrow["total_kwh"]),
                      f"{vs:+.1f}%" if vs is not None else None, delta_description="vs 30-day daily average",
                      icon=":material/event_upcoming:", **KPI, chart_data=daylight, chart_type="area",
                      help=f"{tomorrow:%A %d %B}, from the live weather forecast. Typical error ±10-13%.")
        else:
            st.metric("Forecast, tomorrow", "–", icon=":material/event_upcoming:", **KPI,
                      help="The weather forecast service is not reachable.")
    with st.container(key="kpi_teal"):
        cumulative = pd.Series(s["daily_energy_kwh"]).cumsum().map(ui.co2_tonnes).tolist()
        st.metric("Carbon avoided", f"{co2:,.1f} t CO₂",
                  f"{energy_delta:+.1f}%" if energy_delta is not None else None,
                  delta_description="vs previous 30 days", icon=":material/eco:", **KPI,
                  chart_data=cumulative, chart_type="area",
                  help=f"Energy × grid emission factor ({ui.setting('set_emission_kg_per_kwh'):.2f} kg CO₂/kWh, "
                       "change it in Settings).")
    with st.container(key="kpi_violet"):
        st.metric("Output vs model", f"{perf:.1f}%" if perf is not None else "–",
                  f"{perf - 100:+.1f} pts" if perf is not None else None, delta_description="vs normal (100%)",
                  icon=":material/speed:", **KPI,
                  chart_data=month["performance_pct"].fillna(0).tolist() if not month.empty else None,
                  chart_type="area",
                  help="Median daily output as a % of what the weather model expected. Low values can be "
                       "weather the model missed (fog, smoke): see Monitor for causes.")

# ---------------------------------------------------------------------------- row 2
left, mid, right = st.columns([5, 3, 3], gap="medium")

SPANS = {"1D": 1, "7D": 7, "30D": 30, "1Y": 365}
with left, st.container(border=True, key="card_forecast", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.card_header("Actual vs predicted", icon=":material/show_chart:")
        span = st.segmented_control("Span", list(SPANS), default="1D", required=True, key="dash_span",
                                    label_visibility="collapsed")
    with st.skeleton(height=300):
        if span == "1D":
            fc = _try(api.forecast, pid, last_day)
            act = api.hourly(pid, last_day)
            if fc is None or act.empty:
                st.info("No hourly data for the latest day.")
                d = None
            else:
                d = (pd.DataFrame(fc["hourly"]).rename(columns={"hour_start_local": "hour",
                                                                  "predicted_kw": "Predicted"})
                     .merge(act.rename(columns={"actual_kw": "Actual"}), on="hour", how="left"))
                d = d[(d["Predicted"] > 0) | (d["Actual"].fillna(0) > 0)].assign(hour=lambda x: x["hour"].str[-5:])
                st.echarts_chart(charts.actual_vs_predicted(d, "hour", "kW", time_axis=False), height=300,
                                 key="dash_trend", alt=f"Hourly measured vs forecast power on {last_day:%d %B %Y}")
                st.caption(f"Hourly power on **{last_day:%A %d %B %Y}**, the latest day of data. Predicted = the "
                           f"XGBoost model run on that day's archived weather.")
        else:
            n = SPANS[span]
            d = api.daily(pid, last_day - timedelta(days=n - 1), last_day)
            d = d.rename(columns={"actual_kwh": "Actual", "expected_kwh": "Predicted"})
            st.echarts_chart(charts.actual_vs_predicted(d, "day", "kWh", time_axis=True), height=300,
                             key="dash_trend", alt=f"Daily measured vs expected energy, last {n} days")
            act_sum, pred_sum = d["Actual"].sum(), d["Predicted"].sum()
            gap = 100 * (act_sum / pred_sum - 1) if pred_sum else 0
            st.caption(f"Daily energy, last {n} days of data: **{ui.energy(act_sum)}** measured vs "
                       f"**{ui.energy(pred_sum)}** expected from the weather (**{gap:+.0f}%**).")

with mid, st.container(border=True, key="card_monitor", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.card_header("Plant monitor", icon=":material/verified_user:")
        st.page_link("app_pages/health.py", label="View all", icon=":material/arrow_forward:",
                     icon_position="right")
    by = s.get("days_by_status") or {}
    counts = {"Normal": by.get("ok", 0), "Underperforming": by.get("underperforming", 0),
              "Outage": by.get("outage", 0)}
    judged = sum(counts.values())
    if judged:
        st.echarts_chart(charts.health_donut(counts), height=190, key="dash_health",
                         alt=f"{counts['Normal']} of {judged} judged days normal in the last 30 days")
        ui.stat_rows([(k, f"{100 * v / judged:.1f}%") for k, v in counts.items()], key="health_legend")
        not_judged = 30 - judged
        if not_judged > 0:
            st.caption(f"{not_judged} of the last 30 days were too dark or had no data to judge.")
    else:
        st.info("No judged days in the last 30 days of data.")
    mine = [a for a in api.alerts() if a["plant_id"] == pid]
    if mine:
        top = mine[0]
        lost = f"{top['energy_lost_mwh']:,.1f} MWh lost" if top.get("energy_lost_mwh") else "energy loss unknown"
        st.html(f'<div class="attention"><span class="material-symbols-rounded">warning</span><div>'
                f'<b>{len(mine)} equipment event{"s need" if len(mine) != 1 else " needs"} attention</b>'
                f'<small>{ui.esc(top["inverter_id"] or "Whole plant")}: '
                f'{ui.esc(ui.event_type_label(top["event_type"]).lower())}, {ui.esc(lost)}</small></div></div>')
    else:
        st.html('<div class="attention ok"><span class="material-symbols-rounded">check_circle</span><div>'
                "<b>All systems normal</b><small>No active equipment events</small></div></div>")

ASK = {
    ":material/help: Explain the latest day": "Explain how the plant performed on its latest day of data, "
                                             "and whether anything looked wrong.",
    ":material/swap_horiz: Check other sites": "Compare both plants over their last 30 days of data. Which "
                                              "one needs attention?",
    ":material/wb_sunny: Predict tomorrow": "What's the production forecast for tomorrow, and why?",
}


def _ask_chip() -> None:
    q = ASK.get(st.session_state.get("dash_chips"))
    if q:   # suggestions are about the plant on screen (except the comparison)
        st.session_state.pending_question = q if "both plants" in q else f"For {plant['name']}: {q}"


def _ask_typed() -> None:
    if q := (st.session_state.get("dash_ask") or "").strip():
        st.session_state.pending_question = q


with right, st.container(border=True, key="card_ai", height="stretch"):
    online = api.health().get("assistant_credentials") != "none"
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.card_header("AI Assistant", icon=":material/auto_awesome:")
        st.badge("Online" if online else "Needs sign-in", icon=":material/circle:", color="green" if online else "gray")
    msgs = st.session_state.get("chat", {}).get("messages", [])
    last_q = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), None)
    last_a = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant" and not m.get("error")), None)
    if last_q and last_a:
        short = last_a if len(last_a) < 260 else last_a[:257].rsplit(" ", 1)[0] + "…"
        st.html(f'<div class="bubble user">{ui.esc(last_q)}</div><div class="bubble bot">{ui.esc(short)}</div>')
        st.page_link("app_pages/assistant.py", label="Continue the conversation", icon=":material/forum:")
    else:
        st.html('<div class="bubble bot">Hi! I can query the plant database, run forecasts, explain them, and '
                "look up equipment events. What would you like to know?</div>")
    st.pills("Suggestions", list(ASK), key="dash_chips", label_visibility="collapsed", on_change=_ask_chip)
    st.chat_input("Ask anything about solar data…", key="dash_ask", on_submit=_ask_typed)

# ---------------------------------------------------------------------------- row 3
wcol, scol, icol = st.columns([3, 4, 3], gap="medium")

with wcol, st.container(border=True, key="card_weather", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.card_header("Weather impact", icon=":material/partly_cloudy_day:")
        st.page_link("app_pages/weather.py", label="Outlook", icon=":material/arrow_forward:",
                     icon_position="right")
    fc_today = _try(api.forecast, pid, today)
    if fc_today is None:
        st.info("Live weather is not available right now.")
    else:
        hours = fc_today["hourly"]
        now = hours[min(ui.plant_hour(plant), len(hours) - 1)]
        label, icon = ui.sky(now.get("cloud_cover_pct"), night=now.get("ghi_wm2", 0) < 5)
        summ = fc_today["summary"]
        st.html(f'<div class="wx-now"><span class="material-symbols-rounded">{icon}</span>'
                f'<div><b>{ui.temp(now.get("air_temp_c"))}</b><span>{ui.esc(label)}</span>'
                f'<small>{ui.esc(plant["location"])} · now</small></div></div>')
        ui.stat_rows([
            ("Sunlight now", f"{now.get('ghi_wm2', 0):,.0f} W/m²"),
            ("Cloud cover now", f"{now.get('cloud_cover_pct', 0):.0f}%"),
            ("Today's high", ui.temp(summ.get("max_air_temp_c"))),
            ("Rain today", f"{summ.get('total_precip_mm', 0):.1f} mm"),
            ("Sunlight vs clear sky", f"{summ.get('clear_sky_potential_pct', 0):.0f}%"),
        ], key="weather_rows")
        st.caption(f"Today's forecast: **{ui.energy(fc_today['total_kwh'])}**.")

with scol, st.container(border=True, key="card_shap", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.card_header("SHAP explainability", icon=":material/bar_chart:")
        st.page_link("app_pages/forecast.py", label="Details", icon=":material/arrow_forward:",
                     icon_position="right")
    ex = _try(api.explain, pid, tomorrow)
    if not ex:
        st.info("The forecast explanation is not available right now.")
    else:
        # Short names fit the narrow card: "Sunlight (irradiance)" -> "Sunlight".
        contrib = {k.split(" (")[0].split(" & season")[0]: v for k, v in ex["contributions_kwh"].items()}
        top, val = max(contrib.items(), key=lambda kv: abs(kv[1]))
        chart_col, note_col = st.columns([3, 2], vertical_alignment="center")
        with chart_col:
            st.echarts_chart(charts.shap_compact(contrib), height=220, key="dash_shap",
                             alt=f"Weather factor contributions to tomorrow's forecast; the biggest is {top}")
        with note_col:
            st.html(f'<div class="insight"><span class="material-symbols-rounded">lightbulb</span>'
                    f'<b>{ui.esc(top)}</b> moves tomorrow\'s forecast the most: '
                    f'<b>{val:+,.0f} kWh</b> against a typical day of {ex["baseline_kwh"]:,.0f} kWh.</div>')

with icol, st.container(key="card_impact", height="stretch"):
    hist = api.daily(pid, date.fromisoformat(plant["first_day"]), last_day)
    life_kwh = float(hist["actual_kwh"].sum()) if not hist.empty else 0.0
    life_co2 = ui.co2_tonnes(life_kwh)
    homes = life_kwh / 10_800              # EIA: an average U.S. home uses about 10,800 kWh a year
    trees = life_co2 / 0.060               # EPA: one tree seedling grown 10 years stores about 0.060 t CO2
    st.html(f'<div class="impact"><p class="impact-eyebrow">Lifetime impact · since {plant["first_day"][:4]}</p>'
            f'<h3>Powering a<br>sustainable tomorrow</h3>'
            f'<div class="impact-stats"><div><b>{ui.energy(life_kwh)}</b><span>clean energy</span></div>'
            f'<div><b>{life_co2:,.0f} t</b><span>CO₂ avoided</span></div>'
            f'<div><b>{homes:,.0f}</b><span>home-years powered</span></div>'
            f'<div><b>{trees:,.0f}</b><span>tree-decades of CO₂</span></div></div></div>')

# ---------------------------------------------------------------------------- row 4: history
cal, acc = st.columns([3, 2], gap="medium")
with cal, st.container(border=True, key="card_calendar", height="stretch"):
    ui.card_header("The year in sunlight", "Each square is one day's energy over the last 12 months. "
                   "Pale runs are cloudy spells or outages.", icon=":material/calendar_view_month:")
    year = api.daily(pid, last_day - timedelta(days=364), last_day)
    if not year.empty:
        st.echarts_chart(charts.production_calendar(year, dark), height=230, key="dash_calendar",
                         alt=f"Calendar of daily energy at {plant['name']} over the last 12 months")

with acc, st.container(border=True, key="card_accuracy", height="stretch"):
    metrics = plant.get("forecast_test_metrics") or {}
    xgb = metrics.get("xgboost", {})
    ui.card_header("Forecast accuracy", "Daily energy error on held-out years, lower is better.",
                   icon=":material/target:")
    if xgb:
        st.echarts_chart(charts.model_accuracy(metrics, dark), height=170, key="dash_models",
                         alt=f"Forecast error by method; XGBoost is lowest at {xgb['daily_energy_error_pct']:.1f}%")
        st.caption(f"XGBoost is **{xgb['skill_vs_persistence_pct']:.0f}% better** than assuming tomorrow repeats "
                   f"today, with R² {xgb['r2']:.2f} on hourly power.")
