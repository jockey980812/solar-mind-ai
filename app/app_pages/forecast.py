from datetime import date, timedelta

import pandas as pd
import streamlit as st

import api_client as api
import charts
import ui

pid: int = st.session_state.plant_id
plant = next(p for p in api.plants() if p["plant_id"] == pid)
tomorrow = ui.plant_today(plant) + timedelta(days=1)
dark = True

ui.page_header(f":material/wb_sunny: Production forecast · {plant['location']}", plant["name"], ui.plant_badges(plant))

with st.container(horizontal=True, vertical_alignment="bottom"):
    day = st.date_input("Day", value=tomorrow, min_value=date(2017, 11, 1),
                        max_value=date.today() + timedelta(days=14), key="forecast_day", width=180,
                        help="Up to 14 days ahead uses the live weather forecast; past days use archived weather.")
    st.caption("Pick a past day with measured data (Arbuckle to Dec 2025, Maui to Nov 2023) to compare "
               "the forecast with what the plant actually produced.")

try:
    fc = api.forecast(pid, day)
except api.ApiError as e:
    st.error(e.message, title="No forecast for this day", icon=":material/error:")
    st.stop()

hourly = pd.DataFrame(fc["hourly"]).rename(columns={"hour_start_local": "hour"})
actual = api.hourly(pid, day) if day < date.today() else None
has_actual = actual is not None and len(actual) >= 20
measured_kwh = float(actual["actual_kw"].sum()) if has_actual else None
summ = fc["summary"]

# ---------------------------------------------------------------------------- KPIs
source = "live weather forecast" if fc["weather_source"] == "forecast" else "archived weather"
daylight = hourly[hourly["predicted_kw"] > 0]
KPI = {"border": True, "height": "stretch"}
with st.container(horizontal=True):
    st.metric("Forecast energy", f"{fc['total_kwh']:,.0f} kWh", f"{day:%a %d %b}", delta_color="off",
              delta_arrow="off", delta_description=f"from the {source}", icon=":material/solar_power:", **KPI,
              chart_data=daylight["predicted_kw"].tolist(), chart_type="area",
              help="Typical error on held-out years: about ±10-13% of daily energy.")
    if has_actual:
        err = 100 * (fc["total_kwh"] - measured_kwh) / measured_kwh if measured_kwh else 0
        st.metric("Measured energy", f"{measured_kwh:,.0f} kWh", f"{err:+.0f}%",
                  delta_description="forecast vs measured", delta_color="off", icon=":material/fact_check:", **KPI)
    st.metric("Peak power", f"{fc['peak_kw']:,.0f} kW", f"around {fc['peak_hour']}", delta_color="off",
              delta_arrow="off", icon=":material/electric_bolt:", **KPI, help="Local time.")
    st.metric("Cloud cover", f"{summ['mean_cloud_cover_pct']:.0f}%", icon=":material/cloud:", **KPI,
              chart_data=daylight["cloud_cover_pct"].tolist(), chart_type="bar",
              help="Mean over daylight hours. The bars show each hour.")
    st.metric("Sunlight vs clear sky", f"{summ['clear_sky_potential_pct']:.0f}%", icon=":material/wb_sunny:",
              **KPI, chart_data=daylight["ghi_wm2"].tolist(), chart_type="area", help="Forecast sunlight as a % of a cloudless day at this date.")

# ---------------------------------------------------------------------------- charts
left, right = st.columns([3, 2])
with left, st.container(border=True):
    ui.card_header("Hourly production", "Forecast AC power per hour, local time, with measured output on top "
                   "when the day has data." if day < date.today() else "Forecast AC power per hour, local time.",
                   icon=":material/schedule:")
    if has_actual:
        lo, hi = daylight["hour"].min(), daylight["hour"].max()
        actual_day = actual[(actual["hour"] >= lo) & (actual["hour"] <= hi)]
    else:
        actual_day = None
    st.echarts_chart(charts.hourly_forecast(daylight, actual_day), height=360, key="forecast_hourly",
                     alt=f"Hourly forecast for {day:%d %B}, peaking near {fc['peak_kw']:,.0f} kW "
                         f"around {fc['peak_hour']}")

with right, st.container(border=True):
    ui.card_header("Why this forecast?", icon=":material/psychology:")
    try:
        ex = api.explain(pid, day)
    except api.ApiError as e:
        st.warning(e.message)
    else:
        st.caption(f"Starting from a typical day of {ex['baseline_kwh']:,.0f} kWh for these daylight hours, "
                   "each weather factor raises or lowers the forecast (SHAP values).")
        top, val = next(iter(ex["contributions_kwh"].items()))
        st.echarts_chart(charts.shap_compact(ex["contributions_kwh"]), height=300, key="forecast_shap",
                         alt=f"Weather factor contributions; the biggest is {top.lower()} at {val:+,.0f} kWh")

# ---------------------------------------------------------------------------- conditions
with st.container(border=True):
    ui.card_header("Hourly conditions", "The weather inputs the model saw, hour by hour.",
                   icon=":material/partly_cloudy_day:")
    cols = st.columns(3)
    for col, (column, name, unit, kind, slot) in zip(cols, [
        ("ghi_wm2", "Sunlight", "W/m²", "line", 3),
        ("cloud_cover_pct", "Cloud cover", "%", "bar", 0),
        ("air_temp_c", "Air temperature", "°C", "line", 1),
    ]):
        with col:
            st.markdown(f"**{name}** :gray[({unit})]")
            st.echarts_chart(charts.hourly_condition(daylight, column, name, unit, kind, slot, dark), height=170,
                             key=f"forecast_{column}", alt=f"Hourly {name.lower()} on {day:%d %B}")

with st.expander("Hourly table", icon=":material/table_rows:"):
    st.download_button("Download CSV", daylight.to_csv(index=False), file_name=f"solarmind_forecast_{pid}_{day}.csv",
                       mime="text/csv", icon=":material/download:")
    st.dataframe(daylight, hide_index=True, alt="Hourly forecast and weather inputs",
                 column_config={"hour": "Hour", "predicted_kw": st.column_config.NumberColumn("Forecast (kW)"),
                                "ghi_wm2": st.column_config.NumberColumn("Sunlight (W/m²)"),
                                "cloud_cover_pct": st.column_config.NumberColumn("Cloud cover (%)"),
                                "air_temp_c": st.column_config.NumberColumn("Air temp (°C)")})
