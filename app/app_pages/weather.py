"""Weather: the week ahead for one plant, and how much weather has historically mattered there.

New with the dashboard redesign. Built from the same per-day forecast endpoint as the Forecast
page (fetched in parallel), plus the daily history for the cloud-sensitivity view.
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

import api_client as api
import charts
import ui

pid: int = st.session_state.plant_id
plant = next(p for p in api.plants() if p["plant_id"] == pid)
today = ui.plant_today(plant)

ui.page_header(f":material/partly_cloudy_day: Weather · {plant['location']}", "The week ahead",
               lede="Seven days of forecast weather and production from the live weather forecast, and the best "
                    "window for planned maintenance.")

days = api.outlook(pid, today, 7)
if not days:
    st.error("The weather forecast service is not reachable, so there is no outlook right now.",
             icon=":material/cloud_off:")
    st.stop()

rows, hourly = [], []
for fc in days:
    d = date.fromisoformat(fc["date"])
    h = pd.DataFrame(fc["hourly"])
    light = h[h["ghi_wm2"] > 0]
    cloud = float(light["cloud_cover_pct"].mean()) if not light.empty else float(h["cloud_cover_pct"].mean())
    rows.append({"date": d, "label": "Today" if d == today else f"{d:%a %d}", "energy_kwh": fc["total_kwh"],
                 "peak_kw": fc["peak_kw"], "cloud_pct": round(cloud),
                 "max_temp_c": fc["summary"].get("max_air_temp_c", h["air_temp_c"].max()),
                 "precip_mm": fc["summary"].get("total_precip_mm", 0.0),
                 "clear_sky_pct": fc["summary"].get("clear_sky_potential_pct")})
    hourly.append(h.assign(day="Today" if d == today else f"{d:%a %d}",
                           hour=h["hour_start_local"].str[-5:]))
week = pd.DataFrame(rows)
hourly = pd.concat(hourly, ignore_index=True)

# ---------------------------------------------------------------------------- day cards
with st.container(horizontal=True, key="days", gap="small"):
    best = week["energy_kwh"].idxmax()
    for i, r in week.iterrows():
        label, icon = ui.sky(r.cloud_pct)
        cls = "day best" if i == best else "day"
        with st.container(key=f"day_{i}"):
            st.html(f'<div class="{cls}"><p>{ui.esc(r.label)}</p>'
                    f'<span class="material-symbols-rounded">{icon}</span>'
                    f'<b>{ui.energy(r.energy_kwh)}</b><small>{ui.esc(label)}</small>'
                    f'<small>{ui.temp(r.max_temp_c)} · {r.cloud_pct:.0f}% cloud</small></div>')

# ---------------------------------------------------------------------------- outlook + maintenance
left, right = st.columns([3, 2], gap="medium")
with left, st.container(border=True, key="card_outlook", height="stretch"):
    ui.card_header("Production outlook", "Forecast daily energy (bars) and daylight cloud cover (line).",
                   icon=":material/insights:")
    st.echarts_chart(charts.outlook_bars(week), height=300, key="weather_outlook",
                     alt=f"Forecast daily energy for the next {len(week)} days; the lowest day is marked")

with right, st.container(border=True, key="card_maint", height="stretch"):
    ui.card_header("Maintenance window", "Planned work costs least on the day the sun gives least.",
                   icon=":material/construction:")
    ahead = week[week["date"] > today] if (week["date"] > today).any() else week
    low = ahead.loc[ahead["energy_kwh"].idxmin()]
    avg = float(week["energy_kwh"].mean())
    price = float(ui.setting("set_price_per_kwh"))
    saving = avg - float(low.energy_kwh)
    st.html(f'<div class="recommend"><span class="material-symbols-rounded">event_available</span><div>'
            f'<small>Recommended day</small><b>{low.date:%A %d %B}</b>'
            f'<span>{ui.energy(low.energy_kwh)} forecast, {100 * (1 - low.energy_kwh / avg):.0f}% below this '
            f"week's average</span></div></div>")
    ui.stat_rows([
        ("Energy at stake (full-day shutdown)", ui.energy(low.energy_kwh)),
        ("Value at stake", ui.money(low.energy_kwh * price)),
        ("Saved vs an average day", f"{ui.energy(saving)} · {ui.money(saving * price)}"),
        ("Best production day", f"{week.loc[best, 'label']} · {ui.energy(week.loc[best, 'energy_kwh'])}"),
    ], key="maint_rows")
    st.caption(f"Valued at {ui.setting('set_currency')}{price:.2f}/kWh (change it in Settings). Forecast error "
               "grows with lead time: re-check the day before.")

# ---------------------------------------------------------------------------- hour by hour
with st.container(border=True, key="card_heat"):
    ui.card_header("Hour by hour", "Forecast AC power for each daylight hour of the week. Brighter = more power.",
                   icon=":material/grid_view:")
    light_hours = hourly.groupby("hour")["predicted_kw"].transform("max") > 0
    st.echarts_chart(charts.outlook_heatmap(hourly[light_hours]), height=max(240, 70 + 34 * len(week)),
                     key="weather_heat", alt="Forecast power for each day and daylight hour of the week")

# ---------------------------------------------------------------------------- history
with st.container(border=True, key="card_sensitivity"):
    last_day = date.fromisoformat(plant["last_day"])
    hist = api.daily(pid, last_day - timedelta(days=729), last_day)
    ui.card_header("How much do clouds cost here?",
                   "Each dot is one day of the last two years of data: daily energy against the clear-sky index "
                   "(the day's sunlight as a share of a cloudless day).", icon=":material/cloud:")
    if hist.empty or hist["clear_sky_index"].isna().all():
        st.info("No sunlight history for this plant.")
    else:
        judged = hist[hist["status"].isin(["ok", "underperforming"])] if "status" in hist else hist
        clear = judged.loc[judged["clear_sky_index"] >= 0.8, "actual_kwh"].median()
        cloudy = judged.loc[judged["clear_sky_index"] < 0.4, "actual_kwh"].median()
        chart_col, note_col = st.columns([3, 1], vertical_alignment="center")
        with chart_col:
            st.echarts_chart(charts.weather_sensitivity(hist), height=320, key="weather_scatter",
                             alt="Daily energy against clear-sky index over the last two years")
        with note_col:
            if pd.notna(clear) and pd.notna(cloudy) and clear:
                st.metric("Typical clear day", ui.energy(clear), border=True, icon=":material/sunny:")
                st.metric("Typical heavy-cloud day", ui.energy(cloudy), f"{100 * cloudy / clear - 100:.0f}%",
                          delta_description="vs a clear day", delta_color="off", border=True,
                          icon=":material/filter_drama:")
            else:
                st.caption("Not enough clear and cloudy days to compare.")

with st.expander("Daily table", icon=":material/table_rows:"):
    st.dataframe(week.drop(columns=["label"]), hide_index=True, alt="Seven-day forecast by day",
                 column_config={"date": st.column_config.DateColumn("Day", format="ddd D MMM"),
                                "energy_kwh": st.column_config.NumberColumn("Energy (kWh)", format="%,.0f"),
                                "peak_kw": st.column_config.NumberColumn("Peak (kW)", format="%,.0f"),
                                "cloud_pct": st.column_config.NumberColumn("Cloud (%)"),
                                "max_temp_c": st.column_config.NumberColumn("High (°C)", format="%.1f"),
                                "precip_mm": st.column_config.NumberColumn("Rain (mm)", format="%.1f"),
                                "clear_sky_pct": st.column_config.NumberColumn("Sun vs clear sky (%)")})
    st.download_button("Download CSV", week.to_csv(index=False), file_name=f"solarmind_outlook_{pid}_{today}.csv",
                       mime="text/csv", icon=":material/download:")
