from datetime import date

import streamlit as st

import api_client as api
import charts
import ui

pid: int = st.session_state.plant_id
plant = next(p for p in api.plants() if p["plant_id"] == pid)

TYPES = ui.EVENT_TYPES

ui.page_header(f":material/monitor_heart: Monitor · {plant['location']}", plant["name"], ui.plant_badges(plant))

with st.container(horizontal=True, vertical_alignment="center"):
    types = st.pills("Event types", list(TYPES), format_func=TYPES.get, selection_mode="multi",
                     default=["outage", "underperformance", "weather_shortfall"], key="health_types",
                     label_visibility="collapsed")
st.caption("Equipment events (outages, underperformance) need action. Weather shortfalls, telemetry gaps "
           "and unusual patterns are informational. Empty selection = all types.")

ev = api.anomalies(pid)
if not ev.empty and types:
    ev = ev[ev["event_type"].isin(types)]

# ---------------------------------------------------------------------------- KPIs
equip = ev[ev["likely_cause"].isin(["equipment", "mixed", "unknown"]) & ev["event_type"].isin(["outage", "underperformance"])] \
    if not ev.empty else ev
weather = ev[ev["event_type"] == "weather_shortfall"] if not ev.empty else ev
KPI = {"border": True, "height": "stretch"}
with st.container(horizontal=True):
    st.metric("Events shown", f"{len(ev)}", icon=":material/list_alt:", **KPI)
    lost_mwh = float(equip["energy_lost_mwh"].sum()) if len(equip) else 0.0
    st.metric("Energy lost to equipment", f"{lost_mwh:,.1f} MWh",
              f"≈ {ui.money(lost_mwh * 1000 * float(ui.setting('set_price_per_kwh')))}", delta_color="off",
              delta_arrow="off", delta_description="at your energy value (Settings)",
              icon=":material/bolt:", **KPI,
              help="Outages and underperformance not explained by weather, over the plant's history.")
    st.metric("Critical or serious", f"{ev['severity'].isin(['critical', 'serious']).sum() if len(ev) else 0}",
              icon=":material/priority_high:", **KPI)
    st.metric("Shortfalls explained by weather", f"{len(weather)}", icon=":material/foggy:", **KPI,
              help="The on-site sensor measured less sunlight, so no crew was needed (plant 2107 only).")

# ---------------------------------------------------------------------------- timeline
if not ev.empty:
    with st.container(border=True):
        ui.card_header("Event timeline", "Each bar is one event, from first to last affected day; color and "
                       "legend give the severity. Drag or scroll to zoom.", icon=":material/view_timeline:")
        rows = ev["inverter_id"].fillna("Whole plant").nunique()
        st.echarts_chart(charts.event_timeline(ev), height=max(220, 90 + 34 * rows), key="health_timeline",
                         alt=f"Timeline of {len(ev)} detected events at {plant['name']} by equipment and severity")

# ---------------------------------------------------------------------------- events
with st.container(border=True):
    ui.card_header("Detected events", "Largest energy loss first.", icon=":material/table_view:")
    if ev.empty:
        st.info("No events match the selected types.")
    else:
        show = ui.readable_events(ev)
        st.dataframe(
            show[["inverter_id", "event_type", "severity", "start_date", "end_date", "days",
                  "mean_performance_pct", "energy_lost_mwh", "likely_cause", "description"]],
            hide_index=True, height=320, alt=f"Detected events at {plant['name']}, largest energy loss first",
            column_config={
                "inverter_id": st.column_config.TextColumn("Equipment", pinned=True),
                "event_type": "Type", "severity": "Severity",
                "start_date": st.column_config.DateColumn("From", format="D MMM YYYY"),
                "end_date": st.column_config.DateColumn("To", format="D MMM YYYY"),
                "days": st.column_config.NumberColumn("Days"),
                "mean_performance_pct": st.column_config.ProgressColumn(
                    "Performance", format="%.0f%%", min_value=0, max_value=100),
                "energy_lost_mwh": st.column_config.NumberColumn("Lost (MWh)", format="%.1f"),
                "likely_cause": "Likely cause", "description": st.column_config.TextColumn("What happened", width="large"),
            },
        )
        st.download_button("Download events CSV", ev.to_csv(index=False), file_name=f"solarmind_events_{pid}.csv",
                           mime="text/csv", icon=":material/download:")

# ---------------------------------------------------------------------------- per-plant detail
if plant["has_inverter_data"]:
    with st.container(border=True):
        ui.card_header("Inverter performance by month", icon=":material/grid_on:", caption="Median output relative to the other inverters, adjusted for each inverter's normal seasonal "
                   "pattern (100% = normal). Bands match the alert severities. inv06 (dead sensor) and inv11 "
                   "(duplicate of inv04) are excluded.")
        with st.skeleton(height=420):
            inv = api.inverter_monthly(pid)
            st.echarts_chart(charts.inverter_heatmap(inv), height=420, key="health_heatmap",
                             alt="Monthly performance per inverter; inv04 is below 70% from mid-2022 onward")
else:
    with st.container(border=True):
        ui.card_header("Is it the plant or the weather?", icon=":material/compare_arrows:", caption="7-day median. If output is low against the weather model but normal against the sunlight "
                   "measured on site, the weather model missed something (fog, smoke): not an equipment fault.")
        with st.skeleton(height=380):
            d = api.daily(pid, date.fromisoformat(plant["first_day"]), date.fromisoformat(plant["last_day"]))
            st.echarts_chart(charts.performance_trend(d, onsite=plant["has_onsite_sensor"]), height=380,
                             key="health_trend",
                             alt="Output against the weather model and against measured sunlight over time")
