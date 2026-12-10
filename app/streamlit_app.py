"""SolarMind AI dashboard (entrypoint).

    uvicorn solarmind.api.main:app          # the API, in one terminal
    streamlit run app/streamlit_app.py      # the dashboard, in another

Set SOLARMIND_API_URL if the API is not on http://127.0.0.1:8000.

This file is the shell every page shares: the sidebar navigation, and a top bar with an
"ask anything" box (it hands the question to the assistant page), the plant switcher, the
plant's live weather, and an alerts bell.
"""

import streamlit as st

import api_client as api
import ui

st.set_page_config(page_title="SolarMind AI", page_icon=str(ui.ASSETS / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()
st.logo(str(ui.ASSETS / "logo_dark.svg"), size="large", icon_image=str(ui.ASSETS / "icon.svg"))

ASSISTANT = "app_pages/assistant.py"

page = st.navigation(
    [
        st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
        st.Page("app_pages/forecast.py", title="Forecast", icon=":material/wb_sunny:"),
        st.Page("app_pages/health.py", title="Monitor", icon=":material/monitor_heart:"),
        st.Page("app_pages/weather.py", title="Weather", icon=":material/partly_cloudy_day:"),
        st.Page(ASSISTANT, title="AI Assistant", icon=":material/auto_awesome:"),
        st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
    position="sidebar",
)

with st.sidebar:
    st.html('<p class="brand-tagline">Smarter solar. Greener future.</p>')
    st.space("stretch")
    st.html('<div class="sidebar-art"><span class="leaf">🌱</span><b>Clean energy</b>'
            "<span>for a better tomorrow</span></div>")

try:
    plants = {p["plant_id"]: p for p in api.plants()}
except api.ApiError as e:
    st.error(e.message, title="The SolarMind API is not reachable", icon=":material/cloud_off:")
    st.stop()


# Short names keep shareable URLs readable: ?plant=Maui
SHORT_NAMES = {"Arbuckle": 2107, "Maui": 2105}


def _ask_from_search() -> None:
    q = (st.session_state.get("search") or "").strip()
    if q:
        st.session_state.pending_question = q
    st.session_state.search = ""


# ---------------------------------------------------------------------------- top bar
with st.container(key="topbar", horizontal=True, vertical_alignment="center", gap="small"):
    st.text_input("Ask SolarMind", key="search", placeholder="Search for insights… e.g. why was output low last week?",
                  icon=":material/search:", label_visibility="collapsed", on_change=_ask_from_search,
                  width=460)
    st.space("stretch")
    choice = st.segmented_control(
        "Plant", options=list(SHORT_NAMES), default="Arbuckle", required=True, key="plant",
        bind="query-params", label_visibility="collapsed",
    )
    weather_slot = st.container(key="weather_chip", width="content")
    alerts = api.alerts()
    with st.popover(f"{len(alerts)}" if alerts else "", icon=":material/notifications:", key="alerts",
                    help="Equipment events active in the last 30 days of each plant's data"):
        st.markdown("**Needs attention**")
        if not alerts:
            st.success("No active equipment events.", icon=":material/check_circle:")
        for a in alerts[:6]:
            where = a["inverter_id"] or "Whole plant"
            lost = f" · {a['energy_lost_mwh']:,.1f} MWh lost" if a.get("energy_lost_mwh") else ""
            st.markdown(f"{ui.SEVERITY.get(a['severity'], a['severity'])} · **{a['plant']}** · {where}  \n"
                        f":gray[{ui.event_type_label(a['event_type'])} since {a['start_date']}{lost}]")
        st.page_link("app_pages/health.py", label="Open the monitor", icon=":material/arrow_forward:")

st.session_state.plant_id = SHORT_NAMES[choice]
plant = plants[st.session_state.plant_id]

if st.session_state.get("pending_question") and page.url_path != "assistant":
    st.switch_page(ASSISTANT)

try:
    page.run()
finally:
    # Filled last: the live weather call can take a few seconds the first time, and it should
    # never hold up the page underneath.
    with weather_slot:
        try:
            today = api.forecast(plant["plant_id"], ui.plant_today(plant))
        except api.ApiError:
            st.html('<div class="wx"><span class="material-symbols-rounded">cloud_off</span>'
                    '<div><b>–</b><small>Weather offline</small></div></div>')
        else:
            h = ui.plant_hour(plant)
            hours = today["hourly"]
            now = hours[min(h, len(hours) - 1)]
            label, icon = ui.sky(now.get("cloud_cover_pct"), night=now.get("ghi_wm2", 0) < 5)
            st.html(f'<div class="wx" title="{ui.esc(label)} now at {ui.esc(plant["location"])}">'
                    f'<span class="wx-icon material-symbols-rounded">{icon}</span>'
                    f'<div><b>{ui.temp(now.get("air_temp_c"))}</b>'
                    f'<small>{ui.esc(plant["location"])}</small></div></div>')
