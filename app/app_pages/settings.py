"""Settings: display units and the factors behind the carbon and value estimates, plus service status.

Values live in the session (persist_state="session"), so they hold across pages until the tab closes.
"""

import streamlit as st

import api_client as api
import ui

ui.page_header(":material/settings: Settings", "Settings",
               lede="Units and the assumptions behind the carbon and value estimates. They apply to every page "
                    "for this browser session.")

left, right = st.columns(2, gap="medium")
with left, st.container(border=True, key="card_units", height="stretch"):
    ui.card_header("Display", icon=":material/tune:")
    st.segmented_control("Temperature unit", ["°F", "°C"], default=ui.DEFAULTS["set_temp_unit"], required=True,
                         key="set_temp_unit", persist_state="session")
    st.text_input("Currency symbol", value=ui.DEFAULTS["set_currency"], max_chars=3, key="set_currency",
                  persist_state="session")

with right, st.container(border=True, key="card_factors", height="stretch"):
    ui.card_header("Estimates", icon=":material/calculate:")
    st.number_input("Grid emission factor (kg CO₂ per kWh)", min_value=0.0, max_value=1.5, step=0.01,
                    value=ui.DEFAULTS["set_emission_kg_per_kwh"], key="set_emission_kg_per_kwh",
                    persist_state="session",
                    help="CO₂ the grid would have emitted for each kWh the plant produced. The default is roughly "
                         "the U.S. average (EPA eGRID). Use your grid region's value for reporting.")
    st.number_input("Energy value (per kWh)", min_value=0.0, max_value=2.0, step=0.01,
                    value=ui.DEFAULTS["set_price_per_kwh"], key="set_price_per_kwh", persist_state="session",
                    help="Your tariff or PPA price. Used to value lost energy and maintenance windows.")

with st.container(border=True, key="card_service"):
    ui.card_header("Service", icon=":material/dns:")
    try:
        h = api.health()
    except api.ApiError as e:
        st.error(e.message, icon=":material/cloud_off:")
    else:
        creds = h.get("assistant_credentials", "unknown")
        ui.stat_rows([("API", api.API_URL), ("Status", str(h.get("status", "unknown")).upper()),
                      ("Assistant credentials", "Not configured" if creds == "none" else creds)], key="service_rows")
    if st.button("Refresh data", icon=":material/refresh:",
                 help="Clear the dashboard's cached API responses and load everything again."):
        st.cache_data.clear()
        st.toast("Cached data cleared.", icon=":material/check:")
