"""Shared presentation pieces: global styling, the hero banner, card headers, unit formatting,
user settings, and readable event labels.

Layout is native Streamlit. The look (card surfaces, glows, hero and sidebar art) comes from
`app/styles.css`, injected once per run by `inject_css()`. Styled blocks are keyed containers
(`st.container(key="card_…")`), so the CSS targets stable `.st-key-…` classes, not internals.
"""

from __future__ import annotations

import base64
import html
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
ASSETS = APP_DIR / "assets"

EVENT_TYPES = {
    "outage": ":material/power_off: Outage",
    "underperformance": ":material/trending_down: Underperformance",
    "weather_shortfall": ":material/foggy: Weather shortfall",
    "no_data": ":material/signal_disconnected: Telemetry gap",
    "unusual_pattern": ":material/query_stats: Unusual pattern",
}
ACTIONABLE = ("outage", "underperformance")
# Severity always carries its word, never color alone.
SEVERITY = {"critical": "🔴 Critical", "serious": "🟠 Serious", "warning": "🟡 Warning", "info": "⚪ Info"}
CAUSE = {"equipment": "Equipment", "weather": "Weather", "mixed": "Mixed", "unknown": "Unknown",
         "telemetry": "Telemetry"}

# ---------------------------------------------------------------------------- settings

# Defaults for the Settings page. The emission factor is roughly the U.S. grid average
# (EPA eGRID, ~0.37 kg CO2 per kWh); operators should set their own grid region's value.
DEFAULTS = {
    "set_temp_unit": "°F",
    "set_emission_kg_per_kwh": 0.37,
    "set_price_per_kwh": 0.12,
    "set_currency": "$",
}


def setting(key: str):
    """A user setting (from the Settings page), falling back to its default."""
    return st.session_state.get(key, DEFAULTS[key])


def temp(c: float | None) -> str:
    if c is None or pd.isna(c):
        return "–"
    if setting("set_temp_unit") == "°F":
        return f"{c * 9 / 5 + 32:.0f}°F"
    return f"{c:.0f}°C"


def energy(kwh: float | None, digits: int = 1) -> str:
    """kWh below 10 MWh, MWh above: '842 kWh', '34.9 MWh', '1.2 GWh'."""
    if kwh is None or pd.isna(kwh):
        return "–"
    if abs(kwh) >= 1e6:
        return f"{kwh / 1e6:,.{digits}f} GWh"
    if abs(kwh) >= 1e4:
        return f"{kwh / 1e3:,.{digits}f} MWh"
    return f"{kwh:,.0f} kWh"


def power(kw: float | None) -> str:
    if kw is None or pd.isna(kw):
        return "–"
    return f"{kw / 1e3:,.2f} MW" if abs(kw) >= 1e3 else f"{kw:,.0f} kW"


def co2_tonnes(kwh: float) -> float:
    return kwh * float(setting("set_emission_kg_per_kwh")) / 1000


def money(amount: float) -> str:
    cur = setting("set_currency")
    if abs(amount) >= 1e6:
        return f"{cur}{amount / 1e6:,.2f}M"
    if abs(amount) >= 1e4:
        return f"{cur}{amount / 1e3:,.1f}k"
    return f"{cur}{amount:,.0f}"


def plant_today(plant: dict) -> date:
    """Today in the plant's own timezone (the forecast day boundary)."""
    return datetime.now(ZoneInfo(plant.get("timezone") or "UTC")).date()


def plant_hour(plant: dict) -> int:
    return datetime.now(ZoneInfo(plant.get("timezone") or "UTC")).hour


SKY = [  # (max cloud cover %, label, material icon)
    (20, "Sunny", "sunny"),
    (50, "Partly cloudy", "partly_cloudy_day"),
    (85, "Mostly cloudy", "cloud"),
    (101, "Overcast", "filter_drama"),
]


def sky(cloud_pct: float | None, night: bool = False) -> tuple[str, str]:
    """(label, material icon name) for a cloud cover percentage."""
    if cloud_pct is None or pd.isna(cloud_pct):
        return "Unknown", "help"
    for limit, label, icon in SKY:
        if cloud_pct < limit:
            if night and icon in ("sunny", "partly_cloudy_day"):
                return ("Clear" if icon == "sunny" else label), ("bedtime" if icon == "sunny" else "nights_stay")
            return label, icon
    return "Overcast", "filter_drama"


# ---------------------------------------------------------------------------- styling

def _data_uri(name: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


@st.cache_resource
def _css(mtime: float = 0.0) -> str:
    """The stylesheet with its art inlined; `mtime` busts the cache when styles.css is edited."""
    css = (APP_DIR / "styles.css").read_text(encoding="utf-8")
    for token, asset in (("HERO_ART", "hero.svg"), ("SIDEBAR_ART", "sidebar_art.svg"), ("IMPACT_ART", "impact.svg")):
        css = css.replace(f"var(--{token})", f'url("{_data_uri(asset)}")')
    return f"<style>{css}</style>"


def inject_css() -> None:
    st.html(_css((APP_DIR / "styles.css").stat().st_mtime))


def esc(text: object) -> str:
    return html.escape(str(text))


# ---------------------------------------------------------------------------- headers

def event_type_label(t: str) -> str:
    return EVENT_TYPES.get(t, t).split(": ", 1)[-1]


def readable_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Event rows with words instead of codes: 'Whole plant', 'Underperformance', '🟠 Serious'."""
    return ev.assign(
        inverter_id=ev["inverter_id"].fillna("Whole plant"),
        event_type=ev["event_type"].map(event_type_label),
        severity=ev["severity"].map(lambda s: SEVERITY.get(s, s)),
        likely_cause=ev["likely_cause"].map(lambda c: CAUSE.get(c, c)),
    )


def plant_badges(plant: dict) -> str:
    first, last = date.fromisoformat(plant["first_day"]), date.fromisoformat(plant["last_day"])
    badges = [
        f":orange-badge[:material/bolt: {plant['capacity_kw_dc']:,.0f} kW DC]",
        f":blue-badge[:material/electrical_services: {plant['inverter_count']} inverters]",
    ]
    if plant.get("has_inverter_data"):
        badges.append(":violet-badge[:material/developer_board: Inverter-level telemetry]")
    if plant.get("has_onsite_sensor"):
        badges.append(":green-badge[:material/sensors: On-site sunlight sensor]")
    badges.append(f":gray-badge[:material/calendar_month: {first:%b %Y} – {last:%b %Y}]")
    skill = (plant.get("forecast_test_metrics") or {}).get("xgboost", {}).get("skill_vs_persistence_pct")
    if skill is not None:
        badges.append(f":yellow-badge[:material/insights: Forecast skill +{skill:.0f}% vs persistence]")
    return " ".join(badges)


def hero_banner(plant: dict, link_page: str, link_label: str) -> None:
    """The dashboard's illustrated banner: product name, promise, plant badges and one call to action."""
    with st.container(key="hero", gap="small"):
        st.html(
            '<div class="hero-copy">'
            '<h1 class="hero-title">SolarMind <span>AI</span></h1>'
            '<p class="hero-lede">Intelligent solar energy forecasting,<br>'
            'anomaly detection &amp; AI analytics</p>'
            f'<p class="hero-plant">{esc(plant["name"])} · {esc(plant["location"])}</p>'
            "</div>"
        )
        with st.container(key="hero_cta", horizontal=True, gap="small"):
            st.page_link(link_page, label=link_label, icon=":material/arrow_forward:", icon_position="right")


def page_header(eyebrow: str, title: str, badges: str | None = None, lede: str | None = None) -> None:
    """Header for the inner pages: small eyebrow line, large title, badges, one-line lede."""
    with st.container(key="page_head", gap="xsmall"):
        st.caption(eyebrow)
        st.title(title, anchor=False)
        if badges:
            st.markdown(badges)
        if lede:
            st.caption(lede)


# Kept for callers that still use the old name.
hero = page_header


def card_header(title: str, caption: str | None = None, icon: str | None = None) -> None:
    """Card title with an optional muted explanation underneath."""
    with st.container(gap="xsmall"):
        st.subheader(title, icon=icon, anchor=False)
        if caption:
            st.caption(caption)


def stat_rows(rows: list[tuple[str, str]], key: str) -> None:
    """A compact two-column label/value list (weather card, farm monitor legend)."""
    body = "".join(f'<div class="stat-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in rows)
    st.html(f'<div class="stat-rows" id="{esc(key)}">{body}</div>')
