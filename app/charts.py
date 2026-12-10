"""ECharts option builders for the dashboard (pure functions: data in, option dict out).

Series colors come from the theme (`.streamlit/config.toml`), so charts switch correctly
between light and dark mode. Exceptions, each passed in or labelled:
- status colors (inverter heatmap bands, event timeline), always paired with a text label;
- charts that show one series per small multiple take `dark` so they can pick a distinct,
  validated palette slot per chart instead of all defaulting to slot 1.
"""

from __future__ import annotations

import pandas as pd

STATUS = {"critical": "#dc3c3d", "serious": "#f18a59", "warning": "#fbb315", "info": "#9a927f"}
NORMAL = "#9dc8f7"
ABOVE = "#2370cd"
MUTED = "#9a927f"
INK = {False: "#1A160F", True: "#ECE6D8"}
RECESSIVE = {False: "#DDD5C6", True: "#343A47"}       # de-emphasised bars, solid so labels stay crisp

# The validated categorical palettes, in theme order (light / dark).
PALETTE = {
    False: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    True: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
# Amber ramp for one-hue magnitude (matches chartSequentialColors in config.toml).
SEQUENTIAL = {
    False: ["#FDF3DC", "#F8D184", "#EBA332", "#BF700E", "#7E450A"],
    True: ["#3D2A0E", "#6F4812", "#A86D14", "#DD9B2A", "#F7D17E"],
}

# Recessive axes and grid: the data carries the ink.
_GRIDLINE = {"lineStyle": {"type": "dashed", "opacity": 0.35}}
_TOOLTIP = {"borderWidth": 0, "padding": [10, 14], "extraCssText": "border-radius:12px;"}


def _value_axis(name: str | None = None, **kw) -> dict:
    return {"type": "value", "name": name, "splitLine": _GRIDLINE, "axisLabel": {"formatter": "compact"},
            "nameTextStyle": {"align": "left"}, **kw}


def _soft_area(opacity: float = 0.14) -> dict:
    return {"opacity": opacity}


def daily_energy(df: pd.DataFrame) -> dict:
    """Actual vs weather-expected daily energy, with a zoom slider."""
    data = df[["day", "actual_kwh", "expected_kwh"]].rename(
        columns={"actual_kwh": "Actual", "expected_kwh": "Expected (weather model)"})
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 14, "itemHeight": 4},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "valueFormatter": "%,.0f kWh"},
        "grid": {"left": 8, "right": 16, "top": 40, "bottom": 56, "containLabel": True},
        "dataset": {"source": data},
        "xAxis": {"type": "time", "axisTick": {"show": False}},
        "yAxis": _value_axis("kWh / day"),
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8, "borderColor": "transparent",
                                          "showDetail": False}],
        "series": [
            {"type": "line", "name": "Actual", "showSymbol": False, "lineStyle": {"width": 1.6},
             "areaStyle": _soft_area(0.16), "emphasis": {"focus": "series"},
             "encode": {"x": "day", "y": "Actual"}},
            {"type": "line", "name": "Expected (weather model)", "showSymbol": False,
             "lineStyle": {"width": 1.6, "type": "dashed"}, "encode": {"x": "day", "y": "Expected (weather model)"}},
        ],
    }


def production_calendar(df: pd.DataFrame, dark: bool) -> dict:
    """GitHub-style calendar of daily energy over (at most) the last year: one amber hue, light to dark."""
    d = df[["day", "actual_kwh"]].dropna()
    start, end = str(d["day"].min())[:10], str(d["day"].max())[:10]
    hi = float(d["actual_kwh"].quantile(0.98)) if len(d) else 1.0
    return {
        "tooltip": {**_TOOLTIP, "valueFormatter": "%,.0f kWh"},
        "visualMap": {"min": 0, "max": round(hi), "type": "continuous", "orient": "horizontal", "left": "center",
                      "bottom": 0, "itemHeight": 160, "itemWidth": 10, "text": ["More energy", "Less"],
                      "calculable": False, "inRange": {"color": SEQUENTIAL[dark]}},
        "calendar": {
            "range": [start, end], "top": 28, "left": 36, "right": 12, "bottom": 52,
            "cellSize": ["auto", 15], "splitLine": {"show": False},
            "itemStyle": {"color": "rgba(128,128,128,0.06)", "borderWidth": 2,
                          "borderColor": "#0B0E15" if dark else "#FBF8F1"},
            "dayLabel": {"firstDay": 1, "nameMap": ["S", "M", "T", "W", "T", "F", "S"], "fontSize": 10},
            "monthLabel": {"fontSize": 11}, "yearLabel": {"show": False},
        },
        "series": [{"type": "heatmap", "name": "Daily energy", "coordinateSystem": "calendar",
                    "data": [[str(r.day)[:10], round(float(r.actual_kwh))] for r in d.itertuples()],
                    "itemStyle": {"borderWidth": 2, "borderColor": "#0B0E15" if dark else "#FBF8F1",
                                  "borderRadius": 3}}],
    }


MODEL_NAMES = {
    "persistence": "Persistence (same as yesterday)",
    "climatology": "Climatology (seasonal average)",
    "linear": "Linear regression",
    "xgboost": "XGBoost · SolarMind",
}


def model_accuracy(metrics: dict, dark: bool) -> dict:
    """Daily-energy error of each forecasting method on held-out years; lower is better."""
    rows = [(MODEL_NAMES[k], metrics[k]["daily_energy_error_pct"]) for k in MODEL_NAMES if k in metrics]
    rows.sort(key=lambda r: -r[1])                                          # best at the top
    best = PALETTE[dark][3]
    return {
        "tooltip": {**_TOOLTIP, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.1f%%"},
        "grid": {"left": 8, "right": 48, "top": 8, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {"type": "category", "data": [r[0] for r in rows], "axisTick": {"show": False},
                  "axisLine": {"show": False}, "axisLabel": {"color": INK[dark]}},
        "series": [{
            "type": "bar", "name": "Daily energy error", "barWidth": 14,
            "label": {"show": True, "position": "right", "formatter": "%.1f%%", "color": INK[dark]},
            "itemStyle": {"borderRadius": [0, 4, 4, 0]},
            "data": [{"value": v, "itemStyle": {"color": best if "XGBoost" in n else RECESSIVE[dark]},
                      "label": {"fontWeight": "bold" if "XGBoost" in n else "normal"}} for n, v in rows],
        }],
    }


def performance_trend(df: pd.DataFrame, onsite: bool) -> dict:
    """7-day rolling performance vs the weather model (and vs on-site sunlight for 2107)."""
    d = df.set_index("day").sort_index()
    out = pd.DataFrame({"day": d.index,
                        "Output vs weather model": d["performance_pct"].rolling(7, min_periods=4).median().round(1)})
    series = [{"type": "line", "name": "Output vs weather model", "showSymbol": False, "lineStyle": {"width": 1.6},
               "encode": {"x": "day", "y": "Output vs weather model"},
               "markLine": {"symbol": "none", "silent": True, "lineStyle": {"type": "solid", "opacity": 0.5},
                            "data": [{"yAxis": 100, "name": "Normal"}],
                            "label": {"formatter": "Normal (100%)", "position": "insideEndTop"}}}]
    if onsite:
        out["Output vs measured sunlight"] = d["onsite_pr_pct"].rolling(7, min_periods=4).median().round(1).to_numpy()
        series.append({"type": "line", "name": "Output vs measured sunlight", "showSymbol": False,
                       "lineStyle": {"width": 1.6}, "encode": {"x": "day", "y": "Output vs measured sunlight"}})
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 14, "itemHeight": 4},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "valueFormatter": "%.0f%%"},
        "grid": {"left": 8, "right": 16, "top": 40, "bottom": 56, "containLabel": True},
        "dataset": {"source": out.reset_index(drop=True)},
        "xAxis": {"type": "time", "axisTick": {"show": False}},
        "yAxis": _value_axis("% of normal", min=0, max=130),
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8, "borderColor": "transparent",
                                          "showDetail": False}],
        "series": series,
    }


def hourly_forecast(fc_hourly: pd.DataFrame, actual: pd.DataFrame | None) -> dict:
    """Forecast hourly power, with measured power on top when the day has data."""
    d = fc_hourly[["hour", "predicted_kw"]].rename(columns={"predicted_kw": "Forecast"})
    series = [{"type": "line", "name": "Forecast", "showSymbol": False, "smooth": 0.3, "lineStyle": {"width": 2},
               "areaStyle": _soft_area(0.18), "encode": {"x": "hour", "y": "Forecast"},
               "markPoint": {"symbol": "pin", "symbolSize": 40, "data": [{"type": "max", "name": "Peak"}],
                             "label": {"formatter": "Peak", "fontSize": 9}}}]
    if actual is not None and not actual.empty:
        d = d.merge(actual.rename(columns={"actual_kw": "Measured"}), on="hour", how="left")
        series.append({"type": "line", "name": "Measured", "showSymbol": True, "symbolSize": 8, "symbol": "circle",
                       "lineStyle": {"width": 2}, "encode": {"x": "hour", "y": "Measured"}})
    d["hour"] = d["hour"].str[-5:]
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 14, "itemHeight": 4},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "valueFormatter": "%,.0f kW"},
        "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8, "containLabel": True},
        "dataset": {"source": d},
        "xAxis": {"type": "category", "boundaryGap": False, "axisTick": {"show": False}},
        "yAxis": _value_axis("kW"),
        "series": series,
    }


def hourly_condition(df: pd.DataFrame, column: str, name: str, unit: str, kind: str, slot: int,
                     dark: bool) -> dict:
    """One small multiple of an hourly weather input (sunlight, cloud cover, temperature)."""
    d = df[["hour", column]].rename(columns={column: name}).assign(hour=lambda x: x["hour"].str[-5:])
    s = {"type": kind, "name": name, "encode": {"x": "hour", "y": name}, "color": PALETTE[dark][slot]}
    if kind == "line":
        s |= {"showSymbol": False, "smooth": 0.3, "lineStyle": {"width": 2}, "areaStyle": _soft_area(0.2)}
    else:
        s |= {"barWidth": "60%", "itemStyle": {"borderRadius": [4, 4, 0, 0]}}
    return {
        "tooltip": {**_TOOLTIP, "trigger": "axis", "valueFormatter": f"%,.0f {unit.replace('%', '%%')}"},
        "grid": {"left": 4, "right": 8, "top": 12, "bottom": 4, "containLabel": True},
        "dataset": {"source": d},
        "xAxis": {"type": "category", "axisTick": {"show": False}, "boundaryGap": kind == "bar",
                  "axisLabel": {"interval": 2, "fontSize": 10}},
        "yAxis": {"type": "value", "splitNumber": 3, "splitLine": _GRIDLINE,
                  "axisLabel": {"fontSize": 10, "formatter": "compact"}},
        "series": [s],
    }


SEVERITY_ORDER = ("critical", "serious", "warning", "info")


def event_timeline(ev: pd.DataFrame) -> dict:
    """Gantt-style timeline: one row per inverter (or the whole plant), one bar per event.

    One series per severity, so the legend names each status color.
    """
    rows = sorted(ev["inverter_id"].fillna("Whole plant").unique(), key=lambda r: (r != "Whole plant", r))
    index = {r: i for i, r in enumerate(rows)}
    ms = lambda d: int(pd.Timestamp(d).timestamp() * 1000)              # noqa: E731 - lines needs numbers
    series = []
    for sev in SEVERITY_ORDER:
        part = ev[ev["severity"] == sev]
        series.append({
            "type": "lines", "coordinateSystem": "cartesian2d", "name": sev.capitalize(), "polyline": False,
            "color": STATUS[sev],
            "lineStyle": {"width": 10, "opacity": 0.9, "cap": "round", "color": STATUS[sev]},
            "emphasis": {"lineStyle": {"width": 14}},
            "data": [{
                "name": f"{r.row}: {r.event_type.replace('_', ' ')} · {r.start_date} → {r.end_date}"
                        + (f" · {r.energy_lost_mwh:,.1f} MWh lost" if pd.notna(r.energy_lost_mwh) else ""),
                "coords": [[ms(r.start_date), index[r.row]], [ms(r.end_date), index[r.row]]],
            } for r in part.assign(row=part["inverter_id"].fillna("Whole plant")).itertuples()],
        })
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 14, "itemHeight": 6},
        "tooltip": {**_TOOLTIP, "trigger": "item"},
        "grid": {"left": 8, "right": 24, "top": 36, "bottom": 48, "containLabel": True},
        # lines series do not feed the axis extent, so set it from the events (padded a month each side)
        "xAxis": {"type": "time", "splitLine": _GRIDLINE, "axisTick": {"show": False},
                  "min": ms(pd.Timestamp(ev["start_date"].min()) - pd.Timedelta(days=30)),
                  "max": ms(pd.Timestamp(ev["end_date"].max()) + pd.Timedelta(days=30))},
        "yAxis": {"type": "category", "data": rows, "inverse": True, "axisTick": {"show": False},
                  "splitLine": {"show": True, "lineStyle": {"opacity": 0.12}}},
        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 16, "bottom": 8, "borderColor": "transparent",
                                          "showDetail": False}],
        "series": series,
    }


def inverter_heatmap(df: pd.DataFrame) -> dict:
    """Month x inverter grid of median performance, banded like the alert severities."""
    d = df[["month", "inverter_id", "performance_pct", "energy_lost_kwh", "fault_days"]].copy()
    return {
        "tooltip": {**_TOOLTIP, "position": "top"},
        "grid": {"left": 8, "right": 16, "top": 8, "bottom": 96, "containLabel": True},
        "dataset": {"source": d},
        "xAxis": {"type": "category", "splitArea": {"show": False}, "axisTick": {"show": False}},
        "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "axisLine": {"show": False}},
        "dataZoom": [{"type": "slider", "height": 16, "bottom": 52, "borderColor": "transparent",
                      "showDetail": False}],
        "visualMap": {
            "type": "piecewise", "dimension": 2, "orient": "horizontal", "left": "center", "bottom": 8,
            "itemSymbol": "roundRect",
            "pieces": [
                {"lt": 50, "label": "Below 50% (critical)", "color": STATUS["critical"]},
                {"gte": 50, "lt": 70, "label": "50-70% (serious)", "color": STATUS["serious"]},
                {"gte": 70, "lt": 85, "label": "70-85% (warning)", "color": STATUS["warning"]},
                {"gte": 85, "lt": 115, "label": "85-115% (normal)", "color": NORMAL},
                {"gte": 115, "label": "Above 115%", "color": ABOVE},
            ],
        },
        "series": [{
            "type": "heatmap", "name": "Performance",
            "encode": {"x": "month", "y": "inverter_id", "value": "performance_pct",
                       "tooltip": ["performance_pct", "energy_lost_kwh", "fault_days"]},
            "itemStyle": {"borderWidth": 2, "borderColor": "rgba(128,128,128,0.08)", "borderRadius": 3},
            "emphasis": {"itemStyle": {"borderWidth": 2}},
        }],
    }


# ---------------------------------------------------------------------------- dashboard (night-shift theme)

ACTUAL = "#3B8CF0"
PREDICTED = "#F5B029"
HEALTH = {"Normal": "#22C55E", "Underperforming": "#F59E0B", "Outage": "#EF4444"}


def _vertical_fade(color: str, top: float = 0.35) -> dict:
    """ECharts linear gradient from `color` at `top` opacity to transparent."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return {"type": "linear", "x": 0, "y": 0, "x2": 0, "y2": 1,
            "colorStops": [{"offset": 0, "color": f"rgba({r},{g},{b},{top})"},
                           {"offset": 1, "color": f"rgba({r},{g},{b},0)"}]}


def actual_vs_predicted(df: pd.DataFrame, x: str, unit: str, time_axis: bool) -> dict:
    """Measured vs model, the dashboard's hero chart. `df` has columns x, Actual, Predicted.

    Actual is a glowing blue area; Predicted an amber line. The actual peak is pinned with its
    value so the chart answers "how high did it get?" without hovering.
    """
    d = df[[x, "Actual", "Predicted"]].copy()
    dense = len(d) > 60
    peak = d["Actual"].idxmax() if d["Actual"].notna().any() else None
    mark = {}
    if peak is not None:
        px, pv = d.loc[peak, x], float(d.loc[peak, "Actual"])
        mark = {"markPoint": {
            "symbol": "circle", "symbolSize": 10, "itemStyle": {"color": PREDICTED, "borderColor": "#fff",
                                                                 "borderWidth": 2},
            "label": {"show": True, "position": "top", "distance": 10, "color": "#F2F5FB", "fontWeight": 700,
                      "backgroundColor": "rgba(17,26,46,0.92)", "borderColor": "rgba(245,176,41,0.6)",
                      "borderWidth": 1, "borderRadius": 8, "padding": [6, 10],
                      "formatter": f"{pv:,.0f} {unit}"},
            "data": [{"coord": [px if not time_axis else str(px)[:10], pv], "value": pv}]}}
    line = {"type": "line", "smooth": 0.35, "showSymbol": not dense, "symbolSize": 6}
    return {
        "legend": {"top": 0, "right": 0, "icon": "circle", "itemWidth": 9, "itemHeight": 9,
                   "textStyle": {"color": "#C9D4E8"}},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "valueFormatter": f"%,.0f {unit}",
                    "backgroundColor": "rgba(14,22,40,0.96)", "textStyle": {"color": "#E6ECF7"}},
        "grid": {"left": 4, "right": 16, "top": 44, "bottom": 4, "containLabel": True},
        "dataset": {"source": d},
        "xAxis": ({"type": "time", "axisTick": {"show": False}} if time_axis else
                  {"type": "category", "boundaryGap": False, "axisTick": {"show": False},
                   "axisLabel": {"interval": 0 if len(d) <= 16 else "auto"}}),
        "yAxis": _value_axis(unit),
        "series": [
            {**line, "name": "Actual", "color": ACTUAL, "lineStyle": {"width": 2.4, "shadowBlur": 12,
                                                                       "shadowColor": "rgba(59,140,240,0.6)"},
             "areaStyle": {"color": _vertical_fade(ACTUAL, 0.38)}, "encode": {"x": x, "y": "Actual"}, **mark},
            {**line, "name": "Predicted", "color": PREDICTED, "lineStyle": {"width": 2, "type": "solid"},
             "encode": {"x": x, "y": "Predicted"}},
        ],
    }


def health_donut(counts: dict[str, int]) -> dict:
    """Share of judged days by status, with the normal share in the middle."""
    total = sum(counts.values()) or 1
    normal = 100 * counts.get("Normal", 0) / total
    return {
        "tooltip": {**_TOOLTIP, "trigger": "item", "formatter": "{b}: {c} days ({d}%)",
                    "backgroundColor": "rgba(14,22,40,0.96)", "textStyle": {"color": "#E6ECF7"}},
        "title": {"text": f"{normal:.0f}%", "subtext": "normal days", "left": "center", "top": "38%",
                  "textStyle": {"fontSize": 26, "fontWeight": 800, "color": "#F2F5FB"},
                  "subtextStyle": {"fontSize": 11, "color": "#8A97B2"}, "itemGap": 2},
        "series": [{
            "type": "pie", "name": "Days", "radius": ["68%", "84%"], "center": ["50%", "50%"],
            "avoidLabelOverlap": True, "label": {"show": False}, "padAngle": 2,
            "itemStyle": {"borderRadius": 6},
            "data": [{"name": k, "value": v, "itemStyle": {"color": HEALTH[k]}} for k, v in counts.items() if v],
        }],
    }


def outlook_bars(days: pd.DataFrame) -> dict:
    """Daily forecast energy (bars) with cloud cover (line, right axis) for the coming week."""
    d = days[["label", "energy_kwh", "cloud_pct"]].rename(
        columns={"energy_kwh": "Forecast energy", "cloud_pct": "Cloud cover"})
    low = d["Forecast energy"].idxmin()
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 12, "itemHeight": 6,
                   "textStyle": {"color": "#C9D4E8"}},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "backgroundColor": "rgba(14,22,40,0.96)",
                    "textStyle": {"color": "#E6ECF7"}},
        "grid": {"left": 4, "right": 4, "top": 40, "bottom": 4, "containLabel": True},
        "dataset": {"source": d},
        "xAxis": {"type": "category", "axisTick": {"show": False}},
        "yAxis": [_value_axis("kWh"),
                  {"type": "value", "name": "Cloud %", "min": 0, "max": 100, "splitLine": {"show": False},
                   "nameTextStyle": {"align": "right"}}],
        "series": [
            {"type": "bar", "name": "Forecast energy", "barWidth": "46%", "encode": {"x": "label", "y": "Forecast energy"},
             "tooltip": {"valueFormatter": "%,.0f kWh"},
             "itemStyle": {"borderRadius": [6, 6, 0, 0], "color": {
                 "type": "linear", "x": 0, "y": 0, "x2": 0, "y2": 1,
                 "colorStops": [{"offset": 0, "color": PREDICTED}, {"offset": 1, "color": "rgba(245,176,41,0.25)"}]}},
             "label": {"show": True, "position": "top", "formatter": "compact", "color": "#C9D4E8", "fontSize": 11},
             "markPoint": {"symbol": "pin", "symbolSize": 34, "itemStyle": {"color": ACTUAL},
                           "label": {"formatter": "Low", "fontSize": 9},
                           "data": [{"coord": [int(low), float(d.loc[low, "Forecast energy"])]}]}},
            {"type": "line", "name": "Cloud cover", "yAxisIndex": 1, "smooth": 0.3, "color": "#9C7CF4",
             "symbolSize": 7, "lineStyle": {"width": 2}, "encode": {"x": "label", "y": "Cloud cover"},
             "tooltip": {"valueFormatter": "%.0f%%"}},
        ],
    }


def outlook_heatmap(hourly: pd.DataFrame, dark: bool = True) -> dict:
    """Day x hour grid of forecast power: when in the week the plant will actually produce."""
    d = hourly[["day", "hour", "predicted_kw"]].copy()
    hours = sorted(d["hour"].unique())
    hi = float(d["predicted_kw"].max()) or 1.0
    return {
        "tooltip": {**_TOOLTIP, "position": "top", "valueFormatter": "%,.0f kW",
                    "backgroundColor": "rgba(14,22,40,0.96)", "textStyle": {"color": "#E6ECF7"}},
        "grid": {"left": 4, "right": 8, "top": 8, "bottom": 48, "containLabel": True},
        "xAxis": {"type": "category", "data": hours, "axisTick": {"show": False}, "splitArea": {"show": False}},
        "yAxis": {"type": "category", "data": list(dict.fromkeys(d["day"])), "inverse": True,
                  "axisTick": {"show": False}, "axisLine": {"show": False}},
        "visualMap": {"min": 0, "max": round(hi), "type": "continuous", "orient": "horizontal", "left": "center",
                      "bottom": 0, "itemHeight": 200, "itemWidth": 10, "text": ["More power", "None"],
                      "calculable": False, "inRange": {"color": SEQUENTIAL[dark]},
                      "textStyle": {"color": "#8A97B2"}},
        "series": [{"type": "heatmap", "name": "Forecast power",
                    "data": [[r.hour, r.day, round(float(r.predicted_kw))] for r in d.itertuples()],
                    "itemStyle": {"borderWidth": 2, "borderColor": "#0C1427", "borderRadius": 4}}],
    }


def weather_sensitivity(df: pd.DataFrame, capacity_kwh_day: float | None = None) -> dict:
    """Daily energy against the day's clear-sky index: how much clouds cost this plant."""
    d = df.dropna(subset=["clear_sky_index", "actual_kwh"])
    d = d[d["status"].isin(["ok", "underperforming"])] if "status" in d else d
    pts = [[round(float(r.clear_sky_index), 3), round(float(r.actual_kwh)), str(r.day)[:10]] for r in d.itertuples()]
    return {
        "tooltip": {**_TOOLTIP, "trigger": "item", "backgroundColor": "rgba(14,22,40,0.96)",
                    "textStyle": {"color": "#E6ECF7"}},
        "grid": {"left": 4, "right": 16, "top": 28, "bottom": 4, "containLabel": True},
        "xAxis": {"type": "value", "name": "Clear-sky index (1 = cloudless)", "nameLocation": "middle",
                  "nameGap": 26, "min": 0, "max": 1.2, "splitLine": _GRIDLINE},
        "yAxis": _value_axis("kWh / day"),
        "series": [{"type": "scatter", "name": "Day", "symbolSize": 6, "data": pts, "color": ACTUAL,
                    "itemStyle": {"opacity": 0.55},
                    "encode": {"x": 0, "y": 1, "tooltip": [2, 0, 1]}}],
    }


def shap_compact(contributions: dict[str, float]) -> dict:
    """Small-card SHAP view: bar length = size of the effect, color and sign = direction.

    All bars grow from zero to the right so names and values never collide in a narrow card;
    the two named series keep the direction in the legend and tooltip, not only in color.
    """
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]))       # biggest at the top
    names = [k for k, _ in items]
    bar = {"type": "bar", "stack": "effect", "barWidth": 12,
           "label": {"show": True, "position": "right", "color": "#C9D4E8", "fontSize": 11}}
    return {
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 12, "itemHeight": 8,
                   "textStyle": {"color": "#C9D4E8"}},
        "tooltip": {**_TOOLTIP, "trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,.0f kWh",
                    "backgroundColor": "rgba(14,22,40,0.96)", "textStyle": {"color": "#E6ECF7"}},
        "grid": {"left": 4, "right": 64, "top": 32, "bottom": 4, "containLabel": True},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {"type": "category", "data": names, "axisTick": {"show": False}, "axisLine": {"show": False},
                  "axisLabel": {"color": "#C9D4E8", "fontSize": 12}},
        "series": [
            {**bar, "name": "Raises forecast", "color": ACTUAL, "itemStyle": {"borderRadius": 4},
             "data": [round(v) if v > 0 else None for _, v in items],
             "label": {**bar["label"], "formatter": "+{c} kWh"}},
            {**bar, "name": "Lowers forecast", "color": "#F08A3C", "itemStyle": {"borderRadius": 4},
             "data": [round(-v) if v < 0 else None for _, v in items],
             "label": {**bar["label"], "formatter": "\u2212{c} kWh"}},
        ],
    }
