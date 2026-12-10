"""Inverter-level detection for plant 2105 by peer comparison and Isolation Forest.

Every inverter at a plant sees the same sky. So instead of modelling the weather, compare
each inverter's *specific output* (power / its own capacity) with the median of its peers
at the same moment. Weather, season and time of day cancel out; equipment problems don't.

Daily table, one row per (inverter, day):
  ratio_vs_peers  sum(own specific power) / sum(peer-median specific power), over the
                  intervals where the inverter reported while the plant was producing
  seasonal_norm   that inverter's normal ratio for the calendar month (median over all
                  years). Roof sections face different ways, so e.g. inv02 normally runs at
                  0.80 of its peers in July and 1.08 in December. A multi-year median is not
                  moved by one faulty year, so persistent faults stay visible.
  performance     ratio_vs_peers / seasonal_norm: 1.0 = normal for this inverter and month
  coverage        share of the plant's productive intervals the inverter reported
  peer_yield_kwh_per_kw  how sunny the day was (peer specific yield)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from solarmind.anomaly.events import Event, outage_severity, performance_severity, segment
from solarmind.data.database import query

PLANT_ID = 2105
PRODUCTIVE_SPECIFIC = 0.05    # plant is "producing" when peer median > 5% of capacity
MIN_PEERS = 4
MIN_COVERAGE = 0.5            # below this, the day is a telemetry gap, not a production fault
DARK_DAY_YIELD = 1.0          # kWh/kW; very dark days give noisy ratios and are not judged
OUTAGE_RATIO = 0.05
UNDER_RATIO = 0.85            # trailing 7-day median below this -> underperformance
DAY_RATIO = 0.90              # ...and that day itself must be below this
ROLL_DAYS = 7
MIN_SEASONAL_YEARS = 3        # years of history needed before a seasonal baseline is trusted
IF_CONTAMINATION = 0.01
IF_FEATURES = ["performance", "performance_change", "temp_offset_change", "dcv_offset_change", "coverage"]


def load_wide() -> dict[str, pd.DataFrame]:
    """15-min wide matrices (time x inverter) for healthy inverters."""
    df = query(
        """SELECT r.timestamp_local, r.inverter_id, r.ac_power_kw, r.inverter_temp_c, r.dc_voltage_v
           FROM inverter_readings r JOIN inverters i USING (plant_id, inverter_id)
           WHERE r.plant_id = ? AND i.status = 'ok'""",
        (PLANT_ID,),
    )
    df["t"] = pd.to_datetime(df["timestamp_local"])
    wide = {col: df.pivot_table(index="t", columns="inverter_id", values=col)
            for col in ("ac_power_kw", "inverter_temp_c", "dc_voltage_v")}
    power = wide["ac_power_kw"]
    return {k: v.reindex(index=power.index, columns=power.columns) for k, v in wide.items()}


def _median_of_others(frame: pd.DataFrame) -> pd.DataFrame:
    """For each column, the row-wise median of all *other* columns (leave-one-out)."""
    return pd.DataFrame({c: frame.drop(columns=c).median(axis=1) for c in frame.columns})


def daily_table(wide: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    wide = wide or load_wide()
    power = wide["ac_power_kw"]
    cap = power.quantile(0.99)
    spec = power / cap
    peers = _median_of_others(spec)
    n_peers = spec.notna().sum(axis=1)

    plant_med = spec.median(axis=1)
    productive = (plant_med > PRODUCTIVE_SPECIFIC) & (n_peers >= MIN_PEERS)
    day = spec.index.normalize()

    rows = []
    temp_off = wide["inverter_temp_c"] - _median_of_others(wide["inverter_temp_c"])
    dcv = wide["dc_voltage_v"].where(wide["dc_voltage_v"] > 50)
    dcv_off = dcv / _median_of_others(dcv) - 1
    peer_yield = (plant_med.where(productive).groupby(day).sum() * 0.25).rename("peer_yield_kwh_per_kw")
    productive_count = productive.groupby(day).sum()

    for inv in spec.columns:
        rep = spec[inv].notna() & productive
        g = pd.DataFrame({
            "num": spec[inv].where(rep),
            "den": peers[inv].where(rep),
            "kwh": (power[inv] * 0.25).where(rep),
            "rep": rep,
            "temp_off": temp_off[inv].where(rep),
            "dcv_off": dcv_off[inv].where(rep),
        }).groupby(day).agg(num=("num", "sum"), den=("den", "sum"), actual_kwh=("kwh", "sum"),
                            reported=("rep", "sum"), temp_offset_c=("temp_off", "mean"),
                            dcv_offset=("dcv_off", "mean"))
        g["inverter_id"] = inv
        g["capacity_kw"] = cap[inv]
        rows.append(g)

    d = pd.concat(rows).reset_index(names="day")
    d = d.join(productive_count.rename("productive_intervals"), on="day").join(peer_yield, on="day")
    d = d[d["productive_intervals"] > 0]
    d["coverage"] = d["reported"] / d["productive_intervals"]
    d["ratio_vs_peers"] = (d["num"] / d["den"]).where(d["den"] > 0)
    d["expected_kwh"] = d["den"] * d["capacity_kw"] * 0.25
    d["energy_lost_kwh"] = (d["expected_kwh"] - d["actual_kwh"]).clip(lower=0)
    return d.drop(columns=["num", "den"]).sort_values(["inverter_id", "day"]).reset_index(drop=True)


def classify(d: pd.DataFrame) -> pd.DataFrame:
    """Add per-day status from the rules: no_data | dark | outage | underperforming | ok."""
    d = d.copy()
    d["status"] = "ok"
    d.loc[d["coverage"] < MIN_COVERAGE, "status"] = "no_data"
    judged = d["status"] == "ok"
    d.loc[judged & (d["peer_yield_kwh_per_kw"] < DARK_DAY_YIELD), "status"] = "dark"
    judged = d["status"] == "ok"
    d.loc[judged & (d["ratio_vs_peers"] < OUTAGE_RATIO), "status"] = "outage"

    # Seasonal baseline: each inverter's normal ratio for the calendar month, as the median of
    # yearly medians. Only trusted with >= 3 years behind it (so a fault filling one year's month
    # can't become "normal"), and kept within a physically plausible range.
    ok = d["status"] == "ok"
    dt = pd.to_datetime(d["day"])
    month = dt.dt.month
    yearly = d[ok].groupby([d["inverter_id"], month, dt.dt.year]).ratio_vs_peers.median()
    by_month = yearly.groupby(level=[0, 1])
    norm = by_month.median().where(by_month.size() >= MIN_SEASONAL_YEARS).clip(0.7, 1.3)
    keys = pd.MultiIndex.from_arrays([d["inverter_id"], month])
    d["seasonal_norm"] = keys.map(norm).astype(float)
    d["seasonal_norm"] = d["seasonal_norm"].fillna(1.0)
    d["performance"] = d["ratio_vs_peers"] / d["seasonal_norm"]
    d["expected_kwh"] = d["expected_kwh"] * d["seasonal_norm"]
    d["energy_lost_kwh"] = (d["expected_kwh"] - d["actual_kwh"]).clip(lower=0)

    # Trailing rolling median over judged (non-outage) days only: robust to single bad days.
    d["perf_roll7"] = np.nan
    for inv, idx in d[ok].groupby("inverter_id").groups.items():
        d.loc[idx, "perf_roll7"] = d.loc[idx, "performance"].rolling(ROLL_DAYS, min_periods=4).median()
    under = ok & (d["perf_roll7"] < UNDER_RATIO) & (d["performance"] < DAY_RATIO)
    d.loc[under, "status"] = "underperforming"
    return d


def add_isolation_forest(d: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Multivariate 'is anything unusual?' score on judged days.

    Features are deviations from each inverter's *own* recent normal, so a big inverter
    that always runs hotter than a small one is not anomalous for that reason alone.
    """
    d = d.copy()
    d["performance_change"] = np.nan
    d["temp_offset_change"] = np.nan
    d["dcv_offset_change"] = np.nan
    judged = d["status"].isin(["ok", "underperforming", "outage"])
    for inv, idx in d[judged].groupby("inverter_id").groups.items():
        g = d.loc[idx]
        for col, out in (("performance", "performance_change"), ("temp_offset_c", "temp_offset_change"),
                         ("dcv_offset", "dcv_offset_change")):
            base = g[col].shift(1).rolling(30, min_periods=10).median()
            d.loc[idx, out] = g[col] - base

    X = d.loc[judged, IF_FEATURES].dropna()
    model = IsolationForest(n_estimators=300, contamination=IF_CONTAMINATION, random_state=seed)
    model.fit(X)
    d["if_score"] = np.nan
    d.loc[X.index, "if_score"] = -model.score_samples(X)          # higher = more unusual
    d["if_flag"] = False
    d.loc[X.index, "if_flag"] = model.predict(X) == -1

    # Which feature made the day unusual? (largest robust z-score)
    z = (X - X.median()) / (X.quantile(0.75) - X.quantile(0.25)).replace(0, np.nan)
    d["if_driver"] = None
    d.loc[X.index, "if_driver"] = z.abs().idxmax(axis=1)
    return d


DRIVER_TEXT = {
    "performance": "output relative to peers",
    "performance_change": "a sudden change in output relative to peers",
    "temp_offset_change": "inverter temperature relative to peers",
    "dcv_offset_change": "DC input voltage relative to peers",
    "coverage": "incomplete telemetry",
}


def detect_events(d: pd.DataFrame) -> list[Event]:
    events: list[Event] = []
    for inv, g in d.groupby("inverter_id"):
        g = g.set_index("day")

        for start, end, n in segment(g.index[g["status"] == "outage"], max_gap_days=1):
            w = g.loc[start:end]
            events.append(Event(PLANT_ID, inv, "outage", outage_severity(n), str(start.date()), str(end.date()),
                                n, round(100 * float(w["ratio_vs_peers"].mean()), 1),
                                round(float(w["energy_lost_kwh"].sum()), 1), "peer_comparison",
                                f"{inv} produced almost nothing for {n} day(s) while its peers were generating.",
                                "equipment"))

        for start, end, n in segment(g.index[g["status"] == "underperforming"], max_gap_days=5):
            if n < 3:
                continue
            w = g.loc[start:end]
            w = w[w["status"].isin(["ok", "underperforming"])]
            ratio = float(w["performance"].median())
            events.append(Event(PLANT_ID, inv, "underperformance", performance_severity(ratio),
                                str(start.date()), str(end.date()), n, round(100 * ratio, 1),
                                round(float(w["energy_lost_kwh"].sum()), 1), "peer_comparison",
                                f"{inv} ran at about {100 * ratio:.0f}% of its normal output relative to "
                                f"its peers over {n} flagged days between {start.date()} and {end.date()}.", "equipment"))

        for start, end, n in segment(g.index[g["status"] == "no_data"], max_gap_days=1):
            if n < 3:
                continue
            events.append(Event(PLANT_ID, inv, "no_data", "info", str(start.date()), str(end.date()), n,
                                None, None, "peer_comparison",
                                f"{inv} sent no or incomplete telemetry for {n} day(s) while the plant was producing.",
                                "telemetry"))

        # Isolation Forest: only report what the rules did not already explain.
        if "if_flag" in g:
            extra = g.index[g["if_flag"] & (g["status"] == "ok")]
            for start, end, n in segment(extra, max_gap_days=0):
                w = g.loc[start:end]
                driver = w["if_driver"].mode().iloc[0]
                events.append(Event(PLANT_ID, inv, "unusual_pattern", "info", str(start.date()), str(end.date()),
                                    n, round(100 * float(w["performance"].mean()), 1), None,
                                    "isolation_forest",
                                    f"Unusual behaviour on {inv}, mainly {DRIVER_TEXT.get(driver, driver)}.",
                                    "unknown"))
    return events
