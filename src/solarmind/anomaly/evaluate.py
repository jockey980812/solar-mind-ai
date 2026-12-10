"""Measure detection performance by injecting synthetic faults into healthy periods.

Real fault labels don't exist for this data, so we create them: take a stretch of days where
nothing was flagged, scale that inverter's (or plant's) output down by a known amount, re-run
the detector, and check whether, and how quickly, it raises an event.

Scaling daily energy is equivalent to scaling the 15-minute power, because every daily metric
the detectors use is a sum of interval values.

Usage:
    python -m solarmind.anomaly.evaluate
"""

import json

import numpy as np
import pandas as pd

from solarmind.anomaly import inverter, plant
from solarmind.config import PROCESSED_DIR, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
TRIALS = 40
SEED = 7

INVERTER_SCENARIOS = {          # name: (output factor, duration in days)
    "Trip: 1 day at 0%": (0.0, 1),
    "Severe fault: 14 days at 50%": (0.5, 14),
    "Failed strings: 30 days at 75%": (0.75, 30),
    "Mild fault: 30 days at 85%": (0.85, 30),
    "Subtle fault: 30 days at 92%": (0.92, 30),
}
PLANT_SCENARIOS = {
    "Plant trip: 1 day at 5%": (0.05, 1),
    "Partial failure: 30 days at 75%": (0.75, 30),
    "Mild loss: 30 days at 85%": (0.85, 30),
    "Subtle loss: 30 days at 92%": (0.92, 30),
}


def _healthy_starts(status: pd.Series, days: pd.Series, duration: int, margin: int = 14) -> np.ndarray:
    """Start dates where the window (plus margin) contains no flagged days in the original data."""
    flagged = set(days[status.isin(["underperforming", "outage"])])
    candidates = []
    day_set = set(days[status == "ok"])
    for d in days[status == "ok"]:
        window = pd.date_range(d - pd.Timedelta(days=margin), d + pd.Timedelta(days=duration + margin))
        core = pd.date_range(d, d + pd.Timedelta(days=duration - 1))
        if flagged.isdisjoint(window) and sum(x in day_set for x in core) >= 0.7 * duration:
            candidates.append(d)
    return np.array(candidates)


def _detected(events, start, end, types=("outage", "underperformance")):
    """First matching event overlapping the injected window -> (hit, delay in days)."""
    for e in sorted(events, key=lambda e: e.start_date):
        s, t = pd.Timestamp(e.start_date), pd.Timestamp(e.end_date)
        if e.event_type in types and s <= end and t >= start:
            return True, max(0, (s - start).days)
    return False, None


def evaluate_inverters(base: pd.DataFrame, rng) -> list[dict]:
    rows = []
    for name, (factor, duration) in INVERTER_SCENARIOS.items():
        for _ in range(TRIALS):
            inv = rng.choice(base["inverter_id"].unique())
            g = base[base["inverter_id"] == inv].reset_index(drop=True)
            g["day"] = pd.to_datetime(g["day"])
            starts = _healthy_starts(g["status"], g["day"], duration)
            if len(starts) == 0:
                continue
            start = pd.Timestamp(rng.choice(starts))
            end = start + pd.Timedelta(days=duration - 1)
            raw = g[["day", "inverter_id", "coverage", "peer_yield_kwh_per_kw", "ratio_vs_peers",
                     "actual_kwh", "expected_kwh", "capacity_kw", "temp_offset_c", "dcv_offset"]].copy()
            raw["expected_kwh"] = raw["expected_kwh"] / g["seasonal_norm"]   # undo: classify re-applies it
            hit_days = raw["day"].between(start, end)
            raw.loc[hit_days, "ratio_vs_peers"] *= factor
            raw.loc[hit_days, "actual_kwh"] *= factor
            events = inverter.detect_events(inverter.classify(raw))
            ok, delay = _detected(events, start, end)
            rows.append({"level": "inverter", "scenario": name, "detected": ok, "delay_days": delay})
    return rows


def evaluate_plant(base: pd.DataFrame, rng) -> list[dict]:
    rows = []
    for name, (factor, duration) in PLANT_SCENARIOS.items():
        starts = _healthy_starts(base["status"], base["day"], duration)
        for start in rng.choice(starts, size=min(TRIALS, len(starts)), replace=False):
            start = pd.Timestamp(start)
            end = start + pd.Timedelta(days=duration - 1)
            d = base.copy()
            hit = d["day"].between(start, end)
            for col in ("actual_kwh",):
                d.loc[hit, col] *= factor
            d["performance"] = d["actual_kwh"] / d["expected_kwh"]
            d["energy_lost_kwh"] = (d["expected_kwh"] - d["actual_kwh"]).clip(lower=0)
            d.loc[hit, "onsite_pr_norm"] *= factor                 # the sensor would see normal sunlight
            onsite = d["onsite_pr_norm"]
            d = plant.apply_rules(d.drop(columns=["status", "perf_roll7"]))
            d["onsite_pr_norm"] = onsite
            events = plant.detect_events(d)
            ok, delay = _detected(events, start, end)
            rows.append({"level": "plant", "scenario": name, "detected": ok, "delay_days": delay})
    return rows


def background_rate(inv: pd.DataFrame, pdays: pd.DataFrame) -> dict:
    """Events per unit-year in the *original* data, excluding the confirmed faults.

    Some of these are real but unconfirmed problems, so this is an upper bound on false alarms.
    """
    from solarmind.data.database import query
    ev = query("SELECT * FROM anomaly_events WHERE event_type = 'underperformance'")
    known = (ev["inverter_id"].isin(["inv04", "inv09"])) & (ev["severity"] == "serious")
    inv_years = inv[inv["status"] != "no_data"].groupby("inverter_id").size().sum() / 365
    plant_years = len(pdays[pdays["plant_id"] == 2107]) / 365
    return {
        "inverter_underperformance_alerts_per_inverter_year": round(
            ((ev["inverter_id"].notna()) & ~known).sum() / inv_years, 2),
        "plant_2107_underperformance_alerts_per_year": round(
            ((ev["plant_id"] == 2107) & ev["inverter_id"].isna()).sum() / plant_years, 2),
    }


def main() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    inv = pd.read_parquet(PROCESSED_DIR / "inverter_daily.parquet")
    pdays = pd.read_parquet(PROCESSED_DIR / "plant_daily.parquet")
    rows = evaluate_inverters(inv, rng) + evaluate_plant(pdays[pdays["plant_id"] == 2107].reset_index(drop=True), rng)
    res = pd.DataFrame(rows)
    summary = res.groupby(["level", "scenario"], sort=False).agg(
        trials=("detected", "size"),
        detection_rate_pct=("detected", lambda s: round(100 * s.mean(), 0)),
        median_delay_days=("delay_days", "median"),
    ).reset_index()
    bg = background_rate(inv, pdays)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Anomaly detection: synthetic fault evaluation", "",
             f"{TRIALS} random injections per scenario into periods with no detected issues. "
             "Detection = an outage or underperformance event overlapping the injected window. "
             "Delay = days from fault start to event start.", "",
             "| Level | Scenario | Trials | Detected | Median delay (days) |", "|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        delay = "—" if pd.isna(r.median_delay_days) else f"{r.median_delay_days:.0f}"
        lines.append(f"| {r.level} | {r.scenario} | {r.trials} | {r.detection_rate_pct:.0f}% | {delay} |")
    lines += ["", "**Background alert rate** (original data, excluding confirmed faults; an upper bound "
              "on false alarms, since some are real but unconfirmed):", "",
              f"* Inverter underperformance alerts: {bg['inverter_underperformance_alerts_per_inverter_year']} "
              "per inverter-year",
              f"* Plant (Arbuckle) underperformance alerts: {bg['plant_2107_underperformance_alerts_per_year']} per year"]
    (RESULTS_DIR / "anomaly_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "anomaly_evaluation.json").write_text(
        json.dumps({"summary": summary.to_dict(orient="records"), "background": bg}, indent=2))
    print(summary.to_string(index=False))
    print(bg)
    return summary


if __name__ == "__main__":
    main()
