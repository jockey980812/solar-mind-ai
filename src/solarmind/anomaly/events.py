"""Turn daily flags into events (start, end, severity) and describe them."""

from dataclasses import asdict, dataclass

import pandas as pd

SEVERITY_ORDER = ["info", "warning", "serious", "critical"]


@dataclass
class Event:
    plant_id: int
    inverter_id: str | None        # None = plant-level event
    event_type: str                # outage | underperformance | weather_shortfall | no_data | unusual_pattern
    severity: str                  # info | warning | serious | critical
    start_date: str
    end_date: str
    days: int                      # flagged days inside the event
    mean_performance_pct: float | None
    energy_lost_kwh: float | None
    detector: str                  # peer_comparison | expected_vs_actual | isolation_forest
    description: str
    likely_cause: str | None = None  # equipment | weather | mixed | telemetry | unknown

    def to_dict(self) -> dict:
        return asdict(self)


def segment(flagged_days: pd.DatetimeIndex, max_gap_days: int = 3) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Group flagged dates into runs, allowing short gaps (e.g. days without data).

    Returns (start, end, number_of_flagged_days) for each run.
    """
    days = pd.DatetimeIndex(sorted(set(flagged_days)))
    if days.empty:
        return []
    runs, start, prev, n = [], days[0], days[0], 1
    for d in days[1:]:
        if (d - prev).days <= max_gap_days + 1:
            n += 1
        else:
            runs.append((start, prev, n))
            start, n = d, 1
        prev = d
    runs.append((start, prev, n))
    return runs


def performance_severity(mean_ratio: float) -> str:
    if mean_ratio < 0.5:
        return "critical"
    if mean_ratio < 0.7:
        return "serious"
    return "warning"


def outage_severity(days: int) -> str:
    return "critical" if days >= 3 else "serious"


def events_frame(events: list[Event]) -> pd.DataFrame:
    cols = list(Event.__dataclass_fields__)
    if not events:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([e.to_dict() for e in events])[cols]
    return df.sort_values(["plant_id", "start_date", "inverter_id"], na_position="first").reset_index(drop=True)
