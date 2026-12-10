# Anomaly detection: synthetic fault evaluation

40 random injections per scenario into periods with no detected issues. Detection = an outage or underperformance event overlapping the injected window. Delay = days from fault start to event start.

| Level | Scenario | Trials | Detected | Median delay (days) |
|---|---|---|---|---|
| inverter | Trip: 1 day at 0% | 40 | 100% | 0 |
| inverter | Severe fault: 14 days at 50% | 40 | 100% | 3 |
| inverter | Failed strings: 30 days at 75% | 40 | 100% | 3 |
| inverter | Mild fault: 30 days at 85% | 40 | 57% | 4 |
| inverter | Subtle fault: 30 days at 92% | 40 | 8% | 13 |
| plant | Plant trip: 1 day at 5% | 40 | 100% | 0 |
| plant | Partial failure: 30 days at 75% | 40 | 100% | 3 |
| plant | Mild loss: 30 days at 85% | 40 | 65% | 4 |
| plant | Subtle loss: 30 days at 92% | 40 | 15% | 13 |

**Background alert rate** (original data, excluding confirmed faults; an upper bound on false alarms, since some are real but unconfirmed):

* Inverter underperformance alerts: 0.12 per inverter-year
* Plant (Arbuckle) underperformance alerts: 1.62 per year
