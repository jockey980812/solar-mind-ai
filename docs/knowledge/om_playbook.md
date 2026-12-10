# Operations & maintenance playbook

> This playbook is illustrative. It was written for the SolarMind AI project and is based on common solar O&M practice (IEC 62446, typical inverter manuals). It is not a vendor or site procedure. Always follow the equipment manufacturer's instructions and local electrical safety rules.

## Severity levels and response times

| Severity | Meaning | Target response |
|---|---|---|
| critical | No production from an inverter or plant for 3 or more days, or performance below 50% of normal | Dispatch a technician within 1 business day |
| serious | Performance 50–70% of normal, sustained | Investigate remotely within 2 days; site visit within 1 week |
| warning | Performance 70–85% of normal, sustained | Review at the weekly performance meeting; combine with the next planned visit |
| info | Weather shortfall, telemetry gap or unusual pattern | No dispatch. Monitor, and check the data pipeline for telemetry gaps |

Energy lost is the main way to rank work. A warning that has lasted months can cost more than a short critical outage.

## Inverter outage (inverter produces nothing while its peers produce)
1. Check the inverter's fault log or display remotely, if possible. Look for grid faults (over/under voltage or frequency), insulation resistance (Riso) faults, ground faults, or overtemperature.
2. If the inverter has tripped on a grid or temperature fault and the fault has cleared, try a remote restart.
3. If it trips repeatedly (several short outages in a few weeks), record when the trips happen. Trips at midday on hot days suggest overtemperature, so check the cooling fans and air filters. Trips in the morning after rain suggest an insulation fault, so test string insulation.
4. If there is no communication at all, separate a telemetry problem from a power problem: check the plant meter. If the meter shows normal output, it is a communications issue.
5. On site: check the AC breaker, DC isolator and string fuses, and the display. Escalate to the manufacturer if hardware has failed.

## Inverter underperformance (produces, but less than its peers)
A **sudden step down** that then holds steady usually means **lost strings**:
- blown string fuse
- open or burnt MC4 connector
- tripped DC isolator
- damaged cable (rodents, abrasion)
Check DC input current per MPPT or string if the inverter reports it. A drop of 1/N in output, where N is the number of strings, is a classic sign.

A **gradual decline** over weeks usually means **soiling**, vegetation shading or module degradation. Compare with neighbouring inverters: soiling affects all inverters, while new shading affects one.

A **seasonal pattern** (low only in certain months) is usually caused by shading or orientation, not a fault. The anomaly detector's seasonal norm accounts for this.

If inverter temperature is higher than its peers, check the cooling fans and heat-sink obstructions. A high DC voltage with low output can mean MPPT tracking problems or string mismatch.

## Plant-level shortfall (whole plant below the weather model)
1. **Rule out weather first.** Compare with on-site irradiance (POA sensor). If measured sunlight was also low (fog, smoke, haze, local clouds), the shortfall is weather and needs no action.
2. If measured sunlight was normal but output was low, it is an equipment issue:
   - several inverters offline (check the inverter list or SCADA)
   - soiling, especially at the end of a dry season
   - a tripped section or transformer issue
   - grid curtailment (check with the utility or grid operator)
3. If the on-site sensor has no data, check satellite irradiance, and confirm the sensor is clean and level.

## Soiling and cleaning
- Soiling losses in dry, agricultural areas (such as the Sacramento Valley in summer) can reach 5–10% within a few months without rain.
- Consider cleaning when the soiling loss in energy is worth more than the cost of cleaning. Example: 700 kW plant × 5 kWh/kW/day × 5% loss × $0.10/kWh ≈ $17.5/day, so a $1,500 cleaning pays back in about 3 months.
- The first heavy autumn rain usually restores most of the loss.

## Telemetry gaps
- Missing data is **not** lost production. Before raising a production fault, check the data logger, the network link and the cloud ingestion.
- Gaps of more than 3 days are logged as `no_data` events so the data team can fix the pipeline.

## Fog, smoke and other weather events
- **Tule fog** (Central Valley, Nov–Feb): dense ground fog that weather models often miss. It can cut daily output by 50–80% and can last for days.
- **Wildfire smoke** (California, Aug–Nov): lowers direct irradiance and can cut output 10–40% for weeks.
- These events are weather, not faults. They explain gaps between the forecast and actual output, and they matter for energy trading and grid commitments.

## Preventive maintenance calendar (typical)

| Task | Frequency |
|---|---|
| Visual inspection of modules, racking and cabling | Every 6 months |
| Thermal (IR) imaging of modules and combiner boxes | Yearly |
| Inverter filter and fan cleaning | Every 6 months (more often in dusty sites) |
| String I-V curve tracing | Every 1–2 years, or after a fault |
| Torque check of electrical connections | Yearly |
| Vegetation management (ground mount) | As needed in the growing season |
| Irradiance sensor cleaning and calibration check | Monthly cleaning, calibration every 2 years |
