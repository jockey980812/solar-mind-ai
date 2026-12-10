"""Train and evaluate day-ahead production forecasting models.

Models, simplest first. A model is only worth its complexity if it beats the ones above it.
  1. Persistence   - tomorrow's hour = today's same hour (the classic naive forecast)
  2. Climatology   - average power for that month and hour in the training years
  3. Linear (PVWatts-style) - power ~ POA irradiance, with a cell-temperature correction
  4. XGBoost       - gradient-boosted trees on all weather + sun-geometry features

Splits are strictly by time (train -> validation -> test years); never shuffled.

Usage:
    python -m solarmind.forecasting.train          # both plants
    python -m solarmind.forecasting.train 2107
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from solarmind.config import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, SYSTEMS
from solarmind.forecasting.dataset import modelling_table
from solarmind.data.weather import historical_forecasts
from solarmind.forecasting.features import FEATURES, build_features

RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
SEED = 42

SEARCH_SPACE = {
    "max_depth": [4, 5, 6, 7, 8],
    "min_child_weight": [1, 5, 10, 20],
    "subsample": [0.6, 0.7, 0.8, 0.9],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "reg_lambda": [0.5, 1, 3, 10],
    "gamma": [0, 0.1, 1],
}
N_TRIALS = 15
LEARNING_RATE = 0.03


# --- metrics ---------------------------------------------------------------------------
def metrics(y_true, y_pred, cap: float, tz: str) -> dict:
    y_true, y_pred = pd.Series(y_true), pd.Series(y_pred, index=y_true.index)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    # Daily energy error (what an energy trader actually cares about).
    day = y_true.index.tz_convert(tz).date
    d_true, d_pred = y_true.groupby(day).sum(), y_pred.groupby(day).sum()
    daily_wape = float((d_true - d_pred).abs().sum() / d_true.sum())
    return {
        "mae_kw": round(mae, 2),
        "rmse_kw": round(rmse, 2),
        "nmae_pct": round(100 * mae / cap, 2),
        "nrmse_pct": round(100 * rmse / cap, 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "daily_energy_error_pct": round(100 * daily_wape, 2),
    }


# --- baselines -------------------------------------------------------------------------
def persistence(df: pd.DataFrame) -> pd.Series:
    """Same hour, previous day. Uses actuals available at forecast time."""
    return df["ac_power_kw"].reindex(df.index - pd.Timedelta(days=1)).set_axis(df.index)


def climatology(train: pd.DataFrame, df: pd.DataFrame, tz: str) -> pd.Series:
    def key(frame):
        local = frame.index.tz_convert(tz)
        return pd.MultiIndex.from_arrays([local.month, local.hour])
    table = train["ac_power_kw"].groupby(key(train)).mean()
    return pd.Series(table.reindex(key(df)).to_numpy(), index=df.index)


def linear_features(df: pd.DataFrame) -> pd.DataFrame:
    """PVWatts-style: power = a*POA + b*POA*(T_cell - 25)."""
    return pd.DataFrame({"poa": df["poa_wm2"], "poa_temp": df["poa_wm2"] * (df["cell_temp_est_c"] - 25)})


# --- XGBoost ---------------------------------------------------------------------------
def tune_xgboost(train: pd.DataFrame, val: pd.DataFrame) -> tuple[dict, int, list]:
    """Random search with early stopping on the validation year."""
    rng = np.random.default_rng(SEED)
    trials = []
    for i in range(N_TRIALS):
        params = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        model = xgb.XGBRegressor(
            n_estimators=4000, learning_rate=LEARNING_RATE, early_stopping_rounds=150,
            tree_method="hist", random_state=SEED, n_jobs=-1, **params,
        )
        model.fit(train[FEATURES], train["ac_power_kw"],
                  eval_set=[(val[FEATURES], val["ac_power_kw"])], verbose=False)
        rmse = float(model.best_score)
        trials.append({"params": {k: float(v) for k, v in params.items()},
                       "best_iteration": int(model.best_iteration), "val_rmse_kw": round(rmse, 3)})
        print(f"    trial {i + 1:>2}/{N_TRIALS}: val RMSE {rmse:7.2f} kW  trees={model.best_iteration}")
    best = min(trials, key=lambda t: t["val_rmse_kw"])
    params = {k: (int(v) if k in ("max_depth", "min_child_weight") else v) for k, v in best["params"].items()}
    return params, best["best_iteration"], trials


def fit_final(train_val: pd.DataFrame, params: dict, n_trees: int) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=int(n_trees * 1.1),  # slightly more trees: final fit sees ~1 more year of data
        learning_rate=LEARNING_RATE, tree_method="hist", random_state=SEED, n_jobs=-1, **params,
    )
    model.fit(train_val[FEATURES], train_val["ac_power_kw"], verbose=False)
    return model


# --- pipeline --------------------------------------------------------------------------
def train_plant(plant_id: int) -> dict:
    cfg = SYSTEMS[plant_id]
    tz = cfg["timezone"]
    t0 = time.time()
    print(f"\nPlant {plant_id} - {cfg['name']}")

    df, cap = modelling_table(plant_id)
    clean = df[~df["outage"]]  # outages are unpredictable from weather: keep them out of training
    train, val = clean[clean.split == "train"], clean[clean.split == "val"]
    test_all = df[df.split == "test"]
    print(f"  rows: train {len(train):,} | val {len(val):,} | test {len(test_all):,}   capacity {cap:.0f} kW")

    print("  tuning XGBoost...")
    params, n_trees, trials = tune_xgboost(train, val)
    model = fit_final(pd.concat([train, val]), params, n_trees)

    # Predictions on the test years.
    preds = pd.DataFrame(index=test_all.index)
    preds["actual"] = test_all["ac_power_kw"]
    preds["outage"] = test_all["outage"]
    preds["persistence"] = persistence(df).reindex(test_all.index)
    preds["climatology"] = climatology(pd.concat([train, val]), test_all, tz)
    lin = LinearRegression().fit(linear_features(pd.concat([train, val])), pd.concat([train, val])["ac_power_kw"])
    preds["linear"] = lin.predict(linear_features(test_all))
    preds["xgboost"] = model.predict(test_all[FEATURES])

    # Realistic check: the same model fed with archived weather *forecasts* instead of observations.
    lo, hi = cfg["test_years"]
    fx = build_features(historical_forecasts(plant_id, range(lo, hi + 2)), cfg).reindex(test_all.index)
    ok = fx[FEATURES].notna().all(axis=1)
    # At some locations Open-Meteo serves the same data from both endpoints; then the check is void.
    same_source = bool((fx.loc[ok, "ghi_wm2"] == test_all.loc[ok, "ghi_wm2"]).mean() > 0.99)
    models = ["persistence", "climatology", "linear", "xgboost"]
    forecast_note = None
    if same_source:
        forecast_note = ("Archived forecasts are identical to the observed-weather archive at this "
                         "location, so a forecast-weather evaluation is not possible here.")
        print(f"  note: {forecast_note}")
        ok[:] = True
    else:
        preds["xgboost_forecast_wx"] = np.nan
        preds.loc[ok, "xgboost_forecast_wx"] = model.predict(fx.loc[ok, FEATURES])
        models.append("xgboost_forecast_wx")

    for col in models[1:] + ["persistence"]:
        preds[col] = preds[col].clip(0, cap)

    # Fair comparison: same rows for every model (normal operation, all predictions available).
    evaluable = preds[~preds["outage"] & preds["persistence"].notna() & ok]
    results = {name: metrics(evaluable["actual"], evaluable[name], cap, tz) for name in models}
    base_rmse = results["persistence"]["rmse_kw"]
    for name, r in results.items():
        r["skill_vs_persistence_pct"] = round(100 * (1 - r["rmse_kw"] / base_rmse), 1)
    # Honest extra number: XGBoost on *every* test hour, outages included.
    all_rows = preds[preds["persistence"].notna()]
    results["xgboost_incl_outages"] = metrics(all_rows["actual"], all_rows["xgboost"], cap, tz)

    print("\n  Test results (normal-operation hours):")
    print(pd.DataFrame(results).T.to_string())

    # Save artefacts.
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODELS_DIR / f"forecast_{plant_id}.ubj")
    meta = {
        "plant_id": plant_id,
        "features": FEATURES,
        "capacity_kw": round(cap, 2),
        "params": params,
        "n_estimators": int(n_trees * 1.1),
        "learning_rate": LEARNING_RATE,
        "splits": {k: cfg[f"{k}_years"] for k in ("train", "val", "test")},
        "rows": {"train": len(train), "val": len(val), "test": len(test_all), "test_evaluated": len(evaluable)},
        "test_metrics": results,
        "forecast_weather_note": forecast_note,
        "tuning_trials": trials,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    (MODELS_DIR / f"forecast_{plant_id}.meta.json").write_text(json.dumps(meta, indent=2))
    preds.to_parquet(PROCESSED_DIR / f"forecast_test_{plant_id}.parquet")
    print(f"  saved model + metadata ({time.time() - t0:.0f}s)")
    return meta


def write_report(metas: list[dict]) -> None:
    lines = ["# Forecasting results", "",
             "Hourly day-ahead forecasts on held-out **test years**, normal-operation daylight hours.",
             "Skill = RMSE improvement over persistence (higher is better).",
             "",
             "*Observed weather* = reanalysis of what actually happened (an upper bound).",
             "*Archived forecasts* = what weather models predicted at the time: the realistic number",
             "for an operational forecast (short-range, so slightly optimistic for 24 h ahead).", ""]
    for m in metas:
        cfg = SYSTEMS[m["plant_id"]]
        lines += [f"## {cfg['name']} ({m['plant_id']})",
                  f"Test years {m['splits']['test'][0]}–{m['splits']['test'][1]} · "
                  f"{m['rows']['test_evaluated']:,} hours · capacity {m['capacity_kw']:.0f} kW", "",
                  "| Model | MAE (kW) | RMSE (kW) | nRMSE | R² | Daily energy error | Skill |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in m["test_metrics"].items():
            label = {"xgboost": "**XGBoost** (observed weather)",
                     "xgboost_forecast_wx": "**XGBoost** (archived weather *forecasts*)",
                     "xgboost_incl_outages": "XGBoost (observed weather, incl. outage hours)",
                     }.get(name, name.capitalize())
            skill = f"{r['skill_vs_persistence_pct']:+.1f}%" if "skill_vs_persistence_pct" in r else "—"
            lines.append(f"| {label} | {r['mae_kw']} | {r['rmse_kw']} | {r['nrmse_pct']}% | {r['r2']} | "
                         f"{r['daily_energy_error_pct']}% | {skill} |")
        if m.get("forecast_weather_note"):
            lines += ["", f"> Note: {m['forecast_weather_note']}"]
        lines.append("")
    (RESULTS_DIR / "forecast_metrics.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str]) -> None:
    ids = [int(a) for a in argv] or list(SYSTEMS)
    metas = [train_plant(pid) for pid in ids]
    if len(ids) == len(SYSTEMS):
        write_report(metas)


if __name__ == "__main__":
    main(sys.argv[1:])
