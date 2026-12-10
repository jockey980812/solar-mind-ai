import numpy as np
import pandas as pd
import pytest

from solarmind.config import MODELS_DIR, SYSTEMS
from solarmind.forecasting import features as F
from solarmind.forecasting.train import metrics, persistence


def test_solar_noon_zenith_arbuckle_summer_solstice():
    # Solar noon ~20:08 UTC; zenith = latitude - declination = 39.0 - 23.44 = 15.6 deg.
    pos = F.solar_position(pd.DatetimeIndex(["2022-06-21 20:08"], tz="UTC"), 38.996, -122.134)
    assert pos["solar_zenith_deg"].iloc[0] == pytest.approx(15.6, abs=0.3)
    assert pos["solar_azimuth_deg"].iloc[0] == pytest.approx(180, abs=5)


def test_sun_below_horizon_at_local_midnight():
    pos = F.solar_position(pd.DatetimeIndex(["2022-06-21 08:00"], tz="UTC"), 38.996, -122.134)
    assert pos["solar_zenith_deg"].iloc[0] > 90
    assert F.clearsky_ghi(pos["solar_zenith_deg"].to_numpy())[0] == 0


def test_poa_on_horizontal_surface_equals_ghi():
    ghi, dni, dhi, z = 800.0, 700.0, 150.0, 30.0
    ghi = dni * np.cos(np.radians(z)) + dhi  # consistent closure
    poa, _ = F.plane_of_array(np.array([ghi]), np.array([dni]), np.array([dhi]),
                              np.array([z]), np.array([180.0]), None, 180.0)
    assert poa[0] == pytest.approx(ghi, rel=1e-6)


def test_tilted_south_panel_beats_horizontal_in_winter():
    z, az = np.array([60.0]), np.array([180.0])
    dni, dhi = np.array([800.0]), np.array([50.0])
    ghi = dni * np.cos(np.radians(z)) + dhi
    flat, _ = F.plane_of_array(ghi, dni, dhi, z, az, None, 180.0)
    tilted, _ = F.plane_of_array(ghi, dni, dhi, z, az, 25.0, 180.0)
    assert tilted[0] > flat[0]


def test_persistence_uses_previous_day_same_hour():
    idx = pd.date_range("2024-01-01 12:00", periods=3, freq="D", tz="UTC")
    df = pd.DataFrame({"ac_power_kw": [10.0, 20.0, 30.0]}, index=idx)
    assert persistence(df).tolist()[1:] == [10.0, 20.0]


def test_metrics_perfect_forecast():
    idx = pd.date_range("2024-01-01 18:00", periods=5, freq="h", tz="UTC")
    y = pd.Series([1.0, 2, 3, 4, 5], index=idx)
    m = metrics(y, y.to_numpy(), cap=10, tz="UTC")
    assert m["mae_kw"] == 0 and m["r2"] == 1 and m["daily_energy_error_pct"] == 0


def test_build_features_has_all_model_inputs():
    idx = pd.date_range("2024-06-01", periods=48, freq="h", tz="UTC")
    wx = pd.DataFrame({c: 1.0 for c in ["ghi_wm2", "dni_wm2", "dhi_wm2", "air_temp_c", "humidity_pct",
                                         "cloud_cover_pct", "wind_speed_kmh", "precip_mm"]}, index=idx)
    out = F.build_features(wx, SYSTEMS[2107])
    assert set(F.FEATURES) <= set(out.columns)
    assert set(sum(F.FEATURE_GROUPS.values(), [])) == set(F.FEATURES)


@pytest.mark.skipif(not (MODELS_DIR / "forecast_2107.ubj").exists(), reason="model not trained")
def test_trained_model_beats_persistence():
    import json
    meta = json.loads((MODELS_DIR / "forecast_2107.meta.json").read_text())
    assert meta["test_metrics"]["xgboost"]["skill_vs_persistence_pct"] > 20
