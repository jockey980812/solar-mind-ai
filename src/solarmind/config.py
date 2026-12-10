"""Central configuration: paths and the PVDAQ systems used by SolarMind AI."""

import os
from pathlib import Path

# The repository root (data/, models/, docs/ live here). Override with SOLARMIND_ROOT when the
# package is installed somewhere else, e.g. in a container.
PROJECT_ROOT = Path(os.environ.get("SOLARMIND_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "solarmind.db"
MODELS_DIR = PROJECT_ROOT / "models"

# NREL PVDAQ on the AWS Open Data Registry (public, no credentials needed).
PVDAQ_BASE_URL = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize"

# Resolution every time series is resampled to before it goes into the database.
RESAMPLE_FREQ = "15min"

# The two plants that play the role of the company's "solar farms".
SYSTEMS: dict[int, dict] = {
    2105: {
        "name": "Maui Ocean Center",
        "location": "Maui, HI",
        "latitude": 20.884134,
        "longitude": -156.340543,
        "timezone": "Pacific/Honolulu",
        "capacity_kw_dc": 110.0,  # metadata value; observed AC peak is ~190 kW (see docs/data_quality.md)
        "tilt": None,  # roof mount, "varies" -> modelled as horizontal
        "azimuth": None,
        "train_years": (2019, 2021),
        "val_years": (2022, 2022),
        "test_years": (2023, 2023),
        "files": [
            *[f"2105_inv{i:02d}_data.csv" for i in range(1, 12)],
            "2105_irradiance_data.csv",
            "2105_environment_1_data.csv",
            "2105_environment_2_data.csv",
            "2105_meter_data.csv",
        ],
        "metadata": "2105_system_metadata.json",
    },
    2107: {
        "name": "Arbuckle Farm Solar Array",
        "location": "Arbuckle, CA",
        "latitude": 38.996306,
        "longitude": -122.134111,
        "timezone": "America/Los_Angeles",  # metadata: "Actual timezone is US/Pacific" (observes DST)
        "capacity_kw_dc": 893.0,
        "tilt": 25.0,  # fixed ground mount, south-facing
        "azimuth": 180.0,
        # Peak output stays below ~607 kW until Oct 2017; metadata lists modules from 2017-11-01.
        "data_start": "2017-11-01",
        "train_years": (2017, 2022),
        "val_years": (2023, 2023),
        "test_years": (2024, 2025),
        "files": [
            "2107_meter_15m_data.csv",
            "2107_meter_15m_data_2024.csv",
            "2107_meter_15m_data_2025.csv",
            "2107_irradiance_data.csv",
            "2107_irradiance_data_2024.csv",
            "2107_irradiance_15m_data_2025.csv",
            "2107_environment_data.csv",
            "2107_environment_data_2024.csv",
            "2107_environment_15m_data_2025.csv",
        ],
        "metadata": "2107_system_metadata.json",
    },
}
