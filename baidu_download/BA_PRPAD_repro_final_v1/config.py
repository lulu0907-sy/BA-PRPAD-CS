# -*- coding: utf-8 -*-
"""
Top-journal experiment configuration.

Before running, edit DATA_ROOT, OUTPUT_ROOT and AI4B_DIR to match your machine.
Expected Sen4AgriNet directory structure:

DATA_ROOT/
  2019/TCG/*.nc
  2019/TCF/*.nc
  2019/TDG/*.nc
  2020/TCG/*.nc
  2020/TCF/*.nc
  2020/TDG/*.nc
"""

import os

# ======================================================
# 1. Paths
# ======================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Defaults are self-contained on C:. Override these with environment variables
# when the datasets or outputs live elsewhere.
DATA_ROOT = os.environ.get(
    "SEN4AGRINET_DATA_ROOT",
    os.path.join(PROJECT_ROOT, "data", "Sen4AgriNet"),
)
OUTPUT_ROOT = os.environ.get(
    "TOPJOURNAL_OUTPUT_ROOT",
    os.path.join(PROJECT_ROOT, "output_npy_v1"),
)

AI4B_DIR = os.environ.get(
    "AI4B_DIR",
    os.path.join(PROJECT_ROOT, "data", "AI4Boundaries"),
)
AI4B_PARCEL_GPKG = os.path.join(AI4B_DIR, "ai4boundaries_parcels_vector_sampled.gpkg")
AI4B_SAMPLING_GPKG = os.path.join(AI4B_DIR, "ai4boundaries_sampling.gpkg")

# ======================================================
# 2. Experiment units
# ======================================================
YEARS = ["2019", "2020"]
REGIONS = ["TCG", "TCF", "TDG"]

# ======================================================
# 3. NDVI / anomaly parameters
# ======================================================
NDVI_MIN = -0.1
NDVI_MAX = 1.0
MIN_STD = 1e-6
MAIN_K = 2.0
K_LIST = [1.5, 2.0, 2.5, 3.0]

# PR-PAD robust anomaly settings
ANOMALY_METHOD = "prpad_mad"
ROBUST_SCALE = 1.4826
EPS = 1e-6
SMOOTH_TIMESERIES = False
SMOOTH_WINDOW = 5
SMOOTH_MIN_PERIODS = 3

# ======================================================
# 4. Filtering parameters
# ======================================================
FILTER_CONFIG = {
    # Patch-level filters
    "min_agriculture_ratio": 0.01,
    "max_patch_nan_ratio": 0.20,
    "min_parcel_count": 3,

    # Parcel-level filters
    "min_parcel_size": 50,
    "max_boundary_ratio": 0.60,
    "min_crop_purity": 0.90,
    "min_valid_time_count": 20,
    "max_nan_ratio": 0.10,
    "max_connected_components": 3,
    "min_temporal_amplitude": 0.05,
}

# ======================================================
# 5. Optional robustness settings
# ======================================================
AGGREGATION_METHODS = ("mean", "median")
BOUNDARY_MODES = ["original", "erode_1", "dilate_1", "shift_x_1", "shift_y_1"]


def get_experiment_id(year: str, region: str) -> str:
    return f"{year}_{region}"


def get_data_dir(year: str, region: str) -> str:
    return os.path.join(DATA_ROOT, str(year), str(region))


def get_experiment_dir(year: str, region: str) -> str:
    return os.path.join(OUTPUT_ROOT, get_experiment_id(str(year), str(region)))


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

