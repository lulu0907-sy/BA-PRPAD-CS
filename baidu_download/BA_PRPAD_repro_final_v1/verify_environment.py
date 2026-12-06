# -*- coding: utf-8 -*-
"""Verify the Python environment and project imports."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    import numpy
    import pandas
    import scipy
    import matplotlib
    import netCDF4
    import geopandas
    import fiona
    import shapely
    import sklearn

    root = Path(__file__).resolve().parent
    print("Project root:", root)
    print("Python executable:", sys.executable)
    print("Python:", sys.version.split()[0])
    print("NumPy:", numpy.__version__)
    print("Pandas:", pandas.__version__)
    print("SciPy:", scipy.__version__)
    print("Matplotlib:", matplotlib.__version__)
    print("netCDF4:", netCDF4.__version__)
    print("NetCDF-C:", netCDF4.__netcdf4libversion__)
    print("HDF5:", netCDF4.__hdf5libversion__)
    print("GeoPandas:", geopandas.__version__)
    print("Fiona:", fiona.__version__)
    print("GDAL:", fiona.__gdal_version__)
    print("Shapely:", shapely.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("GDAL_DATA:", os.environ.get("GDAL_DATA"))
    print("PROJ_DATA:", os.environ.get("PROJ_DATA"))

    import config  # noqa: F401
    import npy_table_io  # noqa: F401
    import stage1_statistics  # noqa: F401
    import stage2_filtering_formal  # noqa: F401
    import stage3_pixel_timeseries_streaming  # noqa: F401
    import stage4_parcel_timeseries  # noqa: F401
    import stage5_center_boundary  # noqa: F401
    import stage6_anomaly_detection  # noqa: F401
    import run_prpad_threshold_sensitivity_fast  # noqa: F401
    import stage6_ba_prpad  # noqa: F401
    import stage6_additional_baselines  # noqa: F401
    print("All core imports passed.")


if __name__ == "__main__":
    main()
