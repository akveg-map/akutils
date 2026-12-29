# AKutils

AKUTILS is a Python package that contains functions to aid in the development of the AKVEG Map.

*Author*: Timm Nawrocki, Alaska Center for Conservation Science, University of Alaska Anchorage

*Created On*: 2023-10-10

*Last Updated*: 2026-12-23

*Description*: Functions for data acquisition, data manipulation, statistical modeling, results post-processing, and accuracy assessment for geospatial data development in Alaska.

## Prerequisites

- Python 3.9+ and `pip`
- An `arcpy`-enabled environment (e.g., an ArcGIS Pro Python clone), if using ArcGIS-dependent utilities

The following packages must also be installed if using all functions:
- `ee`
- `numpy`
- `pandas`
- `psycopg2`
- `rasterio`
- `scipy`
- `scikit-learn`

Package dependencies for individual functions are listed within each function's script.

## Quick Start



Install directly from GitHub using `pip`:

```bash
pip install git+https://github.com/accs-uaa/akutils
```

If you have previously installed `akutils` and would like to update to the latest `main` branch:

```bash
python -m pip install --upgrade --force-reinstall --no-deps git+https://github.com/accs-uaa/akutils@main
```

To use a function, import it directly from `akutils`:

```python
from akutils import connect_database_postgresql

db_conn = connect_database_postgresql("path/to/auth.csv")
```

For full parameter and return details, see each function's docstring, or run `help(function_name)` in Python.

## Authors

* **Timm Nawrocki** - *Alaska Center for Conservation Science, University of Alaska Anchorage*

## Citation & License

This repository is licensed under the [MIT License](https://choosealicense.com/licenses/mit/).  Please cite it as:

Nawrocki, T.W. 2026. AKutils. Git Repository. Available: https://github.com/accs-uaa/akutils
