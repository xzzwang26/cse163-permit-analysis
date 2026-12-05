# CSE 163 Final Project: Modeling Building Permit Review Duration in Seattle

Final project for CSE 163 (Autumn 2026), by Mark Wang and William Wang. The
project asks where delays happen in Seattle's construction permitting
pipeline, which permit attributes predict review duration, and how much
slower permits that get sent back for corrections are. The final deliverable
trains an application-time and a mid-process regression model and interprets
them with SHAP.

## Setup

Create a virtual environment and install the dependencies:

```
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The code was developed on Python 3.13. scikit-learn and shap are only needed
for the modeling stage; the EDA script runs without them.

## Files

- `data_processing.py` loads, cleans, and joins the three datasets and builds
  the permit-level modeling frame (one row per permit, with the target
  duration and the raw feature columns).
- `modeling.py` turns that frame into design matrices, tunes a random forest
  and a gradient boosting regressor with grid search, evaluates them on a
  held-out split, and computes SHAP feature importance.
- `main.py` is the runnable entry point. It wires the two modules together,
  trains both the application-time and the mid-process model, and writes the
  figures and the `model_results.txt` summary.
- `test_data_processing.py` tests the cleaning and joining helpers.
- `test_modeling.py` tests the feature engineering and the model pipeline.
- `eda.py` and `test_eda.py` are the exploratory analysis from Part 2, kept
  for reference.
- `figures/` holds every plot produced by the scripts.
- `model_results.txt` and `model_metrics.csv` record the held-out metrics and
  the SHAP rankings that the report quotes.

## Data

The three datasets are public. The two Seattle tables download as CSV from
the Socrata API, and the census tract demographics come from the Census Data
API.

- Building Permits: https://data.seattle.gov/dataset/76t5-zqzr
  (CSV: https://cos-data.seattle.gov/api/v3/views/76t5-zqzr/export.csv?accessType=DOWNLOAD)
- Plan Review: https://data.seattle.gov/d/tqk8-y2z5
  (CSV: https://cos-data.seattle.gov/api/v3/views/tqk8-y2z5/export.csv?accessType=DOWNLOAD)
- ACS 5-Year Estimates: https://api.census.gov/data/2024/acs/acs5

The large CSVs are not committed. Download them and place them in a `data/`
directory as `building_permits.csv`, `plan_review.csv`, and `acs_tracts.csv`.
The 2020 Washington tract shapefile
(`data/tl_2020_53_tract.zip`, from https://www2.census.gov/geo/tiger/TIGER2020/TRACT/)
is read and unzipped at runtime by `data_processing.py`.

## Reproduce the results

1. Install the dependencies (above) and download the data into `data/`.
2. Run the full pipeline:

   ```
   python main.py
   ```

   This writes the model metrics to `model_results.txt` and
   `model_metrics.csv`, and the diagnostic and SHAP figures to `figures/`.
   Grid search over both feature sets takes on the order of several minutes.
3. Run the tests:

   ```
   python test_data_processing.py
   python test_modeling.py
   python test_eda.py
   ```

4. To regenerate only the exploratory analysis and its figures, run
   `python eda.py`.
