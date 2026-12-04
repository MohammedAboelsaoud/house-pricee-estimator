# King County Housing & Earthquakes Analysis

A data science project that combines King County residential real estate data (`kc_house_data.csv`) with seismic event data from the USGS Earthquake API to explore spatial and temporal relationships with housing prices.

## Data Sources
- **Housing Data:** `data/raw/raw_kc_house_data.csv`
- **Earthquake Data:** USGS Earthquake API (`lat` from `47.2` to `47.8`, `lon` from `-123.0` to `-121.0`)

## Team Roles (5 Members)
- **Member 1:** Earthquake API ingestion and preprocessing (`src/fetch_quakes.py`)
- **Member 2:** Housing data cleaning and feature engineering (`src/clean_houses.py`)
- **Member 3:** Spatial-temporal join and dataset integration (`src/spatial_join.py`)
- **Member 4:** Exploratory data analysis and visualization (`notebooks/02_eda_and_visuals.ipynb`)
- **Member 5:** Modeling, evaluation, and final integration (`src/train_evaluate.py`, `notebooks/03_modeling_results.ipynb`)

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   python train_model.py
   ## Project Phases Overview (Phases 3–5)


### Phase 3: Data Preparation & Spatial Joining
* Cleaned and prepared house sales data (`clean_houses.py` / `01_data_prep_and_...`).
* Fetched seismic/earthquake data (`fetch_quakes.py`) and performed spatial joining (`spatial_join.py`) to link house locations with nearby earthquake features (such as distance to nearest quake and quake counts within radius) into `data/processed/houses_with_quakes.csv`.

### Phase 4: Exploratory Data Analysis & Visualization
* Explored distributions, correlations, and patterns across property features, location attributes, and earthquake proximity metrics (`02_eda_and_visuals...`).
* Identified non-linear relationships and key price drivers to guide model selection.

### Phase 5: Modeling, Evaluation & Selection
* Trained and evaluated multiple regression models on 22 numeric features (`src/train_evaluate.py` and `03_modeling_result...`):
  * **Linear Regression (Baseline):** `R² = 0.7067` | `RMSE = 210,569.44` | `MAE = 127,715.35`
  * **Random Forest:** `R² = 0.8787` | `RMSE = 135,440.23` | `MAE = 71,073.14`
  * **XGBoost (Selected Model):** `R² = 0.8869` | `RMSE = 130,754.52` | `MAE = 67,185.67`
* Selected **XGBoost** as the final model based on the highest `R²` and lowest `RMSE` and `MAE`.
* Exported comparison metrics to `results/model_comparison.csv` and extracted top feature importances for interpretability.
*

the link for the live [app](https://house-pricee-estimator.streamlit.app/)
