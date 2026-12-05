# King County House Price Estimator

A CRISP-DM machine learning project that explores King County home sales, enriches property records with earthquake-proximity features, compares regression models, and serves a house-price estimate through Streamlit.

> **The project story:** We started with a practical question: can historical property and location data help estimate a home's sale price? To explore whether geographic context adds useful information, we joined housing records with nearby earthquake data from the USGS. We prepared the combined dataset, compared three regression approaches, selected the strongest result in our reported evaluation, and made the model available as an interactive web app.

**Project status:** Educational prototype  
**Target:** Historical house sale price (`price`)  
**Final model:** XGBoost regressor  
**Application:** [Open the live Streamlit app](https://house-pricee-estimator.streamlit.app/)

---

## Table of contents

- [Project at a glance](#project-at-a-glance)
- [The CRISP-DM journey](#the-crisp-dm-journey)
  - [1. Business understanding](#1-business-understanding)
  - [2. Data understanding](#2-data-understanding)
  - [3. Data preparation](#3-data-preparation)
  - [4. Modeling](#4-modeling)
  - [5. Evaluation](#5-evaluation)
  - [6. Deployment](#6-deployment)
- [Why these tools and models](#why-these-tools-and-models)
- [Repository structure](#repository-structure)
- [Run the project locally](#run-the-project-locally)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Team contributions](#team-contributions)

---

## Project at a glance

| Question | Project answer |
|---|---|
| What are we estimating? | A home's historical sale price in King County |
| What kind of task is this? | Supervised regression |
| What is the target column? | `price` |
| What data is used? | Housing/property records and USGS earthquake event data |
| What did we compare? | Linear Regression, Random Forest, and XGBoost |
| Which model did we select? | XGBoost, based on the best reported held-out metrics |
| How can someone try it? | Enter the model's required values in the Streamlit app and submit the form |

The intended outcome is a clear, end-to-end data science demonstration. This repository is not a certified property valuation service.

---

## The CRISP-DM journey

CRISP-DM (Cross-Industry Standard Process for Data Mining) gives this project a repeatable path from a question to a deployed result. The phases are connected: what we learn from evaluation or deployment can send us back to improve the data, features, or model.

```text
Business understanding
          ↓
Data understanding
          ↓
Data preparation
          ↓
Modeling
          ↓
Evaluation
          ↓
Deployment
          ↺ learn from results and improve
```

### 1. Business understanding

**The question we set out to explore:** Can the available property, location, and earthquake-proximity information be used to estimate King County house sale prices?

**Why it matters for this project:** A price estimate is an easy-to-understand way to demonstrate how machine learning turns historical examples into a prediction. The earthquake data adds an exploratory question: does proximity to recorded events provide useful additional signal?

**Who the project is for:** The repository describes a five-member data science project. The app is intended for learners, reviewers, and people exploring the model.

**What success means here:** Compare candidate models on data held out from training. We use R² to assess explained variation and MAE/RMSE to express typical prediction errors in dollars. The goal is to select a reasonable model for a prototype, not to claim appraisal-grade accuracy.

**What we did:** We framed the task as supervised regression: the model learns from records with known `price` values and predicts a numeric price for a new input row.

**What we would clarify in a future business project:** A production team should identify the actual decision-maker, how the estimate will be used, the cost of over- versus under-estimating, the acceptable error range, and which data is available at prediction time. Those business requirements are not specified in the current repository.

### 2. Data understanding

We brought together two sources:

1. **Housing sales data:** `data/raw/raw_kc_house_data.csv`, cleaned into a usable table of property, location, and sale information.
2. **Earthquake event data:** retrieved from the USGS FDSN Event Web Service for a bounding box around the region (latitude 47.2–47.8 and longitude -123.0–-121.0).

The project includes exploratory notebooks for inspecting distributions, relationships, and patterns before modeling. The modeling scripts use `price` as the target and select numeric columns, excluding `id`, `date`, and `price` from the input features. The README reports 22 numeric features.

**What we did:** We examined the combined housing and earthquake dataset and explored relationships among property attributes, locations, earthquake proximity, and sale prices.

**Why this phase matters:** Before training, we need to know what one row represents, what each column means, whether values are missing or implausible, and whether features would be known when a user asks for an estimate.

**Key data caveat:** The current earthquake join is spatial. It does not match earthquake dates against the date of each home's sale. The added columns therefore describe proximity to events in the retrieved catalog; they do not establish earthquake exposure at the time of sale or a causal effect on price.

#### Exploratory charts: distributions, price relationships, and geography

The first figure summarizes the engineered earthquake features. The nearest-event distance varies across homes, while `quakes_within_100km` is 28 for nearly all rows and `max_mag_within_100km` is 3.41 throughout the displayed summary. Those near-constant columns contain little variation in this dataset and should be checked before drawing conclusions from them.

![Distribution of earthquake proximity features, including nearest-event distance and the number of events within 100 km](images/01-earthquake-feature-distributions.png)

The second figure explores the price distribution and simple relationships with selected features. Prices are strongly right-skewed, and the displayed correlations are associations only; they do not show that earthquake proximity causes a price change.

![House-price distribution, selected correlations, and plots comparing price with earthquake proximity](images/02-price-and-correlation-analysis.png)

The third figure maps property locations and colors homes by log price and nearest-earthquake distance. It helps reveal geographic patterns that summary statistics alone may hide; it is an exploratory view, not a causal analysis.

![Geographic distribution of homes colored by log price and nearest-earthquake distance](images/03-geographic-patterns.png)

### 3. Data preparation

The preparation workflow turns source files into the model-ready dataset:

1. `src/clean_houses.py` parses the housing sale date, removes rows missing required values such as price and coordinates, removes non-positive prices, and drops duplicate rows. It writes `data/processed/cleaned_houses.csv`.
2. `src/fetch_quakes.py` queries the USGS event service and saves the returned earthquake records to `data/scrapped/earthquakes_raw.csv` (the repository spells this folder “scrapped”).
3. `src/spatial_join.py` calculates great-circle distances with the Haversine formula and adds four earthquake features:
   - `nearest_quake_km`: distance to the closest event.
   - `nearest_quake_mag`: magnitude of that closest event.
   - `quakes_within_100km`: event count within 100 km.
   - `max_mag_within_100km`: largest event magnitude within 100 km.
4. The joined dataset is saved as `data/processed/houses_with_quakes.csv`.

For modeling, the scripts select numeric features and exclude the ID, sale date, and target. The final training script fits a median-value imputer inside the model pipeline so missing feature values are handled consistently at prediction time.

**What we did:** We produced a single table that combines cleaned home sale records with numeric earthquake-proximity features.

The sample below shows the joined table. It includes the target price and coordinates alongside the four earthquake features created in the spatial-join step. The sample makes the data grain concrete: one row represents one home sale record.

![Sample rows from the processed housing dataset after adding earthquake-proximity features](images/04-joined-data-sample.png)

**What to check when reproducing:** The raw housing CSV and processed files must exist at the paths above. The earthquake collection step requires an internet connection.

### 4. Modeling

We compared three regression algorithms:

- **Linear Regression:** a simple baseline. It estimates a linear relationship between the inputs and price.
- **Random Forest:** an ensemble of decision trees that can capture nonlinear patterns and interactions.
- **XGBoost:** a gradient-boosted tree model that adds trees sequentially to improve on earlier errors.

The selected training script, `train_model.py`, builds a scikit-learn pipeline with median imputation and an `XGBRegressor`. It uses 300 trees, learning rate 0.05, maximum tree depth 6, row subsampling of 0.8, column subsampling of 0.8, and random seed 42. The fitted pipeline and the ordered feature names are saved together as `model.joblib`.

**What we did:** We trained the candidate models in a consistent workflow, then used the strongest measured result as the final model for the app.

**Why a pipeline:** The imputer and predictor are packaged together, so the app applies the same fitted missing-value handling that was used during training. Keeping the feature names with the model also helps the app construct the prediction row in the expected order.

### 5. Evaluation

The evaluation script uses an 80/20 train/test split with random seed 42. The README reports the following comparison:

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Linear Regression | 0.7067 | $210,569.44 | $127,715.35 |
| Random Forest | 0.8787 | $135,440.23 | $71,073.14 |
| **XGBoost (selected)** | **0.8869** | **$130,754.52** | **$67,185.67** |

- **R²** summarizes how much of the variation in the test-set prices is explained by the model; closer to 1 is better.
- **RMSE** measures error in dollars and penalizes larger misses more strongly.
- **MAE** is the average absolute error in dollars and is straightforward to interpret.

**What we learned:** XGBoost had the highest reported R² and lowest reported RMSE and MAE among these three models. Its reported MAE means average absolute error on this test split was about $67,186; it does not mean every prediction is that close.

**Decision:** We selected XGBoost for this prototype because it won this project’s reported comparison. The improvement over Random Forest is modest, so it should be confirmed with repeated cross-validation and a time-based or geographic holdout before making stronger claims.

**Evidence boundary:** These are the metrics stated in the repository README. A single random split is useful for a first comparison, but it does not show how reliably the model will perform on future sales or unseen areas. The metrics should be regenerated and checked against the saved model and data snapshot before external or high-stakes use.

The project’s comparison chart shows the same pattern visually: XGBoost has the highest R² and the lowest RMSE of the three tested models, with Random Forest close behind on R².

![Evaluation comparison of Linear Regression, Random Forest, and XGBoost using R² and RMSE](images/05-model-comparison.png)

### 6. Deployment

The Streamlit application in `app.py` loads `model.joblib`, displays the model's input fields, and runs prediction when the user submits the form. The app uses the saved feature list to keep its input row aligned with the model's expected columns.

The numeric inputs start blank. The app checks that every field has a value before it predicts, so it does not silently treat an untouched form as a real property. After successful submission, the estimated price is displayed in US dollars.

**What we did:** We made the selected model available through a browser-based interface and published a live app.

**How to try it:** [Open the deployed house-price estimator](https://house-pricee-estimator.streamlit.app/).

**CRISP-DM feedback loop:** A deployed app makes the result easy to demonstrate and review. Feedback should guide the next cycle: simplify inputs, validate realistic ranges, check whether users understand the limitations, and improve the model evaluation before broader use.

---

## Why these tools and models

| Choice | Why it fits this project | What another choice would change |
|---|---|---|
| **Python** | One language supports data cleaning, analysis, training, and the app. | Separate languages or services can be useful at scale, but add integration work. |
| **pandas** | Convenient for cleaning and joining tabular CSV data. | A database is preferable for concurrent access, governance, or much larger datasets. |
| **NumPy** | Efficient array operations for coordinate-distance calculations. | A spatial database or spatial index is better when pairwise calculations become too large. |
| **scikit-learn** | Provides a common interface for preprocessing, pipelines, train/test splitting, and metrics. | Custom code offers more control, but requires more maintenance and careful consistency. |
| **Linear Regression** | Simple, fast baseline that is easy to explain. | It may miss nonlinear patterns and interactions common in housing data. |
| **Random Forest** | Strong nonlinear benchmark for tabular data with limited feature engineering. | It can be larger and did not achieve the best reported metrics in this comparison. |
| **XGBoost** | Performed best on the project's reported held-out metrics and models nonlinear tabular patterns. | It is more complex and less directly interpretable than a linear model; its advantage needs validation. |
| **Streamlit** | Turns Python code into an interactive demo quickly, without a separate frontend. | Flask/FastAPI give more control over API architecture and frontend separation, with more development work. |
| **Joblib** | Saves and reloads the fitted Python model bundle conveniently. | A model registry or portable serving format is more suitable for controlled production releases. |
| **USGS event service** | Supplies structured earthquake records from a recognized public source. | A curated local dataset could make runs more reproducible, but needs versioning and maintenance. |

These are project-fit choices, not claims that these tools are universally superior. The best production stack depends on expected traffic, operational requirements, data volume, security, and the people maintaining it.

---

## Repository structure

```text
.
├── app.py                         # Streamlit user interface and prediction
├── train_model.py                 # Fits final pipeline and writes model.joblib
├── requirements.txt               # Python dependencies
├── src/
│   ├── clean_houses.py            # Cleans housing data
│   ├── fetch_quakes.py            # Downloads earthquake events
│   ├── spatial_join.py            # Creates earthquake proximity features
│   └── train_evaluate.py          # Compares regression models
├── notebooks/
│   ├── 01_data_prep_and_join.ipynb
│   ├── 02_eda_and_visuals.ipynb
│   └── 03_modeling_results.ipynb
├── data/
│   ├── raw/                       # Original housing data
│   ├── scrapped/                  # Downloaded earthquake data
│   └── processed/                 # Cleaned and joined datasets
└── results/
    └── model_comparison.csv       # Evaluation summary generated by script
```

---

## Run the project locally

Run these commands from the repository root.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the data

Make sure the housing source file is located at `data/raw/raw_kc_house_data.csv`. Then run:

```bash
python src/clean_houses.py
python src/fetch_quakes.py
python src/spatial_join.py
```

The earthquake download requires an internet connection. These scripts create the processed files used for training.

### 3. Compare models (optional)

```bash
python src/train_evaluate.py
```

This reports comparison metrics and writes `results/model_comparison.csv`.

### 4. Train the selected model

```bash
python train_model.py
```

This creates `model.joblib` in the repository root.

### 5. Start the Streamlit app

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open it in a browser, fill in the fields, and submit the form to see the estimate.

---

## Limitations and responsible use

- **Not an appraisal:** the output is a model estimate from historical data, not a professional valuation.
- **No causal earthquake conclusion:** geographic proximity features alone do not show that earthquakes affect prices. The current join does not account for the timing of a sale relative to an event.
- **One reported test split:** the published metrics come from a single random 80/20 split. Use cross-validation and time/geographic holdouts to assess reliability.
- **Input quality matters:** the model expects fields and value ranges similar to its training data. Add range checks and clear units before using the app with real users.
- **Many fields may be hard for users to supply:** the app currently exposes the numeric features used by the model, including engineered fields. A future interface should ask for understandable property facts and calculate derived values consistently.
- **Point estimates hide uncertainty:** the app does not give a prediction interval or confidence range.
- **Earthquake distance calculation may not scale:** the current script creates a matrix of house-to-earthquake distances. A spatial index is a better approach for much larger datasets.
- **Reproducibility can improve:** pin all dependency versions and record the training data snapshot, model version, and evaluation output.
- **Model files must be trusted:** only load `model.joblib` files created by a trusted source.

---

## Team contributions

The project README describes the following division of work across five members:

1. Earthquake data ingestion and preprocessing — `src/fetch_quakes.py`
2. Housing data cleaning and feature engineering — `src/clean_houses.py`
3. Spatial integration — `src/spatial_join.py`
4. Exploratory data analysis and visualization — `notebooks/02_eda_and_visuals.ipynb`
5. Modeling, evaluation, and integration — `src/train_evaluate.py` and `notebooks/03_modeling_results.ipynb`

---

## Project references

- [Live Streamlit application](https://house-pricee-estimator.streamlit.app/)
- [USGS FDSN Event Web Service](https://earthquake.usgs.gov/fdsnws/event/1/)
- [Streamlit forms documentation](https://docs.streamlit.io/develop/api-reference/execution-flow/st.form)
- [scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [XGBoost parameter guide](https://xgboost.readthedocs.io/en/stable/parameter.html)

---

## A short version for a presentation

> We used the CRISP-DM process to turn a house-price question into a working machine learning demonstration. We cleaned King County sales data, enriched each property with spatial earthquake-proximity features from the USGS catalog, explored the combined dataset, and compared Linear Regression, Random Forest, and XGBoost. XGBoost had the best reported metrics on our held-out split, so we saved it in a preprocessing pipeline and deployed it with Streamlit. The result is an educational estimator; more validation and time-aware earthquake features are needed before making stronger claims or using it for high-stakes valuation.
