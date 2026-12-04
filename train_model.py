from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

DATA_PATH = Path("data/processed/houses_with_quakes.csv")
MODEL_PATH = Path("model.joblib")
TARGET = "price"
DROP_COLS = ["id", "date", TARGET]


def main():
    df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET]).copy()
    feature_cols = [
        col for col in df.columns
        if col not in DROP_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(df[feature_cols], df[TARGET])
    joblib.dump({"model": model, "feature_cols": feature_cols}, MODEL_PATH)
    print(f"Saved {MODEL_PATH} with {len(feature_cols)} features.")


if __name__ == "__main__":
    main()
