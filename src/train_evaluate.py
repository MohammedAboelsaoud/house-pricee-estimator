from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

DATA_PATH = "data/processed/houses_with_quakes.csv"
TARGET = "price"
DROP_COLS = ["id", "date", TARGET]


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    return {
        "Model": name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET]).copy()

    feature_cols = [
        col for col in df.columns
        if col not in DROP_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]

    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = Pipeline([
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

    results = [
        evaluate_model(name, pipe, X_train, y_train, X_test, y_test)
        for name, pipe in models.items()
    ]

    results_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True)

    print(f"Features used ({len(feature_cols)}): {feature_cols}\n")
    for row in results:
        print(f"=== {row['Model']} ===")
        print(f"RMSE : {row['RMSE']:,.2f}")
        print(f"MAE  : {row['MAE']:,.2f}")
        print(f"R2   : {row['R2']:.4f}\n")

    print("=== Comparison Summary (Sorted by Best RMSE) ===")
    print(results_df.to_string(index=False))

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "model_comparison.csv", index=False)
    print("\nSaved comparison table to: results/model_comparison.csv")

    if HAS_XGBOOST:
        best_model_name = results_df.iloc[0]["Model"]
        print(f"\nSelected Model for Phase 5: {best_model_name}")

        xgb_reg = models["XGBoost"].named_steps["regressor"]
        importances = pd.Series(xgb_reg.feature_importances_, index=feature_cols)
        top10 = importances.sort_values(ascending=False).head(10)
        print("\n=== Top 10 Most Important Features (XGBoost) ===")
        print(top10.to_string())
    else:
        print("\nNote: 'xgboost' is not installed yet. Install it with: pip install xgboost")


if __name__ == "__main__":
    main()