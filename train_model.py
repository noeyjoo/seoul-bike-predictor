"""train_model.py - Clean the data, compare regression models, tune the best, save it.

Run:  python train_model.py
Output: model.joblib, model_comparison.csv and charts in figures/
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/SeoulBikeData.csv"
MODEL_PATH = "model.joblib"
RANDOM_STATE = 42

COLUMNS = [
    "date", "rented", "hour", "temp", "humidity", "wind", "visibility",
    "dew_point", "solar", "rain", "snow", "season", "holiday", "functioning",
]

# The inputs the model uses. A user can easily type every one of these into the app.
FEATURES = ["hour", "month", "weekday", "is_holiday", "temp", "humidity", "wind", "rain", "snow"]
TARGET = "rented"


def load_and_clean(path=DATA_PATH):
    """Read the CSV, rename columns, drop closed hours, build the model inputs."""
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    df.columns = COLUMNS

    # Dates in this file look like 01/12/2017 (day/month/year)
    try:
        df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    except ValueError:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True)

    # Remove hours when the bike service was not running (rentals are always 0 then)
    closed = df["functioning"].astype(str).str.strip().str.lower().isin(["no", "nofunc"])
    print(f"Removing {closed.sum()} rows from non-functioning hours")
    df = df[~closed].copy()

    # New columns made from the date
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.weekday  # Monday = 0 ... Sunday = 6
    df["is_holiday"] = (df["holiday"].astype(str).str.strip().str.lower() == "holiday").astype(int)
    return df


def scores(model, X, y):
    """R2, RMSE and MAE of a trained model on some data."""
    pred = model.predict(X)
    return {
        "r2": r2_score(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": mean_absolute_error(y, pred),
    }


def main():
    os.makedirs("figures", exist_ok=True)

    # ---- 1. Data ----
    df = load_and_clean()
    print("Rows after cleaning:", len(df))
    X = df[FEATURES]
    y = df[TARGET]

    # Keep 20% of the rows hidden until the very end to test honestly
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print("Training rows:", len(X_train), "| Test rows:", len(X_test))

    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ---- 2. Compare several algorithms with default settings ----
    candidates = {
        "Linear Regression": Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        "Ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "KNN": Pipeline([("scale", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=5))]),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    rows = []
    for name, model in candidates.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=kfold, scoring="r2").mean()
        model.fit(X_train, y_train)
        test = scores(model, X_test, y_test)
        rows.append({"model": name, "stage": "default", "cv_r2": cv_r2,
                     "test_r2": test["r2"], "test_rmse": test["rmse"], "test_mae": test["mae"]})
        print(f"{name:20s} cv R2 = {cv_r2:.3f} | test R2 = {test['r2']:.3f}")

    # ---- 3. Tune the two tree-based models (hyperparameter search) ----
    searches = {
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [200, 400], "max_depth": [None, 15, 25],
             "min_samples_leaf": [1, 2, 4], "max_features": [0.6, 0.8, 1.0]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [200, 400, 600], "learning_rate": [0.03, 0.05, 0.1],
             "max_depth": [3, 4, 5], "subsample": [0.7, 0.85, 1.0]},
        ),
    }

    tuned = {}
    for name, (model, grid) in searches.items():
        print(f"\nTuning {name} ...")
        search = RandomizedSearchCV(model, grid, n_iter=10, cv=kfold, scoring="r2",
                                    random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        test = scores(best, X_test, y_test)
        tuned[name] = (best, search.best_score_)
        rows.append({"model": name, "stage": "tuned", "cv_r2": search.best_score_,
                     "test_r2": test["r2"], "test_rmse": test["rmse"], "test_mae": test["mae"]})
        print("Best settings:", search.best_params_)
        print(f"{name} tuned: cv R2 = {search.best_score_:.3f} | test R2 = {test['r2']:.3f}")

    # ---- 4. Pick the winner by cross-validation score (not by the test set) ----
    best_name = max(tuned, key=lambda n: tuned[n][1])
    best_model = tuned[best_name][0]
    final = scores(best_model, X_test, y_test)

    results = pd.DataFrame(rows).round(4)
    results.to_csv("model_comparison.csv", index=False)
    print("\n=== Model comparison (saved to model_comparison.csv) ===")
    print(results.to_string(index=False))

    print(f"\nFINAL MODEL: tuned {best_name}")
    print(f"Test R2   : {final['r2']:.3f}")
    print(f"Test RMSE : {final['rmse']:.1f} bikes")
    print(f"Test MAE  : {final['mae']:.1f} bikes")
    if final["r2"] >= 0.8:
        print("Goal reached: R2 is at least 0.8")
    else:
        print("WARNING: R2 is below 0.8. See the guide for what to try next.")

    # ---- 5. Charts for the report ----
    pred = best_model.predict(X_test)
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(y_test, pred, s=6, alpha=0.4)
    top = max(y_test.max(), pred.max())
    plt.plot([0, top], [0, top], "r--", label="perfect prediction")
    plt.xlabel("Actual rentals")
    plt.ylabel("Predicted rentals")
    plt.title(f"Actual vs predicted ({best_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/06_actual_vs_predicted.png", dpi=150)
    plt.close()

    importances = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(6, 4))
    importances.plot(kind="barh")
    plt.title("Which inputs matter most")
    plt.tight_layout()
    plt.savefig("figures/07_feature_importance.png", dpi=150)
    plt.close()
    print("\nFeature importance:")
    print(importances.sort_values(ascending=False).round(3).to_string())

    # ---- 6. Save the model to a file ----
    # The app needs the feature order and typical demand levels too, so we save them together.
    bundle = {
        "model": best_model,
        "features": FEATURES,
        "model_name": best_name,
        "test_r2": final["r2"],
        "test_rmse": final["rmse"],
        # demand at each percentile 0..100 of normal operating hours (used for the ride score)
        "demand_percentiles": np.percentile(y, np.arange(0, 101)).tolist(),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved the model to {MODEL_PATH}")


if __name__ == "__main__":
    main()