"""hypertune.py
Hyperparameter grid search for all models defined in model_v2.py.
Strategy
* Data loading, feature engineering, and preprocessing are imported directly
  from model_v2 so there is a single source of truth.
* The same time-ordered 80 / 20 train / test split is used.
* Cross-validation inside GridSearchCV uses TimeSeriesSplit (n_splits=5) to
  respect the temporal ordering of observations.
* Negative RMSE (neg_root_mean_squared_error) is the scoring metric so that
  the best estimator minimises prediction error.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from model_v2 import (
    FEATURE_COLS,
    TARGET_COL,
    TIME_COL,
    PROJECT_DIR,
    build_preprocessor,
    load_steam_subset,
    safe_model_name,
)

RESULT_DIR = PROJECT_DIR / "hypertune_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
N_SPLITS = 5
SCORING = "neg_root_mean_squared_error"
N_JOBS = -1  # use all available cores
PARAM_GRIDS: dict[str, tuple[object, dict]] = {
    "Ridge": (
        Ridge(),
        {
            "model__alpha": [0.1, 1.0, 10.0, 50.0],
        },
    ),
    "RandomForest": (
        RandomForestRegressor(random_state=42, n_jobs=N_JOBS),
        {
            "model__n_estimators": [100, 300, 500],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": [1, 5, 10],
            "model__max_features": ["sqrt", 0.5, 1.0],
        },
    ),
    "XGBoost": (
        XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=N_JOBS,
        ),
        {
            "model__n_estimators": [100, 300, 500],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 4, 6, 8],
            "model__subsample": [0.7, 0.8, 1.0],
            "model__colsample_bytree": [0.7, 0.8, 1.0],
        },
    ),
    "SVM": (
        SVR(),
        {
            "model__kernel": ["rbf", "linear"],
            "model__C": [1.0, 10.0, 100.0],
            "model__gamma": ["scale", "auto"],
            "model__epsilon": [0.05, 0.1, 0.5],
        },
    ),
}

def main() -> None:
    # Load data and keep the same 80 / 20 time-ordered split.
    # Only the training split is used for hyperparameter tuning.
    print("Loading data …")
    df = load_steam_subset()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(float)

    split_idx = int(len(df) * 0.8)
    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]

    print(f"Total rows : {len(df)}")
    print(f"Train rows : {len(X_train)}")
    print("Test split is held out and not used in this tuning script.")

    preprocessor = build_preprocessor(df)
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    summary_rows: list[dict] = []
    cv_detail_rows: list[dict] = []

    for model_name, (estimator, param_grid) in PARAM_GRIDS.items():
        print(f"\n{'=' * 60}")
        print(f"Grid search: {model_name}")
        n_combinations = np.prod([len(v) for v in param_grid.values()])
        total_fits = n_combinations * N_SPLITS
        print(f"  Combinations : {n_combinations}")
        print(f"  Total fits   : {total_fits}")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=SCORING,
            cv=tscv,
            n_jobs=N_JOBS,
            refit=True,
            verbose=1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        best_params_clean = {
            k.replace("model__", ""): v
            for k, v in search.best_params_.items()
        }
        best_cv_rmse = round(-search.best_score_, 4)
        print(f"  Best CV RMSE : {best_cv_rmse}")
        print(f"  Best params  : {best_params_clean}")
        summary_rows.append(
            {
                "model": model_name,
                "best_cv_rmse": best_cv_rmse,
                **{f"best_{k}": v for k, v in best_params_clean.items()},
            }
        )
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.insert(0, "model", model_name)
        cv_results.to_csv(
            RESULT_DIR / f"{safe_model_name(model_name)}_cv_results.csv",
            index=False,
        )
        for _, row in cv_results.iterrows():
            params_clean = {
                k.replace("model__", ""): row[f"param_{k}"]
                for k in param_grid
            }
            cv_detail_rows.append(
                {
                    "model": model_name,
                    "cv_mean_rmse": round(-row["mean_test_score"], 4),
                    "cv_std_rmse": round(row["std_test_score"], 4),
                    **params_clean,
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values("best_cv_rmse")
    summary_path = RESULT_DIR / "hypertune_training_only_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    cv_all_path = RESULT_DIR / "hypertune_training_only_all_cv_results.csv"
    pd.DataFrame(cv_detail_rows).to_csv(cv_all_path, index=False)
    json_summary = {
        "cv_strategy": f"TimeSeriesSplit(n_splits={N_SPLITS})",
        "scoring": SCORING,
        "note": "Hyperparameter tuning was conducted on the training split only. The held-out test set was not used in this script.",
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "models": [],
    }
    for row in summary_rows:
        model_entry: dict = {"model": row["model"]}

        best_params_entry = {
            k.replace("best_", ""): v
            for k, v in row.items()
            if k.startswith("best_") and k != "best_cv_rmse"
        }

        model_entry["best_params"] = best_params_entry
        model_entry["best_cv_rmse"] = row["best_cv_rmse"]
        json_summary["models"].append(model_entry)
    json_path = RESULT_DIR / "hypertune_training_only_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved → {summary_path}")
    print(f"All CV results saved → {cv_all_path}")
    print(f"JSON summary saved → {json_path}")
    print("\nBest hyperparameter configurations:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

