"""hypertune.py
Hyperparameter grid search for all models defined in model_v2.py.

Strategy
--------
* Data loading, feature engineering, and preprocessing are imported directly
  from model_v2 so there is a single source of truth.
* The same time-ordered 80 / 20 train / test split is used.
* Cross-validation inside GridSearchCV uses TimeSeriesSplit (n_splits=5) to
  respect the temporal ordering of observations.
* Negative RMSE (neg_root_mean_squared_error) is the scoring metric so that
  the best estimator minimises prediction error.
* Results are saved to hypertune_results/ inside the project directory.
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

# Re-use all shared data/pipeline helpers from model_v2.
from model_v2 import (
    FEATURE_COLS,
    TARGET_COL,
    TIME_COL,
    PROJECT_DIR,
    build_preprocessor,
    load_steam_subset,
    safe_model_name,
)

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------

RESULT_DIR = PROJECT_DIR / "hypertune_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Number of CV folds (time-series aware).
N_SPLITS = 5
SCORING = "neg_root_mean_squared_error"
N_JOBS = -1  # use all available cores

# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

PARAM_GRIDS: dict[str, tuple[object, dict]] = {
    "Ridge": (
        Ridge(),
        {
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0],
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
            "model__learning_rate": [0.01, 0.05, 0.1, 0.3],
            "model__max_depth": [3, 4, 6, 8],
            "model__subsample": [0.7, 0.8, 1.0],
            "model__colsample_bytree": [0.7, 0.8, 1.0],
        },
    ),
    "SVM": (
        SVR(),
        {
            "model__kernel": ["rbf", "linear"],
            "model__C": [0.1, 1.0, 10.0, 100.0],
            "model__gamma": ["scale", "auto"],
            "model__epsilon": [0.05, 0.1, 0.5],
        },
    ),
}


# ---------------------------------------------------------------------------
# Helper: evaluate on test set
# ---------------------------------------------------------------------------

def evaluate(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    return {
        "model": name,
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "r2": round(r2_score(y_test, y_pred), 4),
    }


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load data and apply the same 80 / 20 time-ordered split as model_v2.
    # ------------------------------------------------------------------
    print("Loading data …")
    df = load_steam_subset()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(float)

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Train rows : {len(X_train)}")
    print(f"Test rows  : {len(X_test)}")

    # ------------------------------------------------------------------
    # 2. Build the shared preprocessing step (fitted knowledge comes
    #    from the full training split, not just a CV fold, so we pass
    #    the full df to infer column types).
    # ------------------------------------------------------------------
    preprocessor = build_preprocessor(df)

    # ------------------------------------------------------------------
    # 3. Time-series-aware cross-validation splitter.
    # ------------------------------------------------------------------
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    # ------------------------------------------------------------------
    # 4. Grid search for each model.
    # ------------------------------------------------------------------
    summary_rows: list[dict] = []
    cv_detail_rows: list[dict] = []
    best_pipelines: dict[str, Pipeline] = {}

    for model_name, (estimator, param_grid) in PARAM_GRIDS.items():
        print(f"\n{'='*60}")
        print(f"Grid search: {model_name}")
        total_fits = (
            np.prod([len(v) for v in param_grid.values()]) * N_SPLITS
        )
        print(f"  Combinations : {total_fits // N_SPLITS}  |  Total fits : {total_fits}")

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
            refit=True,           # refit best params on full X_train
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

        # Evaluate on held-out test set.
        test_metrics = evaluate(model_name, search.best_estimator_, X_test, y_test)
        print(f"  Test MAE={test_metrics['mae']}  RMSE={test_metrics['rmse']}  R²={test_metrics['r2']}")

        best_pipelines[model_name] = search.best_estimator_

        summary_rows.append(
            {
                "model": model_name,
                "best_cv_rmse": best_cv_rmse,
                **{f"best_{k}": v for k, v in best_params_clean.items()},
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
            }
        )

        # Save per-fold CV detail for this model.
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results.insert(0, "model", model_name)
        cv_results.to_csv(
            RESULT_DIR / f"{safe_model_name(model_name)}_cv_results.csv",
            index=False,
        )

        # Collect mean CV RMSE for every parameter combination.
        # param_grid keys are already like "model__alpha", so the
        # GridSearchCV cv_results_ column is "param_model__alpha" (one prefix).
        for i, row in cv_results.iterrows():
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

    # ------------------------------------------------------------------
    # 5. Save consolidated outputs.
    # ------------------------------------------------------------------

    # a) Summary table (one row per model).
    summary_df = pd.DataFrame(summary_rows).sort_values("test_rmse")
    summary_path = RESULT_DIR / "hypertune_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n\nSummary saved → {summary_path}")

    # b) All CV combination results.
    cv_all_path = RESULT_DIR / "hypertune_all_cv_results.csv"
    pd.DataFrame(cv_detail_rows).to_csv(cv_all_path, index=False)
    print(f"All CV results saved → {cv_all_path}")

    # c) Best test predictions.
    pred_records = {}
    for model_name, pipeline in best_pipelines.items():
        pred_records[f"{model_name}_pred"] = pipeline.predict(X_test)

    test_df = df.iloc[split_idx:].copy()
    pred_df = test_df[[TIME_COL, TARGET_COL]].copy()
    for col, vals in pred_records.items():
        pred_df[col] = vals
    pred_path = RESULT_DIR / "hypertune_test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"Test predictions saved → {pred_path}")

    # d) JSON summary with best params and metrics.
    json_summary = {
        "cv_strategy": f"TimeSeriesSplit(n_splits={N_SPLITS})",
        "scoring": SCORING,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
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
        model_entry["test_mae"] = row["test_mae"]
        model_entry["test_rmse"] = row["test_rmse"]
        model_entry["test_r2"] = row["test_r2"]
        json_summary["models"].append(model_entry)

    json_path = RESULT_DIR / "hypertune_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_summary, f, ensure_ascii=False, indent=2)
    print(f"JSON summary saved → {json_path}")

    # ------------------------------------------------------------------
    # 6. Print final comparison table.
    # ------------------------------------------------------------------
    print("\n\nFinal comparison (sorted by test RMSE):")
    print(summary_df[["model", "best_cv_rmse", "test_mae", "test_rmse", "test_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
