from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
DATA_PATH = Path("open-play-1.1.0/data/raw/clean/modeling_dataset.csv.gz")
OUTPUT_DIR = Path("model_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
TARGET_COL = "affective_valence"
TIME_COL = "survey_ts"

FEATURE_COLS = [
    "session_count_24h",
    "steam_minutes_24h",
    "steam_unique_games_24h",
    "max_session_length_24h",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS_CV = 5


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------
def load_modeling_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, compression="gzip")
    return df


def prepare_steam_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = [TIME_COL, TARGET_COL] + FEATURE_COLS
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    out = df[required_cols].copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL], utc=True, errors="coerce")

    # Keep rows with valid time and target; use only rows with Steam features present
    out = out.dropna(subset=[TIME_COL, TARGET_COL] + FEATURE_COLS).copy()

    # Sort by time for ordered split
    out = out.sort_values(TIME_COL).reset_index(drop=True)
    return out


def time_ordered_split(df: pd.DataFrame, test_size: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def build_ridge_pipeline(feature_cols: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols),
        ],
        remainder="drop",
    )

    model = Ridge(alpha=1.0)

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipe


def build_rf_pipeline(feature_cols: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols),
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipe


def evaluate_cv(model: Pipeline, X: pd.DataFrame, y: pd.Series, model_name: str) -> dict:
    cv = KFold(n_splits=N_SPLITS_CV, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    summary = {
        "model": model_name,
        "cv_mae_mean": float(-np.mean(cv_results["test_mae"])),
        "cv_mae_std": float(np.std(-cv_results["test_mae"])),
        "cv_rmse_mean": float(-np.mean(cv_results["test_rmse"])),
        "cv_rmse_std": float(np.std(-cv_results["test_rmse"])),
        "cv_r2_mean": float(np.mean(cv_results["test_r2"])),
        "cv_r2_std": float(np.std(cv_results["test_r2"])),
    }
    return summary


def evaluate_test(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> tuple[dict, np.ndarray]:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    result = {
        "model": model_name,
        "test_mae": float(mean_absolute_error(y_test, preds)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "test_r2": float(r2_score(y_test, preds)),
    }
    return result, preds


def extract_ridge_coefficients(model: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    ridge = model.named_steps["model"]
    coefs = ridge.coef_

    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    }).sort_values("abs_coefficient", ascending=False)

    return coef_df.reset_index(drop=True)


def extract_rf_importance(model: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    rf = model.named_steps["model"]
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)

    return importance_df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    print("Loading modeling dataset...")
    df = load_modeling_data(DATA_PATH)
    print(f"Raw dataset shape: {df.shape}")

    print("Preparing Steam-only modeling data...")
    steam_df = prepare_steam_dataset(df)
    print(f"Steam-only usable rows: {len(steam_df):,}")

    train_df, test_df = time_ordered_split(steam_df, test_size=TEST_SIZE)
    print(f"Train rows: {len(train_df):,}")
    print(f"Test rows: {len(test_df):,}")
    print(f"Train time range: {train_df[TIME_COL].min()} -> {train_df[TIME_COL].max()}")
    print(f"Test time range:  {test_df[TIME_COL].min()} -> {test_df[TIME_COL].max()}")

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    ridge_pipe = build_ridge_pipeline(FEATURE_COLS)
    rf_pipe = build_rf_pipeline(FEATURE_COLS)

    print("\nRunning 5-fold CV on training set...")
    ridge_cv = evaluate_cv(ridge_pipe, X_train, y_train, "Ridge")
    rf_cv = evaluate_cv(rf_pipe, X_train, y_train, "RandomForest")

    print("Ridge CV:", ridge_cv)
    print("Random Forest CV:", rf_cv)

    print("\nTraining final models and evaluating on test set...")
    ridge_test, ridge_preds = evaluate_test(ridge_pipe, X_train, y_train, X_test, y_test, "Ridge")
    rf_test, rf_preds = evaluate_test(rf_pipe, X_train, y_train, X_test, y_test, "RandomForest")

    print("Ridge Test:", ridge_test)
    print("Random Forest Test:", rf_test)

    # Refit for interpretability extraction
    ridge_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    ridge_coef_df = extract_ridge_coefficients(ridge_pipe, FEATURE_COLS)
    rf_importance_df = extract_rf_importance(rf_pipe, FEATURE_COLS)

    print("\nRidge coefficients:")
    print(ridge_coef_df)

    print("\nRandom Forest feature importance:")
    print(rf_importance_df)

    # Save predictions
    pred_df = test_df[[TIME_COL, TARGET_COL]].copy()
    pred_df["ridge_pred"] = ridge_preds
    pred_df["rf_pred"] = rf_preds
    pred_df.to_csv(OUTPUT_DIR / "steam_test_predictions.csv", index=False)

    # Save feature importance / coefficients
    ridge_coef_df.to_csv(OUTPUT_DIR / "ridge_coefficients.csv", index=False)
    rf_importance_df.to_csv(OUTPUT_DIR / "rf_feature_importance.csv", index=False)

    # Save metric summary
    summary = {
        "data": {
            "raw_rows": int(len(df)),
            "steam_usable_rows": int(len(steam_df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "time_col": TIME_COL,
            "split_method": "time-ordered 80/20",
            "cv_method": "5-fold CV on training set",
        },
        "cv_results": {
            "Ridge": ridge_cv,
            "RandomForest": rf_cv,
        },
        "test_results": {
            "Ridge": ridge_test,
            "RandomForest": rf_test,
        },
    }

    with open(OUTPUT_DIR / "model_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / 'steam_test_predictions.csv'}")
    print(f"- {OUTPUT_DIR / 'ridge_coefficients.csv'}")
    print(f"- {OUTPUT_DIR / 'rf_feature_importance.csv'}")
    print(f"- {OUTPUT_DIR / 'model_summary.json'}")


if __name__ == "__main__":
    main()