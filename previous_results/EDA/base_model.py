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
import matplotlib.pyplot as plt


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

def make_error_analysis(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    ridge_preds: np.ndarray,
    rf_preds: np.ndarray,
    feature_cols: list[str],
    output_dir: Path,
) -> None:
    #Create residual-based error analysis tables and plots.
    error_df = test_df.copy()
    # True and predicted values
    error_df["y_true"] = y_test.values
    error_df["ridge_pred"] = ridge_preds
    error_df["rf_pred"] = rf_preds
    # Residual = actual - predicted
    # Positive residual: model under-predicted
    # Negative residual: model over-predicted
    error_df["ridge_residual"] = error_df["y_true"] - error_df["ridge_pred"]
    error_df["rf_residual"] = error_df["y_true"] - error_df["rf_pred"]
    error_df["ridge_abs_error"] = error_df["ridge_residual"].abs()
    error_df["rf_abs_error"] = error_df["rf_residual"].abs()
    # Save full error table
    error_cols = [
        TIME_COL,
        TARGET_COL,
        "y_true",
        "ridge_pred",
        "rf_pred",
        "ridge_residual",
        "rf_residual",
        "ridge_abs_error",
        "rf_abs_error",
    ] + feature_cols
    error_cols = [col for col in error_cols if col in error_df.columns]
    error_df[error_cols].to_csv(
        output_dir / "error_analysis_test_set.csv",
        index=False,
    )
    # Error summary table
    error_summary = pd.DataFrame(
        {
            "model": ["Ridge", "RandomForest"],
            "mean_residual": [
                error_df["ridge_residual"].mean(),
                error_df["rf_residual"].mean(),
            ],
            "median_residual": [
                error_df["ridge_residual"].median(),
                error_df["rf_residual"].median(),
            ],
            "mean_absolute_error": [
                error_df["ridge_abs_error"].mean(),
                error_df["rf_abs_error"].mean(),
            ],
            "median_absolute_error": [
                error_df["ridge_abs_error"].median(),
                error_df["rf_abs_error"].median(),
            ],
            "residual_std": [
                error_df["ridge_residual"].std(),
                error_df["rf_residual"].std(),
            ],
            "min_residual": [
                error_df["ridge_residual"].min(),
                error_df["rf_residual"].min(),
            ],
            "max_residual": [
                error_df["ridge_residual"].max(),
                error_df["rf_residual"].max(),
            ],
        }
    )

    error_summary.to_csv(
        output_dir / "error_summary.csv",
        index=False,
    )
    # Error by target range
    error_df["valence_bin"] = pd.cut(
        error_df["y_true"],
        bins=[0, 30, 70, 100],
        labels=["low_valence_0_30", "mid_valence_30_70", "high_valence_70_100"],
        include_lowest=True,
    )

    error_by_valence = (
        error_df.groupby("valence_bin", observed=False)
        .agg(
            n=("y_true", "size"),
            y_true_mean=("y_true", "mean"),
            ridge_pred_mean=("ridge_pred", "mean"),
            ridge_mean_residual=("ridge_residual", "mean"),
            ridge_mae=("ridge_abs_error", "mean"),
            rf_pred_mean=("rf_pred", "mean"),
            rf_mean_residual=("rf_residual", "mean"),
            rf_mae=("rf_abs_error", "mean"),
        )
        .reset_index()
    )

    error_by_valence.to_csv(
        output_dir / "error_by_valence_bin.csv",
        index=False,
    )

    # Error by gameplay feature level
   
    feature_error_tables = []
    for feature in feature_cols:
        if feature not in error_df.columns:
            continue

        # qcut may fail if too many duplicate values, so duplicates="drop"
        try:
            error_df[f"{feature}_bin"] = pd.qcut(
                error_df[feature],
                q=4,
                duplicates="drop",
            )
        except ValueError:
            continue

        feature_table = (
            error_df.groupby(f"{feature}_bin", observed=False)
            .agg(
                n=("y_true", "size"),
                feature_mean=(feature, "mean"),
                y_true_mean=("y_true", "mean"),
                ridge_mae=("ridge_abs_error", "mean"),
                ridge_mean_residual=("ridge_residual", "mean"),
                rf_mae=("rf_abs_error", "mean"),
                rf_mean_residual=("rf_residual", "mean"),
            )
            .reset_index()
        )

        feature_table.insert(0, "feature", feature)
        feature_table.rename(columns={f"{feature}_bin": "feature_bin"}, inplace=True)
        feature_error_tables.append(feature_table)

    if feature_error_tables:
        feature_error_df = pd.concat(feature_error_tables, ignore_index=True)
        feature_error_df.to_csv(
            output_dir / "error_by_feature_bins.csv",
            index=False,
        )

    # Plots
    # Actual vs predicted
    for model_name, pred_col in [
        ("ridge", "ridge_pred"),
        ("random_forest", "rf_pred"),
    ]:
        plt.figure(figsize=(7, 5))
        plt.scatter(error_df["y_true"], error_df[pred_col], alpha=0.4)
        plt.xlabel("Actual affective_valence")
        plt.ylabel("Predicted affective_valence")
        plt.title(f"Actual vs Predicted: {model_name}")
        plt.savefig(output_dir / f"{model_name}_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
        plt.close()
    # Residual vs actual target
    for model_name, residual_col in [
        ("ridge", "ridge_residual"),
        ("random_forest", "rf_residual"),
    ]:
        plt.figure(figsize=(7, 5))
        plt.scatter(error_df["y_true"], error_df[residual_col], alpha=0.4)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Actual affective_valence")
        plt.ylabel("Residual (actual - predicted)")
        plt.title(f"Residual vs Actual Target: {model_name}")
        plt.savefig(output_dir / f"{model_name}_residual_vs_actual.png", dpi=300, bbox_inches="tight")
        plt.close()
    # Residual distribution
    for model_name, residual_col in [
        ("ridge", "ridge_residual"),
        ("random_forest", "rf_residual"),
    ]:
        plt.figure(figsize=(7, 5))
        plt.hist(error_df[residual_col].dropna(), bins=30)
        plt.axvline(0, linestyle="--")
        plt.xlabel("Residual (actual - predicted)")
        plt.ylabel("Count")
        plt.title(f"Residual Distribution: {model_name}")
        plt.savefig(output_dir / f"{model_name}_residual_distribution.png", dpi=300, bbox_inches="tight")
        plt.close()
    # Absolute error over time
    if TIME_COL in error_df.columns:
        error_df[TIME_COL] = pd.to_datetime(error_df[TIME_COL], utc=True, errors="coerce")
        time_error_df = error_df.sort_values(TIME_COL)

        for model_name, abs_error_col in [
            ("ridge", "ridge_abs_error"),
            ("random_forest", "rf_abs_error"),
        ]:
            plt.figure(figsize=(8, 5))
            plt.scatter(time_error_df[TIME_COL], time_error_df[abs_error_col], alpha=0.4)
            plt.xlabel("Survey timestamp")
            plt.ylabel("Absolute error")
            plt.title(f"Absolute Error Over Time: {model_name}")
            plt.xticks(rotation=45)
            plt.savefig(output_dir / f"{model_name}_absolute_error_over_time.png", dpi=300, bbox_inches="tight")
            plt.close()
    # Feature vs absolute error
    for feature in feature_cols:
        if feature not in error_df.columns:
            continue

        for model_name, abs_error_col in [
            ("ridge", "ridge_abs_error"),
            ("random_forest", "rf_abs_error"),
        ]:
            plt.figure(figsize=(7, 5))
            plt.scatter(error_df[feature], error_df[abs_error_col], alpha=0.4)
            plt.xlabel(feature)
            plt.ylabel("Absolute error")
            plt.title(f"{feature} vs Absolute Error: {model_name}")
            plt.savefig(output_dir / f"{model_name}_{feature}_vs_absolute_error.png", dpi=300, bbox_inches="tight")
            plt.close()

    print("\nSaved error analysis outputs:")
    print(f"- {output_dir / 'error_analysis_test_set.csv'}")
    print(f"- {output_dir / 'error_summary.csv'}")
    print(f"- {output_dir / 'error_by_valence_bin.csv'}")

    if feature_error_tables:
        print(f"- {output_dir / 'error_by_feature_bins.csv'}")
    else:
        print("- error_by_feature_bins.csv was not created because feature binning failed or features had too few unique values")

    print("- residual and error diagnostic plots saved as PNG files")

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

    make_error_analysis(
    test_df=test_df,
    y_test=y_test,
    ridge_preds=ridge_preds,
    rf_preds=rf_preds,
    feature_cols=FEATURE_COLS,
    output_dir=OUTPUT_DIR,
)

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
    print(y_train.mean())
    print(ridge_coef_df)
    print(np.std(ridge_preds))


if __name__ == "__main__":
    main()