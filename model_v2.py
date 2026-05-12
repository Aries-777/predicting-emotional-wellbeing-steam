from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor



PROJECT_DIR = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "raw" / "clean"
DATA_PATH = CLEAN_DIR / "modeling_dataset_V2.csv.gz"

RESULT_DIR = PROJECT_DIR / "modeling_results_v2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "affective_valence"

STEAM_FEATURES = [
    "session_count_24h",
    "steam_minutes_24h",
    "steam_unique_games_24h",
    "max_session_length_24h",
]

DEMOGRAPHIC_FEATURES = [
    "age",
    "gender",
    "edu_level",
    "employment",
]

CONTEXTUAL_FEATURES = [
    "played24hr",
    "social_gaming_4",
    "social_gaming_5",
    "social_gaming_6",
    "social_gaming_7",
    "had_stress",
    "sleep_diary_quality",
]

FEATURE_COLS = DEMOGRAPHIC_FEATURES + CONTEXTUAL_FEATURES + STEAM_FEATURES


def load_steam_subset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    if "survey_ts" in df.columns:
        df["survey_ts"] = pd.to_datetime(df["survey_ts"], utc=True, errors="coerce")

    missing_cols = [col for col in [TARGET_COL] + FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    # Steam subset: keep rows where Steam aggregated features exist.
    # This keeps both gameplay > 0 and valid zero-gameplay rows if they are present.
    df = df.dropna(subset=STEAM_FEATURES, how="all").copy()

    # Need target for supervised learning.
    df = df.dropna(subset=[TARGET_COL]).copy()

    # Optional: sort by time for time-ordered split.
    if "survey_ts" in df.columns:
        df = df.sort_values("survey_ts").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    return df


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [
        col for col in FEATURE_COLS
        if pd.api.types.is_numeric_dtype(df[col])
    ]

    categorical_features = [
        col for col in FEATURE_COLS
        if col not in numeric_features
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor
def extract_ridge_coefficients(model: Pipeline) -> pd.DataFrame:
    feature_names = get_transformed_feature_names(model)
    ridge = model.named_steps["model"]

    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": ridge.coef_,
            "abs_coefficient": np.abs(ridge.coef_),
        }
    ).sort_values("abs_coefficient", ascending=False)

    return coef_df.reset_index(drop=True)


def extract_tree_importance(model: Pipeline, model_name: str) -> pd.DataFrame:
    feature_names = get_transformed_feature_names(model)
    tree_model = model.named_steps["model"]

    importance_df = pd.DataFrame(
        {
            "model": model_name,
            "feature": feature_names,
            "importance": tree_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    return importance_df.reset_index(drop=True)

def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    return [name.replace("numeric__", "").replace("categorical__", "") for name in feature_names]

def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float | str]:
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return {
        "model": name,
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(r2_score(y_test, y_pred), 4),
    }

def make_error_analysis(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    feature_cols: list[str],
    output_dir: Path,
) -> None:
    error_df = test_df.copy()
    error_df["y_true"] = y_test.values

    for model_name, preds in predictions.items():
        pred_col = f"{model_name}_pred"
        residual_col = f"{model_name}_residual"
        abs_error_col = f"{model_name}_abs_error"

        error_df[pred_col] = preds
        error_df[residual_col] = error_df["y_true"] - error_df[pred_col]
        error_df[abs_error_col] = error_df[residual_col].abs()

    error_cols = [TIME_COL, TARGET_COL, "y_true"]

    for model_name in predictions:
        error_cols.extend(
            [
                f"{model_name}_pred",
                f"{model_name}_residual",
                f"{model_name}_abs_error",
            ]
        )

    error_cols += feature_cols
    error_cols = [col for col in error_cols if col in error_df.columns]

    error_df[error_cols].to_csv(
        output_dir / "error_analysis_test_set.csv",
        index=False,
    )

    error_summary_rows = []

    for model_name in predictions:
        residual_col = f"{model_name}_residual"
        abs_error_col = f"{model_name}_abs_error"

        error_summary_rows.append(
            {
                "model": model_name,
                "mean_residual": error_df[residual_col].mean(),
                "median_residual": error_df[residual_col].median(),
                "mean_absolute_error": error_df[abs_error_col].mean(),
                "median_absolute_error": error_df[abs_error_col].median(),
                "residual_std": error_df[residual_col].std(),
                "min_residual": error_df[residual_col].min(),
                "max_residual": error_df[residual_col].max(),
            }
        )

    error_summary = pd.DataFrame(error_summary_rows)
    error_summary.to_csv(output_dir / "error_summary.csv", index=False)

    error_df["valence_bin"] = pd.cut(
        error_df["y_true"],
        bins=[0, 30, 70, 100],
        labels=["low_valence_0_30", "mid_valence_30_70", "high_valence_70_100"],
        include_lowest=True,
    )

    agg_dict = {
        "n": ("y_true", "size"),
        "y_true_mean": ("y_true", "mean"),
    }

    for model_name in predictions:
        agg_dict[f"{model_name}_pred_mean"] = (f"{model_name}_pred", "mean")
        agg_dict[f"{model_name}_mean_residual"] = (f"{model_name}_residual", "mean")
        agg_dict[f"{model_name}_mae"] = (f"{model_name}_abs_error", "mean")

    error_by_valence = (
        error_df.groupby("valence_bin", observed=False)
        .agg(**agg_dict)
        .reset_index()
    )

    error_by_valence.to_csv(
        output_dir / "error_by_valence_bin.csv",
        index=False,
    )

    numeric_feature_cols = [
        col for col in feature_cols
        if col in error_df.columns and pd.api.types.is_numeric_dtype(error_df[col])
    ]

    feature_error_tables = []

    for feature in numeric_feature_cols:
        try:
            error_df[f"{feature}_bin"] = pd.qcut(
                error_df[feature],
                q=4,
                duplicates="drop",
            )
        except ValueError:
            continue

        feature_agg = {
            "n": ("y_true", "size"),
            "feature_mean": (feature, "mean"),
            "y_true_mean": ("y_true", "mean"),
        }

        for model_name in predictions:
            feature_agg[f"{model_name}_mae"] = (f"{model_name}_abs_error", "mean")
            feature_agg[f"{model_name}_mean_residual"] = (
                f"{model_name}_residual",
                "mean",
            )

        feature_table = (
            error_df.groupby(f"{feature}_bin", observed=False)
            .agg(**feature_agg)
            .reset_index()
        )

        feature_table.insert(0, "feature", feature)
        feature_table.rename(columns={f"{feature}_bin": "feature_bin"}, inplace=True)
        feature_error_tables.append(feature_table)

    if feature_error_tables:
        pd.concat(feature_error_tables, ignore_index=True).to_csv(
            output_dir / "error_by_feature_bins.csv",
            index=False,
        )

    for model_name in predictions:
        pred_col = f"{model_name}_pred"
        residual_col = f"{model_name}_residual"
        abs_error_col = f"{model_name}_abs_error"

        plt.figure(figsize=(7, 5))
        plt.scatter(error_df["y_true"], error_df[pred_col], alpha=0.4)
        plt.xlabel("Actual affective_valence")
        plt.ylabel("Predicted affective_valence")
        plt.title(f"Actual vs Predicted: {model_name}")
        plt.savefig(
            output_dir / f"{model_name}_actual_vs_predicted.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.scatter(error_df["y_true"], error_df[residual_col], alpha=0.4)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Actual affective_valence")
        plt.ylabel("Residual (actual - predicted)")
        plt.title(f"Residual vs Actual Target: {model_name}")
        plt.savefig(
            output_dir / f"{model_name}_residual_vs_actual.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.hist(error_df[residual_col].dropna(), bins=30)
        plt.axvline(0, linestyle="--")
        plt.xlabel("Residual (actual - predicted)")
        plt.ylabel("Count")
        plt.title(f"Residual Distribution: {model_name}")
        plt.savefig(
            output_dir / f"{model_name}_residual_distribution.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    if TIME_COL in error_df.columns:
        error_df[TIME_COL] = pd.to_datetime(error_df[TIME_COL], utc=True, errors="coerce")
        time_error_df = error_df.sort_values(TIME_COL)

        for model_name in predictions:
            abs_error_col = f"{model_name}_abs_error"

            plt.figure(figsize=(8, 5))
            plt.scatter(time_error_df[TIME_COL], time_error_df[abs_error_col], alpha=0.4)
            plt.xlabel("Survey timestamp")
            plt.ylabel("Absolute error")
            plt.title(f"Absolute Error Over Time: {model_name}")
            plt.xticks(rotation=45)
            plt.savefig(
                output_dir / f"{model_name}_absolute_error_over_time.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

    for feature in numeric_feature_cols:
        for model_name in predictions:
            abs_error_col = f"{model_name}_abs_error"

            plt.figure(figsize=(7, 5))
            plt.scatter(error_df[feature], error_df[abs_error_col], alpha=0.4)
            plt.xlabel(feature)
            plt.ylabel("Absolute error")
            plt.title(f"{feature} vs Absolute Error: {model_name}")
            plt.savefig(
                output_dir / f"{model_name}_{feature}_vs_absolute_error.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()
            
def main() -> None:
    df = load_steam_subset()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(float)

    split_idx = int(len(df) * 0.8)

    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    preprocessor = build_preprocessor(df)

    models = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)

        result = evaluate_model(name, pipeline, X_test, y_test)
        results.append(result)

    results_df = pd.DataFrame(results).sort_values("rmse")

    output_path = RESULT_DIR / "steam_subset_model_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nDataset shape:", df.shape)
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("\nModel results:")
    print(results_df)
    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()