from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "modeling_steam.csv.gz"
RESULT_DIR = PROJECT_DIR / "gender_subgroup_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "affective_valence"
TIME_COL = "survey_ts"

STEAM_FEATURES = [
    "session_count_24h",
    "steam_minutes_24h",
    "steam_unique_games_24h",
]
DEMOGRAPHIC_FEATURES = [
    "age",
    "gender",
    "ethnicity",
    "edu_level",
    "marital_status",
    "employment",
]
CONTEXTUAL_FEATURES = [
    "played24hr",
    "had_stress",
    "sleep_diary_quality",
    "sleep_diary_day_type",
    "social_gaming_4",
    "social_gaming_5",
    "social_gaming_6",
    "social_gaming_7",
]
FEATURE_COLS = DEMOGRAPHIC_FEATURES + CONTEXTUAL_FEATURES + STEAM_FEATURES
REQUIRED_COLS = ["pid", TIME_COL, TARGET_COL, *FEATURE_COLS]


def pretty_feature_name(name: str) -> str:
    return str(name).replace("_", " ")


def save_performance_table_plot(perf_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = perf_df.copy()
    for col in ["mae", "rmse", "r2"]:
        if col in plot_df.columns:
            plot_df[col] = plot_df[col].map(lambda x: f"{x:.3f}")

    ordered_cols = ["group", "model", "train_rows", "test_rows", "mae", "rmse", "r2"]
    ordered_cols = [col for col in ordered_cols if col in plot_df.columns]
    plot_df = plot_df[ordered_cols]

    fig, ax = plt.subplots(figsize=(10, 2 + 0.5 * len(plot_df)))
    ax.axis("off")
    table = ax.table(
        cellText=plot_df.values.tolist(),
        colLabels=plot_df.columns.tolist(),
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.3)
    plt.title("Gender Subgroup Model Performance", pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

def get_original_feature(feature_name: str) -> str:
    """
    Convert one-hot encoded feature names back to their original feature name.
    """
    categorical_features = {
        "sleep_diary_quality",
        "sleep_diary_day_type",
        "gender",
        "ethnicity",
        "edu_level",
        "marital_status",
        "employment",
    }

    for col in categorical_features:
        if feature_name.startswith(col + "_"):
            return col

    return feature_name


def save_top10_importance_comparison_plot(
    group_importance: dict[str, pd.DataFrame],
    model_name: str,
    output_path: Path,
) -> None:
    top_frames = []
    for group_name, df in group_importance.items():
        df = df.copy()
        df["feature"] = df["feature"].apply(get_original_feature)

        df = (
            df.groupby("feature", as_index=False)["importance"]
            .sum()
        )
        top = (
            df.sort_values("importance", ascending=False)
            .head(10)
            .copy()
            )

        top["group"] = group_name
        top_frames.append(top)

    combined = pd.concat(top_frames, ignore_index=True)
    feature_order = (
        combined.groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=True)["feature"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    bar_h = 0.35
    y_positions = np.arange(len(feature_order))

    man_vals = []
    woman_vals = []
    for feat in feature_order:
        man_match = combined[(combined["group"] == "man") & (combined["feature"] == feat)]
        woman_match = combined[(combined["group"] == "woman") & (combined["feature"] == feat)]
        man_vals.append(float(man_match["importance"].iloc[0]) if not man_match.empty else 0.0)
        woman_vals.append(float(woman_match["importance"].iloc[0]) if not woman_match.empty else 0.0)

    man_bars = ax.barh(y_positions - bar_h / 2, man_vals, height=bar_h, label="man")
    woman_bars = ax.barh(y_positions + bar_h / 2, woman_vals, height=bar_h, label="woman")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([pretty_feature_name(x) for x in feature_order])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top-10 {model_name} Feature Importance: Man vs Woman")
    max_val = max(man_vals + woman_vals) if (man_vals or woman_vals) else 0.0
    ax.set_xlim(0, max_val * 1.15 if max_val > 0 else 1.0)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.bar_label(man_bars, labels=[f"{v:.3f}" if v > 0 else "" for v in man_vals], padding=2, fontsize=8)
    ax.bar_label(woman_bars, labels=[f"{v:.3f}" if v > 0 else "" for v in woman_vals], padding=2, fontsize=8)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_affective_valence_distribution_plot(df: pd.DataFrame, output_path: Path) -> None:
    plot_df = df[df["gender_group"].isin(["man", "woman"])].copy()
    bins = np.linspace(0, 100, 11)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    group_order = ["man", "woman"]

    for ax, group_name in zip(axes, group_order):
        vals = plot_df.loc[plot_df["gender_group"] == group_name, TARGET_COL].dropna().astype(float)
        counts, edges = np.histogram(vals, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        widths = np.diff(edges)

        bars = ax.bar(centers, counts, width=widths * 0.9, align="center", alpha=0.8)

        for bar, count in zip(bars, counts):
            if count > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(counts) * 0.02,
                    f"{int(count)}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        mean_v = vals.mean() if not vals.empty else float("nan")
        median_v = vals.median() if not vals.empty else float("nan")
        ax.axvline(mean_v, linestyle="--", linewidth=1.5, label=f"Mean {mean_v:.1f}")
        ax.axvline(median_v, linestyle=":", linewidth=1.5, label=f"Median {median_v:.1f}")

        pretty_group = "Man" if group_name == "man" else "Woman"
        ax.set_title(f"{pretty_group} (n={len(vals)})")
        ax.set_xlabel("Affective Valence")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Count")
    fig.suptitle("Affective Valence Distribution by Gender", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [
        col for col in FEATURE_COLS if pd.api.types.is_numeric_dtype(df[col])
    ]
    categorical_features = [
        col for col in FEATURE_COLS if col not in numeric_features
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

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    return [
        name.replace("numeric__", "").replace("categorical__", "")
        for name in feature_names
    ]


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


def normalize_gender(raw: pd.Series) -> pd.Series:
    s = raw.astype(str).str.strip().str.lower()

    male_values = {
        "man",
        "male",
        "m",
        "cis man",
        "cis male",
    }
    female_values = {
        "woman",
        "female",
        "f",
        "cis woman",
        "cis female",
    }

    out = pd.Series("other", index=raw.index, dtype="object")
    out[s.isin(male_values)] = "man"
    out[s.isin(female_values)] = "woman"
    return out


def evaluate_regression(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {
        "mae": round(mean_absolute_error(y_true, y_pred), 3),
        "rmse": round(float(rmse), 3),
        "r2": round(r2_score(y_true, y_pred), 3),
    }


def run_group_analysis(group_name: str, df_group: pd.DataFrame) -> pd.DataFrame:
    df_group = df_group.sort_values(TIME_COL).reset_index(drop=True)
    split_idx = int(len(df_group) * 0.8)
    if split_idx <= 0 or split_idx >= len(df_group):
        raise ValueError(f"Group '{group_name}' does not have enough rows for 80/20 split.")

    X = df_group[FEATURE_COLS].copy()
    y = df_group[TARGET_COL].astype(float)
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    test_df = df_group.iloc[split_idx:].copy()

    preprocessor = build_preprocessor(df_group)

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.7,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    performance_rows: list[dict[str, float | str | int]] = []
    feature_importance_frames: list[pd.DataFrame] = []
    pred_df = test_df[[col for col in ["pid", TIME_COL, TARGET_COL] if col in test_df.columns]].copy()

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        print(f"Training {model_name} for group '{group_name}'...")
        pipeline.fit(X_train, y_train)
        y_pred = np.asarray(pipeline.predict(X_test), dtype=float).reshape(-1)

        metrics = evaluate_regression(y_test, y_pred)
        performance_rows.append(
            {
                "group": group_name,
                "model": model_name,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                **metrics,
            }
        )

        pred_df[f"{model_name}_pred"] = y_pred

        importance_df = extract_tree_importance(pipeline, model_name=model_name)
        importance_df.insert(0, "group", group_name)
        feature_importance_frames.append(importance_df)
        importance_df.to_csv(
            RESULT_DIR / f"{group_name}_{model_name.lower()}_feature_importance.csv",
            index=False,
        )

    pred_df.to_csv(RESULT_DIR / f"{group_name}_test_predictions.csv", index=False)

    pd.concat(feature_importance_frames, ignore_index=True).to_csv(
        RESULT_DIR / f"{group_name}_tree_feature_importance.csv",
        index=False,
    )

    return pd.DataFrame(performance_rows)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    if TIME_COL in df.columns:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    df = df[REQUIRED_COLS].copy()
    df = df[df["gender"].isin(["Man", "Woman"])].copy()
    df["gender_group"] = df["gender"].str.lower()

    save_affective_valence_distribution_plot(
        df=df,
        output_path=RESULT_DIR / "affective_valence_distribution_by_gender.png",
    )

    group_sizes = (
        df["gender_group"].value_counts().rename_axis("group").reset_index(name="rows")
    )
    group_sizes.to_csv(RESULT_DIR / "gender_group_sizes.csv", index=False)

    all_performance = []
    for group_name in ["man", "woman"]:
        group_df = df[df["gender_group"] == group_name].copy()
        perf_df = run_group_analysis(group_name=group_name, df_group=group_df)
        perf_df.to_csv(RESULT_DIR / f"{group_name}_model_performance.csv", index=False)
        all_performance.append(perf_df)

    if not all_performance:
        raise ValueError("No subgroup analysis results produced. Check gender values in data.")

    combined_perf = pd.concat(all_performance, ignore_index=True).sort_values(["group", "rmse"])
    combined_perf.to_csv(RESULT_DIR / "gender_subgroup_model_performance.csv", index=False)

    save_performance_table_plot(
        perf_df=combined_perf,
        output_path=RESULT_DIR / "performance_comparison_table.png",
    )

    rf_importance = {
        "man": pd.read_csv(RESULT_DIR / "man_randomforest_feature_importance.csv"),
        "woman": pd.read_csv(RESULT_DIR / "woman_randomforest_feature_importance.csv"),
    }
    save_top10_importance_comparison_plot(
        group_importance=rf_importance,
        model_name="RandomForest",
        output_path=RESULT_DIR / "top10_rf_feature_importance_comparison.png",
    )

    xgb_importance = {
        "man": pd.read_csv(RESULT_DIR / "man_xgboost_feature_importance.csv"),
        "woman": pd.read_csv(RESULT_DIR / "woman_xgboost_feature_importance.csv"),
    }
    save_top10_importance_comparison_plot(
        group_importance=xgb_importance,
        model_name="XGBoost",
        output_path=RESULT_DIR / "top10_xgboost_feature_importance_comparison.png",
    )

    print("\nSaved subgroup analysis outputs to:")
    print(RESULT_DIR)
    print("- gender_group_sizes.csv")
    print("- gender_subgroup_model_performance.csv")
    print("- <group>_model_performance.csv")
    print("- <group>_test_predictions.csv")
    print("- <group>_<model>_feature_importance.csv")
    print("- <group>_tree_feature_importance.csv")
    print("- performance_comparison_table.png")
    print("- top10_rf_feature_importance_comparison.png")
    print("- top10_xgboost_feature_importance_comparison.png")
    print("- affective_valence_distribution_by_gender.png")


if __name__ == "__main__":
    main()
