from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import heapq
import re

from docx import Document
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "raw" / "clean"
PROCESS_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "process"

SURVEY_DAILY_PATH = RAW_DIR / "survey_daily_raw.csv.gz"
INTAKE_SURVEY_PATH = RAW_DIR / "survey_intake_raw.csv.gz"
STEAM_PATH = RAW_DIR / "telemetry_steam_raw.csv.gz"


SURVEY_DAILY_CLEAN_PATH = CLEAN_DIR / "survey_daily_clean.csv.gz"
INTAKE_SURVEY_CLEAN_PATH = CLEAN_DIR / "survey_intake_clean.csv.gz"
STEAM_CLEAN_PATH = CLEAN_DIR / "telemetry_steam_clean.csv.gz"
CLEANING_REPORT_PATH = CLEAN_DIR / "cleaning_report.csv"
FINAL_DATASET_PATH = CLEAN_DIR / "modeling_dataset_V2.csv.gz"
PROCESS_SURVEY_ANCHOR_PATH = PROCESS_DIR / "survey_daily_with_anchor.csv.gz"
PROCESS_STEAM_PLAYER_HOUR_PATH = PROCESS_DIR / "steam_player_hour.csv.gz"
PROCESS_STEAM_24H_PATH = PROCESS_DIR / "steam_24h.csv.gz"
PROCESS_STEAM_SESSION_24H_PATH = PROCESS_DIR / "steam_session_24h.csv.gz"
PROCESS_STEAM_FEATURES_PATH = PROCESS_DIR / "steam_features_merged.csv.gz"
PROCESS_MODELING_MERGED_PATH = PROCESS_DIR / "modeling_dataset_merged_full.csv.gz"
PROCESS_MODELING_SELECTED_PATH = PROCESS_DIR / "modeling_dataset_selected.csv.gz"
CODEBOOK_PATH = PROJECT_DIR / "open-play-1.1.0" / "codebook.xlsx"



@dataclass
class CleaningSummary:
    table_name: str
    rows_input: int
    rows_output: int
    rows_removed: int



def ensure_output_dir() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    PROCESS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_eda_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_NUMERIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_CATEGORICAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_TABLES_DIR.mkdir(parents=True, exist_ok=True)


# clean intake table
def clean_intake_survey(path: Path = INTAKE_SURVEY_PATH) -> pd.DataFrame:
    intake = pd.read_csv(path)
    rows_input = len(intake)
    intake.columns = [str(col).strip() for col in intake.columns]
    selected_cols = ["pid", "country", "geo_area", "age", "gender", "height", "weight", "ethnicity", "edu_level", "marital_status", "political_party", "employment", "self_reported_weekly_play", "steam_uses_family", "care_children", "care_elderly", "care_disability", "care_none", "care_prefer_not_say", "care_other", "dependents",]
    intake = intake[selected_cols].copy()
    missing_like_values = {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "NA": pd.NA, "N/A": pd.NA, "na": pd.NA, "None": pd.NA, "none": pd.NA, "null": pd.NA, "NULL": pd.NA,}
    numeric_cols = ["age", "height", "weight", "self_reported_weekly_play", "dependents", ]
    categorical_cols = ["country", "geo_area", "gender", "ethnicity", "edu_level", "marital_status", "political_party", "employment",]
    binary_cols = ["steam_uses_family", "care_children", "care_elderly", "care_disability", "care_none", "care_prefer_not_say", "care_other",]

    def to_binary(value, column_name) -> int:
        if pd.isna(value):
            return 0
        value_str = str(value).strip().lower()
        if value_str in {"", "nan", "na", "n/a", "none", "null", "<na>"}:
            return 0
        if column_name == "steam_uses_family":
            if value_str in {"yes", "true", "1"}:
                return 1
            if value_str in {"no", "false", "0"}:
                return 0
            return 0
        return 1

    intake["pid"] = (
        intake["pid"]
        .astype("string")
        .str.strip()
        .replace(missing_like_values)
    )
    intake = intake.dropna(subset=["pid"]).copy()
    for col in categorical_cols:
        intake[col] = (
            intake[col]
            .astype("string")
            .str.strip()
            .replace(missing_like_values)
        )

    for col in numeric_cols:
        intake[col] = pd.to_numeric(intake[col], errors="coerce")
    for col in binary_cols:
        intake[col] = (
            intake[col]
            .apply(lambda value: to_binary(value, col))
            .astype("Int64")
        )

    # Basic range checks
    intake.loc[(intake["age"] < 18) | (intake["age"] > 99), "age"] = pd.NA
    intake.loc[(intake["height"] < 100) | (intake["height"] > 250), "height"] = pd.NA
    intake.loc[(intake["weight"] < 30) | (intake["weight"] > 300), "weight"] = pd.NA

    intake.loc[
        (intake["self_reported_weekly_play"] < 0)
        | (intake["self_reported_weekly_play"] > 120),
        "self_reported_weekly_play",
    ] = pd.NA

    intake.loc[
        (intake["dependents"] < 0)
        | (intake["dependents"] > 20),
        "dependents",
    ] = pd.NA

    # Intake should be one row per participant.
    intake = (
        intake
        .sort_values("pid")
        .drop_duplicates(subset=["pid"], keep="first")
        .reset_index(drop=True)
    )

    rows_output = len(intake)

    summary = CleaningSummary(
        table_name="survey_intake",
        rows_input=rows_input,
        rows_output=rows_output,
        rows_removed=rows_input - rows_output,
    )

    intake.to_csv(INTAKE_SURVEY_CLEAN_PATH, index=False, compression="gzip")

    print(summary)
    return intake

def prepare_survey_daily_for_v2(survey: pd.DataFrame) -> pd.DataFrame:
    """Apply V2-specific cleaning to already processed daily survey table.
    """
    survey = survey.copy()
    missing_like_values = {
        "": pd.NA,
        "nan": pd.NA,
        "NaN": pd.NA,
        "NA": pd.NA,
        "N/A": pd.NA,
        "na": pd.NA,
        "None": pd.NA,
        "none": pd.NA,
        "null": pd.NA,
        "NULL": pd.NA,
        "<NA>": pd.NA,
        "<na>": pd.NA,
    }

    # Standardize pid
    if "pid" in survey.columns:
        survey["pid"] = (
            survey["pid"]
            .astype("string")
            .str.strip()
            .replace(missing_like_values)
        )

    # Numeric target
    if "affective_valence" in survey.columns:
        survey["affective_valence"] = pd.to_numeric(
            survey["affective_valence"],
            errors="coerce",
        )
        survey.loc[
            (survey["affective_valence"] < 1)
            | (survey["affective_valence"] > 100),
            "affective_valence",
        ] = pd.NA

    categorical_cols = [
        "sleep_diary_quality",
        "sleep_diary_day_type",
    ]

    yes_no_cols = [
        "played24hr",
        "had_stress",
    ]

    checkbox_cols = [
        "social_gaming_4",
        "social_gaming_5",
        "social_gaming_6",
        "social_gaming_7",
    ]

    def yes_no_to_binary(value) -> int | pd.NA:
        if pd.isna(value):
            return pd.NA

        value_str = str(value).strip().lower()

        if value_str in {"", "nan", "na", "n/a", "none", "null", "<na>"}:
            return pd.NA

        if value_str in {"yes", "true", "1"}:
            return 1

        if value_str in {"no", "false", "0"}:
            return 0

        return pd.NA

    def checkbox_to_binary(value) -> int:
        if pd.isna(value):
            return 0

        value_str = str(value).strip().lower()

        if value_str in {"", "nan", "na", "n/a", "none", "null", "<na>"}:
            return 0

        return 1

    for col in categorical_cols:
        if col in survey.columns:
            survey[col] = (
                survey[col]
                .astype("string")
                .str.strip()
                .replace(missing_like_values)
            )

    for col in yes_no_cols:
        if col in survey.columns:
            survey[col] = (
                survey[col]
                .apply(yes_no_to_binary)
                .astype("Int64")
            )

    for col in checkbox_cols:
        if col in survey.columns:
            survey[col] = (
                survey[col]
                .apply(checkbox_to_binary)
                .astype("Int64")
            )

    # Remove duplicate pid × survey_ts if any remain.
    survey = (
        survey
        .dropna(subset=["pid", "survey_ts"])
        .sort_values(["pid", "survey_ts"])
        .drop_duplicates(subset=["pid", "survey_ts"], keep="last")
        .reset_index(drop=True)
    )

    return survey

# ---------------------------------------------------------------------------
# erge: one row per pid × daily survey, gaming features attached
# ---------------------------------------------------------------------------
def merge_modeling_dataset_v2(
    survey: pd.DataFrame,
    intake: pd.DataFrame,
    steam_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Merge daily survey, intake demographics, and Steam telemetry features."""

    survey = survey.copy()
    intake = intake.copy()
    steam_agg = steam_agg.copy()
    

    # Standardize pid type
    for df in [survey, intake, steam_agg]:
        if "pid" in df.columns:
            df["pid"] = df["pid"].astype(str).str.strip()

    # Standardize survey_ts
    survey["survey_ts"] = pd.to_datetime(survey["survey_ts"], errors="coerce")
    steam_agg["survey_ts"] = pd.to_datetime(steam_agg["survey_ts"], errors="coerce")

    # Avoid row expansion
    intake = intake.drop_duplicates(subset=["pid"]).copy()
    steam_agg = steam_agg.drop_duplicates(subset=["pid", "survey_ts"]).copy()

    final = survey.merge(intake, on="pid", how="left")
    final = final.merge(steam_agg, on=["pid", "survey_ts"], how="left")

    return final



def select_modeling_columns_v2(final: pd.DataFrame) -> pd.DataFrame:
    """Select final features for affective_valence prediction."""
    base_cols = [
        "pid",
        "survey_ts",
        "affective_valence",
    ]

    intake_cols = [
        "country",
        "geo_area",
        "age",
        "gender",
        "height",
        "weight",
        "ethnicity",
        "edu_level",
        "marital_status",
        "political_party",
        "employment",
        "self_reported_weekly_play",
        "steam_uses_family",
        "care_children",
        "care_elderly",
        "care_disability",
        "care_none",
        "care_prefer_not_say",
        "care_other",
        "dependents",
    ]

    daily_context_cols = [
        "played24hr",
        "had_stress",
        "sleep_diary_quality",
        "sleep_diary_day_type",
    ]

    social_gaming_cols = [
        col for col in final.columns
        if col.startswith("social_gaming_")
    ]

    steam_telemetry_cols = [
        "session_count_24h",
        "steam_minutes_24h",
        "steam_unique_games_24h",
        "max_session_length_24h",
    ]

    selected_cols = (
        base_cols
        + intake_cols
        + daily_context_cols
        + sorted(social_gaming_cols)
        + steam_telemetry_cols
    )

    selected_cols = [col for col in selected_cols if col in final.columns]

    out = final[selected_cols].copy()
    out = out.sort_values(["pid", "survey_ts"]).reset_index(drop=True)

    return out

# ---------------------------------------------------------------------------
# Stage 4 – EDA outputs based on checklist (excluding Data Source section)
# ---------------------------------------------------------------------------
def summarize_dataset_structure(
    modeling_df: pd.DataFrame,
) -> dict[str, object]:
    numeric_cols = [
        column_name
        for column_name in modeling_df.columns
        if pd.api.types.is_numeric_dtype(modeling_df[column_name])
    ]
    categorical_cols = [column_name for column_name in modeling_df.columns if column_name not in numeric_cols]
    total_cols = len(modeling_df.columns) or 1

    dtype_per_column = pd.DataFrame(
        {
            "column": modeling_df.columns,
            "dtype": [str(modeling_df[column_name].dtype) for column_name in modeling_df.columns],
        }
    )

    column_type_split = pd.DataFrame(
        [
            {
                "column_group": "numeric",
                "n_columns": int(len(numeric_cols)),
                "pct_columns": round(len(numeric_cols) / total_cols * 100, 2),
                "columns": ", ".join(numeric_cols),
            },
            {
                "column_group": "categorical_or_other",
                "n_columns": int(len(categorical_cols)),
                "pct_columns": round(len(categorical_cols) / total_cols * 100, 2),
                "columns": ", ".join(categorical_cols),
            },
        ]
    )

    return {
        "n_rows": int(len(modeling_df)),
        "n_columns": int(modeling_df.shape[1]),
        "dtype_per_column": dtype_per_column,
        "column_type_split": column_type_split,
    }


def target_diagnostics(
    modeling_df: pd.DataFrame,
    target_col: str = "affective_valence",
) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    target = modeling_df[target_col].dropna().astype(float)

    if target.empty:
        empty_summary = pd.DataFrame(
            [{"metric": "target", "value": target_col}, {"metric": "rows_non_missing", "value": 0}]
        )
        empty_outliers = pd.DataFrame(columns=["pid", "survey_ts", target_col])

        hist_path = EDA_PLOTS_DIR / f"{target_col}_histogram.png"
        box_path = EDA_PLOTS_DIR / f"{target_col}_boxplot.png"
        return empty_summary, empty_outliers, hist_path, box_path

    q1 = target.quantile(0.25)
    q3 = target.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (modeling_df[target_col] < lower) | (modeling_df[target_col] > upper)

    summary = pd.DataFrame(
        [
            ("target", target_col),
            ("rows_total", len(modeling_df)),
            ("rows_non_missing", int(modeling_df[target_col].notna().sum())),
            ("rows_missing", int(modeling_df[target_col].isna().sum())),
            ("mean", round(float(target.mean()), 4)),
            ("median", round(float(target.median()), 4)),
            ("std", round(float(target.std()), 4)),
            ("min", round(float(target.min()), 4)),
            ("max", round(float(target.max()), 4)),
            ("q1", round(float(q1), 4)),
            ("q3", round(float(q3), 4)),
            ("iqr", round(float(iqr), 4)),
            ("skewness", round(float(target.skew()), 4)),
            ("iqr_lower_bound", round(float(lower), 4)),
            ("iqr_upper_bound", round(float(upper), 4)),
            ("n_iqr_outliers", int(outlier_mask.sum())),
            ("pct_iqr_outliers", round(float(outlier_mask.mean() * 100), 4)),
        ],
        columns=["metric", "value"],
    )

    outlier_rows = modeling_df.loc[outlier_mask, ["pid", "survey_ts", target_col]].copy()

    hist_path = EDA_PLOTS_DIR / f"{target_col}_histogram.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(target, bins=20, color="#4C78A8", edgecolor="white")
    ax.set_title(f"{target_col} Distribution")
    ax.set_xlabel(target_col)
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    box_path = EDA_PLOTS_DIR / f"{target_col}_boxplot.png"
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.boxplot(target, vert=False)
    ax.set_title(f"{target_col} Boxplot")
    ax.set_xlabel(target_col)
    fig.tight_layout()
    fig.savefig(box_path, dpi=150)
    plt.close(fig)

    return summary, outlier_rows, hist_path, box_path


def write_target_outlier_note(target_col: str = "affective_valence") -> None:
    note = (
        f"Outliers for {target_col} are flagged using the 1.5 * IQR rule.\n"
        "This function only flags potential outliers and does not remove them automatically.\n"
        "Keep or remove decisions should be made using domain knowledge, measurement validity, and model sensitivity checks.\n"
    )
    EDA_TARGET_OUTLIER_NOTE_PATH.write_text(note, encoding="utf-8")


def categorical_frequency_tables(modeling_df: pd.DataFrame, max_plot_categories: int = 10) -> tuple[pd.DataFrame, list[Path]]:
    categorical_cols = [
        column_name
        for column_name in modeling_df.columns
        if not pd.api.types.is_numeric_dtype(modeling_df[column_name])
    ]

    frequency_tables: list[pd.DataFrame] = []
    plot_paths: list[Path] = []

    for column_name in categorical_cols:
        counts = modeling_df[column_name].fillna("<missing>").astype(str).value_counts(dropna=False)
        freq = counts.rename_axis("category").reset_index(name="count")
        freq.insert(0, "column", column_name)
        freq["pct"] = (freq["count"] / max(len(modeling_df), 1) * 100).round(2)
        freq["is_rare_under_1pct"] = freq["pct"] < 1.0
        frequency_tables.append(freq)

        if 1 < len(counts) <= max_plot_categories:
            fig, ax = plt.subplots(figsize=(9, 4.5))
            counts.plot(kind="bar", ax=ax, color="#F28E2B")
            ax.set_title(f"{column_name} Frequency")
            ax.set_xlabel(column_name)
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            plot_path = EDA_CATEGORICAL_PLOTS_DIR / f"categorical_{column_name}_frequency.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            plot_paths.append(plot_path)

    if not frequency_tables:
        return pd.DataFrame(columns=["column", "category", "count", "pct", "is_rare_under_1pct"]), plot_paths

    return pd.concat(frequency_tables, ignore_index=True), plot_paths


def build_missingness_table(modeling_df: pd.DataFrame) -> pd.DataFrame:
    missing_df = pd.DataFrame(
        {
            "column": modeling_df.columns,
            "missing_count": modeling_df.isna().sum().values,
            "missing_pct": (modeling_df.isna().mean().values * 100).round(2),
        }
    )
    return missing_df.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def save_numeric_feature_histograms(modeling_df: pd.DataFrame, bins: int = 30) -> list[Path]:
    numeric_df = modeling_df.select_dtypes(include=["number"]).copy()
    plot_paths: list[Path] = []

    for column_name in numeric_df.columns:
        series = numeric_df[column_name].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(series, bins=bins, color="#4C78A8", edgecolor="white")
        ax.set_title(f"{column_name} Distribution")
        ax.set_xlabel(column_name)
        ax.set_ylabel("Count")
        fig.tight_layout()

        plot_path = EDA_NUMERIC_PLOTS_DIR / f"numeric_{column_name}_histogram.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        plot_paths.append(plot_path)

    return plot_paths


def get_platform_feature_columns(
    modeling_df: pd.DataFrame,
) -> list[str]:

    steam_feature_cols = sorted(
        column_name
        for column_name in modeling_df.columns
        if column_name.startswith("steam_")
        or column_name in {
            "session_count_24h",
            "max_session_length_24h",
        }
    )

    return steam_feature_cols


def build_platform_coverage_table(
    modeling_df: pd.DataFrame,
) -> pd.DataFrame:

    steam_feature_cols = get_platform_feature_columns(modeling_df)

    has_steam_coverage = (
        modeling_df[steam_feature_cols]
        .notna()
        .any(axis=1)
    )

    coverage_rows = [
        {
            "coverage_group": "steam",
            "covered_rows": int(has_steam_coverage.sum()),
            "uncovered_rows": int((~has_steam_coverage).sum()),
            "coverage_pct": round(
                float(has_steam_coverage.mean() * 100),
                2,
            ),
        }
    ]

    return pd.DataFrame(coverage_rows)


def build_feature_target_correlation_table(
    modeling_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    coverage_group: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for feature_name in feature_cols:
        if feature_name not in modeling_df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(modeling_df[feature_name]):
            continue

        pair_df = modeling_df[[feature_name, target_col]].dropna()
        if pair_df.empty or pair_df[feature_name].nunique(dropna=True) < 2 or pair_df[target_col].nunique(dropna=True) < 2:
            corr_value = pd.NA
            abs_corr_value = pd.NA
        else:
            corr_raw = pair_df[feature_name].corr(pair_df[target_col])
            corr_value = round(float(corr_raw), 4) if pd.notna(corr_raw) else pd.NA
            abs_corr_value = round(float(abs(corr_raw)), 4) if pd.notna(corr_raw) else pd.NA

        rows.append(
            {
                "coverage_group": coverage_group,
                "feature": feature_name,
                "n_complete_cases": int(len(pair_df)),
                "corr_with_target": corr_value,
                "abs_corr_with_target": abs_corr_value,
            }
        )

    return pd.DataFrame(rows)


def other_feature_target_correlations(
    modeling_df: pd.DataFrame,
    target_col: str = "affective_valence",
) -> pd.DataFrame:

    steam_feature_cols = get_platform_feature_columns(modeling_df)

    excluded_cols = {
        "pid",
        "survey_ts",
        target_col,
        *steam_feature_cols,
    }
    rows = []
    for feature_name in modeling_df.columns:

        if feature_name in excluded_cols:
            continue

        pair_df = modeling_df[
            [feature_name, target_col]
        ].dropna()

        if pair_df.empty:
            continue

        # Numeric feature
        if pd.api.types.is_numeric_dtype(
            pair_df[feature_name]
        ):

            if (
                pair_df[feature_name].nunique() < 2
                or pair_df[target_col].nunique() < 2
            ):
                corr_value = pd.NA
                abs_corr = pd.NA

            else:
                corr_raw = pair_df[
                    feature_name
                ].corr(pair_df[target_col])

                corr_value = (
                    round(float(corr_raw), 4)
                    if pd.notna(corr_raw)
                    else pd.NA
                )

                abs_corr = (
                    round(float(abs(corr_raw)), 4)
                    if pd.notna(corr_raw)
                    else pd.NA
                )

            rows.append(
                {
                    "feature": feature_name,
                    "feature_type": "numeric",
                    "metric": "pearson_corr",
                    "n_complete_cases": int(len(pair_df)),
                    "association_value": corr_value,
                    "abs_association_value": abs_corr,
                    "note": "",
                }
            )

        # Categorical feature
        else:

            temp = pair_df.copy()

            temp[feature_name] = (
                temp[feature_name]
                .astype("string")
                .fillna("<missing>")
            )

            group_stats = (
                temp.groupby(feature_name)[target_col]
                .agg(["count", "mean"])
                .reset_index()
            )

            if len(group_stats) < 2:

                association_value = pd.NA

            else:

                max_mean = group_stats["mean"].max()
                min_mean = group_stats["mean"].min()

                association_value = round(
                    float(max_mean - min_mean),
                    4,
                )

            rows.append(
                {
                    "feature": feature_name,
                    "feature_type": "categorical",
                    "metric": "target_mean_range",
                    "n_complete_cases": int(len(pair_df)),
                    "association_value": association_value,
                    "abs_association_value": (
                        abs(association_value)
                        if pd.notna(association_value)
                        else pd.NA
                    ),
                    "note": (
                        "Difference between highest and lowest "
                        "group mean affective_valence."
                    ),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:

        out = out.sort_values(
            [
                "abs_association_value",
                "n_complete_cases",
            ],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)

    return out


def gaming_feature_correlation_outputs(
    modeling_df: pd.DataFrame,
    target_col: str = "affective_valence",
    high_corr_threshold: float = 0.8,
    leakage_threshold: float = 0.9,
):

    steam_feature_cols = get_platform_feature_columns(modeling_df)

    gaming_feature_cols = [
        col for col in steam_feature_cols
        if pd.api.types.is_numeric_dtype(modeling_df[col])
    ]

    if not gaming_feature_cols:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, (
            EDA_PLOTS_DIR / "correlation_heatmap_numeric.png"
        )

    gaming_target_corr = build_feature_target_correlation_table(
        modeling_df=modeling_df,
        feature_cols=gaming_feature_cols,
        target_col=target_col,
        coverage_group="steam_only",
    )

    gaming_numeric_df = modeling_df[gaming_feature_cols].copy()

    corr_matrix = gaming_numeric_df.corr(
        numeric_only=True
    )


    high_pairs: list[dict[str, object]] = []
    corr_cols = list(corr_matrix.columns)
    for idx_a in range(len(corr_cols)):
        for idx_b in range(idx_a + 1, len(corr_cols)):
            corr_value = corr_matrix.iloc[idx_a, idx_b]
            if pd.notna(corr_value) and abs(corr_value) >= high_corr_threshold:
                high_pairs.append(
                    {
                        "feature_a": corr_cols[idx_a],
                        "feature_b": corr_cols[idx_b],
                        "corr": round(float(corr_value), 4),
                        "abs_corr": round(float(abs(corr_value)), 4),
                    }
                )
    high_corr_pairs = (
        pd.DataFrame(high_pairs).sort_values("abs_corr", ascending=False)
        if high_pairs
        else pd.DataFrame(columns=["feature_a", "feature_b", "corr", "abs_corr"])
    )

    variance_df = pd.DataFrame(
        {
            "feature": gaming_numeric_df.columns,
            "variance": [float(gaming_numeric_df[column_name].var(skipna=True)) for column_name in gaming_numeric_df.columns],
            "n_unique": [int(gaming_numeric_df[column_name].nunique(dropna=True)) for column_name in gaming_numeric_df.columns],
        }
    )
    low_variance = variance_df.sort_values("variance").reset_index(drop=True)

    leakage_flags = gaming_target_corr.loc[
        gaming_target_corr["abs_corr_with_target"].notna() &
        (gaming_target_corr["abs_corr_with_target"] >= leakage_threshold),
        ["coverage_group", "feature", "corr_with_target", "abs_corr_with_target"],
    ].copy()
    if not leakage_flags.empty:
        leakage_flags["reason"] = (
            f"High absolute correlation with {target_col}; review for potential leakage or post-outcome information."
        )
    else:
        leakage_flags = pd.DataFrame(columns=["coverage_group", "feature", "corr_with_target", "abs_corr_with_target", "reason"])

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title("Gaming Feature Correlation Heatmap")
    fig.tight_layout()
    heatmap_path = EDA_PLOTS_DIR / "correlation_heatmap_numeric.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    return gaming_target_corr, high_corr_pairs, low_variance, leakage_flags, heatmap_path


def save_missingness_heatmap(modeling_df: pd.DataFrame) -> Path:
    heatmap_df = modeling_df.copy()
    if len(heatmap_df) > 3000:
        heatmap_df = heatmap_df.sample(n=3000, random_state=42)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(heatmap_df.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missingness Heatmap (sampled rows if dataset is large)")
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")
    fig.tight_layout()

    out_path = EDA_PLOTS_DIR / "missingness_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_eda_tables(
    general_info_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    numeric_summary_df: pd.DataFrame,
    missingness_df: pd.DataFrame,
    platform_coverage_df: pd.DataFrame,
    target_summary_df: pd.DataFrame,
    outlier_rows_df: pd.DataFrame,
    categorical_freq_df: pd.DataFrame,
    other_target_corr_df: pd.DataFrame,
    gaming_target_corr_df: pd.DataFrame,
    high_corr_pairs_df: pd.DataFrame,
    low_variance_df: pd.DataFrame,
    leakage_flags_df: pd.DataFrame,
) -> None:
    general_info_df.to_csv(EDA_GENERAL_INFO_PATH, index=False)
    overview_df.to_csv(EDA_TABLES_DIR / "dataset_overview.csv", index=False)
    numeric_summary_df.to_csv(EDA_NUMERIC_FEATURE_SUMMARY_PATH, index=False)
    missingness_df.to_csv(EDA_TABLES_DIR / "missingness_by_column.csv", index=False)
    platform_coverage_df.to_csv(EDA_PLATFORM_COVERAGE_PATH, index=False)
    target_summary_df.to_csv(EDA_TABLES_DIR / "target_numeric_summary.csv", index=False)
    outlier_rows_df.to_csv(EDA_TABLES_DIR / "target_iqr_outlier_rows.csv", index=False)
    categorical_freq_df.to_csv(EDA_TABLES_DIR / "categorical_frequency_tables.csv", index=False)
    other_target_corr_df.to_csv(EDA_OTHER_TARGET_CORR_PATH, index=False)
    gaming_target_corr_df.to_csv(EDA_GAMING_TARGET_CORR_PATH, index=False)
    high_corr_pairs_df.to_csv(EDA_TABLES_DIR / "high_correlation_pairs.csv", index=False)
    low_variance_df.to_csv(EDA_TABLES_DIR / "low_variance_numeric_features.csv", index=False)
    leakage_flags_df.to_csv(EDA_LEAKAGE_FLAGS_PATH, index=False)

    with pd.ExcelWriter(EDA_EXCEL_PATH, engine="openpyxl") as writer:
        general_info_df.to_excel(writer, sheet_name="general_info", index=False)
        overview_df.to_excel(writer, sheet_name="dataset_overview", index=False)
        numeric_summary_df.to_excel(writer, sheet_name="numeric_summary", index=False)
        missingness_df.to_excel(writer, sheet_name="missingness", index=False)
        platform_coverage_df.to_excel(writer, sheet_name="platform_coverage", index=False)
        target_summary_df.to_excel(writer, sheet_name="target_summary", index=False)
        categorical_freq_df.to_excel(writer, sheet_name="categorical_freq", index=False)
        other_target_corr_df.to_excel(writer, sheet_name="other_target_corr", index=False)
        gaming_target_corr_df.to_excel(writer, sheet_name="gaming_target_corr", index=False)
        high_corr_pairs_df.to_excel(writer, sheet_name="high_corr_pairs", index=False)
        low_variance_df.to_excel(writer, sheet_name="low_variance", index=False)
        leakage_flags_df.to_excel(writer, sheet_name="leakage_flags", index=False)


def _add_small_table(document: Document, title: str, df: pd.DataFrame, max_rows: int = 12) -> None:
    document.add_heading(title, level=2)
    if df.empty:
        document.add_paragraph("No rows available.")
        return

    subset = df.head(max_rows)
    table = document.add_table(rows=1, cols=len(subset.columns))
    table.style = "Table Grid"
    for idx, column_name in enumerate(subset.columns):
        table.rows[0].cells[idx].text = str(column_name)
    for _, row in subset.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = "" if pd.isna(value) else str(value)


def save_eda_summary_doc(
    modeling_df: pd.DataFrame,
    general_info_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    missingness_df: pd.DataFrame,
    platform_coverage_df: pd.DataFrame,
    target_summary_df: pd.DataFrame,
    other_target_corr_df: pd.DataFrame,
    gaming_target_corr_df: pd.DataFrame,
    high_corr_pairs_df: pd.DataFrame,
    leakage_flags_df: pd.DataFrame,
    low_variance_df: pd.DataFrame,
    key_plot_paths: list[Path],
) -> None:
    document = Document()
    document.add_heading("EDA Summary For modeling_dataset", level=0)
    document.add_paragraph(
        "Scope: general information, target diagnostics, numerical and categorical feature distributions, missing data, multicollinearity, and leakage screening."
    )
    document.add_paragraph(f"Rows: {len(modeling_df):,} | Columns: {modeling_df.shape[1]}")

    _add_small_table(document, "General Information", general_info_df)
    _add_small_table(document, "Dataset Overview", overview_df)
    _add_small_table(document, "Highest Missingness Columns", missingness_df)
    _add_small_table(document, "Platform Coverage", platform_coverage_df)
    _add_small_table(document, "Target Numeric Summary", target_summary_df)
    _add_small_table(document, "Other Feature-Target Correlations", other_target_corr_df)
    _add_small_table(document, "Gaming Feature-Target Correlations", gaming_target_corr_df)
    _add_small_table(document, "Potential Leakage Flags", leakage_flags_df)
    _add_small_table(document, "High Multicollinearity Pairs", high_corr_pairs_df)
    _add_small_table(document, "Low-Variance Numeric Features", low_variance_df)

    document.add_heading("Interpretation Notes", level=2)
    document.add_paragraph("IQR outliers are flagged for review and are not automatically removed.")
    document.add_paragraph("Potential leakage flags are heuristic and should be reviewed manually against variable meaning and timing.")
    document.add_paragraph("Missingness heatmaps are descriptive only and cannot prove MAR or MNAR by themselves.")

    document.add_heading("Key Plots", level=2)
    for path in key_plot_paths:
        if path.exists():
            document.add_paragraph(path.name)
            document.add_picture(str(path), width=None)

    document.save(EDA_SUMMARY_DOCX_PATH)


def run_stage4_eda(modeling_df: pd.DataFrame, target_col: str = "affective_valence") -> None:
    ensure_eda_dirs()

    structure_summary = summarize_dataset_structure(modeling_df)
    general_info_df = pd.DataFrame(
        [
            {"metric": "n_rows", "value": int(structure_summary["n_rows"])},
            {"metric": "n_columns", "value": int(structure_summary["n_columns"])},
        ]
    )
    overview_df = structure_summary["dtype_per_column"].copy()
    numeric_summary_df = structure_summary["column_type_split"].copy()
    missingness_df = build_missingness_table(modeling_df)
    platform_coverage_df = build_platform_coverage_table(modeling_df)

    target_summary_df, outlier_rows_df, hist_path, box_path = target_diagnostics(
        modeling_df,
        target_col=target_col,
    )
    numeric_hist_paths = save_numeric_feature_histograms(modeling_df)
    categorical_freq_df, categorical_plot_paths = categorical_frequency_tables(modeling_df)
    missingness_heatmap_path = save_missingness_heatmap(modeling_df)
    other_target_corr_df = other_feature_target_correlations(
        modeling_df,
        target_col=target_col,
    )
    gaming_target_corr_df, high_corr_pairs_df, low_variance_df, leakage_flags_df, corr_heatmap_path = gaming_feature_correlation_outputs(
        modeling_df,
        target_col=target_col,
    )
    write_target_outlier_note(target_col=target_col)

    save_eda_tables(
        general_info_df=general_info_df,
        overview_df=overview_df,
        numeric_summary_df=numeric_summary_df,
        missingness_df=missingness_df,
        platform_coverage_df=platform_coverage_df,
        target_summary_df=target_summary_df,
        outlier_rows_df=outlier_rows_df,
        categorical_freq_df=categorical_freq_df,
        other_target_corr_df=other_target_corr_df,
        gaming_target_corr_df=gaming_target_corr_df,
        high_corr_pairs_df=high_corr_pairs_df,
        low_variance_df=low_variance_df,
        leakage_flags_df=leakage_flags_df,
    )

    summary_plot_paths = [
        hist_path,
        box_path,
        missingness_heatmap_path,
        corr_heatmap_path,
    ] + numeric_hist_paths[:4] + categorical_plot_paths[:4]

    save_eda_summary_doc(
        modeling_df=modeling_df,
        general_info_df=general_info_df,
        overview_df=overview_df,
        missingness_df=missingness_df,
        platform_coverage_df=platform_coverage_df,
        target_summary_df=target_summary_df,
        other_target_corr_df=other_target_corr_df,
        gaming_target_corr_df=gaming_target_corr_df,
        high_corr_pairs_df=high_corr_pairs_df,
        leakage_flags_df=leakage_flags_df,
        low_variance_df=low_variance_df,
        key_plot_paths=summary_plot_paths,
    )




# ---------------------------------------------------------------------------
# Stage 5 – execution entry point
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_output_dir()

    print("Loading processed survey anchor table...")
    survey = pd.read_csv(PROCESS_SURVEY_ANCHOR_PATH)

    print("Preparing daily survey context columns for V2...")
    survey = prepare_survey_daily_for_v2(survey)

    print("Loading processed Steam features...")
    steam_features = pd.read_csv(PROCESS_STEAM_FEATURES_PATH)

    print("Cleaning intake survey...")
    intake_clean = clean_intake_survey(INTAKE_SURVEY_PATH)

    survey["survey_ts"] = pd.to_datetime(
        survey["survey_ts"],
        utc=True,
        errors="coerce",
    )

    steam_features["survey_ts"] = pd.to_datetime(
        steam_features["survey_ts"],
        utc=True,
        errors="coerce",
    )

    print("Merging final Steam-only modeling dataset V2...")
    modeling_merged = merge_modeling_dataset_v2(
        survey=survey,
        intake=intake_clean,
        steam_agg=steam_features,
    )

    modeling_df = select_modeling_columns_v2(modeling_merged)
    modeling_df.to_csv(
        FINAL_DATASET_PATH,
        index=False,
        compression="gzip",
    )
    print(f"Saved: {FINAL_DATASET_PATH}")
    print(f"Final dataset shape: {modeling_df.shape}")

    print(
        f"Rows with affective_valence: "
        f"{modeling_df['affective_valence'].notna().sum():,}"
    )

    if "steam_minutes_24h" in modeling_df.columns:
        print(
            f"Rows with Steam features present: "
            f"{modeling_df['steam_minutes_24h'].notna().sum():,}"
        )

        print(
            f"Rows with non-zero Steam gameplay: "
            f"{(modeling_df['steam_minutes_24h'] > 0).sum():,}"
        )


if __name__ == "__main__":
    main()


