from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


from docx import Document
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns




PROJECT_DIR = Path(__file__).resolve().parent
CLEAN_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "raw" / "clean"
FINAL_DATASET_PATH = CLEAN_DIR / "modeling_dataset_V2.csv.gz"
STEAM_SUBSET_DATASET_PATH = CLEAN_DIR / "modeling_dataset_V2_steam_subset.csv.gz"
STEAM_FEATURE_COLS = [
    "session_count_24h",
    "steam_minutes_24h",
    "steam_unique_games_24h",
    "max_session_length_24h",
]
CATEGORICAL_FEATURE_COLS = [
    "country",
    "geo_area",
    "gender",
    "ethnicity",
    "edu_level",
    "marital_status",
    "political_party",
    "employment",
    "sleep_diary_quality",
    "sleep_diary_day_type",
]

EDA_DIR = PROJECT_DIR / "eda_v2_steam_subset"
EDA_PLOTS_DIR = EDA_DIR / "plots"
EDA_NUMERIC_PLOTS_DIR = EDA_PLOTS_DIR / "numeric_features"
EDA_CATEGORICAL_PLOTS_DIR = EDA_PLOTS_DIR / "categorical_features"
EDA_TABLES_DIR = EDA_DIR / "tables"
EDA_EXCEL_PATH = EDA_DIR / "eda_results_v2.xlsx"
EDA_SUMMARY_DOCX_PATH = EDA_DIR / "eda_summary_v2.docx"
EDA_GENERAL_INFO_PATH = EDA_TABLES_DIR / "dataset_general_info.csv"
EDA_NUMERIC_FEATURE_SUMMARY_PATH = EDA_TABLES_DIR / "numeric_feature_summary.csv"
EDA_TARGET_OUTLIER_NOTE_PATH = EDA_TABLES_DIR / "target_outlier_note.txt"
EDA_LEAKAGE_FLAGS_PATH = EDA_TABLES_DIR / "potential_leakage_flags.csv"
EDA_OTHER_TARGET_CORR_PATH = EDA_TABLES_DIR / "other_feature_target_correlation.csv"
EDA_GAMING_TARGET_CORR_PATH = EDA_TABLES_DIR / "gaming_feature_target_correlation_by_coverage.csv"



def ensure_eda_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_NUMERIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_CATEGORICAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_TABLES_DIR.mkdir(parents=True, exist_ok=True)

BINARY_COLS = [
    "steam_uses_family",
    "care_children",
    "care_elderly",
    "care_disability",
    "care_none",
    "care_prefer_not_say",
    "care_other",
    "played24hr",
    "had_stress",
    "social_gaming_4",
    "social_gaming_5",
    "social_gaming_6",
    "social_gaming_7",
]

def pretty_label(name: str) -> str:
    """Convert snake_case variable names into readable plot labels."""
    label_map = {
        "pid": "Participant ID",
        "survey_ts": "Survey Timestamp",
        "affective_valence": "Affective Valence",
        "steam_minutes_24h": "Steam Minutes 24h",
        "session_count_24h": "Session Count 24h",
        "steam_unique_games_24h": "Steam Unique Games 24h",
        "max_session_length_24h": "Max Session Length 24h",
        "self_reported_weekly_play": "Self-reported Weekly Play",
        "played24hr": "Played in Previous 24h",
    }
    if name in label_map:
        return label_map[name]
    return name.replace("_", " ").title()


def add_bar_labels(ax, fmt: str = "{:.3f}") -> None:
    """Add numeric labels to bars."""
    for patch in ax.patches:
        width = patch.get_width()
        height = patch.get_height()
        x = patch.get_x() + width / 2
        y = patch.get_y() + height

        if width == 0 and height == 0:
            continue

        if patch.get_width() > patch.get_height():
            # horizontal bar
            ax.text(
                width,
                patch.get_y() + patch.get_height() / 2,
                f" {width:.3f}",
                va="center",
                ha="left" if width >= 0 else "right",
                fontsize=9,
            )
        else:
            # vertical bar
            ax.text(
                x,
                y,
                fmt.format(height),
                ha="center",
                va="bottom",
                fontsize=9,
            )


def save_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
def summarize_dataset_structure(
    modeling_df: pd.DataFrame,
) -> dict[str, object]:
    available_binary_cols = [
        col for col in BINARY_COLS
        if col in modeling_df.columns
    ]

    numeric_cols_all = [
        col for col in modeling_df.columns
        if pd.api.types.is_numeric_dtype(modeling_df[col])
    ]

    continuous_numeric_cols = [
        col for col in numeric_cols_all
        if col not in available_binary_cols
    ]

    categorical_cols = [
        col for col in modeling_df.columns
        if col not in numeric_cols_all
    ]

    total_cols = len(modeling_df.columns) or 1

    dtype_per_column = pd.DataFrame(
        {
            "column": modeling_df.columns,
            "dtype": [
                str(modeling_df[col].dtype)
                for col in modeling_df.columns
            ],
            "semantic_type": [
                "binary"
                if col in available_binary_cols
                else "continuous_numeric"
                if col in continuous_numeric_cols
                else "categorical_or_other"
                for col in modeling_df.columns
            ],
        }
    )

    column_type_split = pd.DataFrame(
        [
            {
                "column_group": "continuous_numeric",
                "n_columns": int(len(continuous_numeric_cols)),
                "pct_columns": round(len(continuous_numeric_cols) / total_cols * 100, 2),
                "columns": ", ".join(continuous_numeric_cols),
            },
            {
                "column_group": "binary",
                "n_columns": int(len(available_binary_cols)),
                "pct_columns": round(len(available_binary_cols) / total_cols * 100, 2),
                "columns": ", ".join(available_binary_cols),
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
        "continuous_numeric_cols": continuous_numeric_cols,
        "binary_cols": available_binary_cols,
        "categorical_cols": categorical_cols,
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
    ax.hist(target, bins=20, edgecolor="white")
    ax.set_title("Distribution of Affective Valence", fontsize=14, pad=12)
    ax.set_xlabel(pretty_label(target_col), fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    save_figure(fig, hist_path)

    box_path = EDA_PLOTS_DIR / f"{target_col}_boxplot.png"
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.boxplot(target, vert=False)
    ax.set_title("Boxplot of Affective Valence", fontsize=14, pad=12)
    ax.set_xlabel(pretty_label(target_col), fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    save_figure(fig, box_path)

    return summary, outlier_rows, hist_path, box_path


def write_target_outlier_note(target_col: str = "affective_valence") -> None:
    note = (
        f"Outliers for {target_col} are flagged using the 1.5 * IQR rule.\n"
        "This function only flags potential outliers and does not remove them automatically.\n"
        "Keep or remove decisions should be made using domain knowledge, measurement validity, and model sensitivity checks.\n"
    )
    EDA_TARGET_OUTLIER_NOTE_PATH.write_text(note, encoding="utf-8")


def categorical_frequency_tables(
    modeling_df: pd.DataFrame,
    max_plot_categories: int = 15,
    skip_plot_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[Path]]:

    if skip_plot_cols is None:
        skip_plot_cols = ["geo_area"]

    categorical_cols = [
        col for col in CATEGORICAL_FEATURE_COLS
        if col in modeling_df.columns
    ]

    frequency_tables: list[pd.DataFrame] = []
    plot_paths: list[Path] = []

    for column_name in categorical_cols:
        counts = (
            modeling_df[column_name]
            .fillna("<missing>")
            .astype(str)
            .value_counts(dropna=False)
        )

        freq = counts.rename_axis("category").reset_index(name="count")
        freq.insert(0, "column", column_name)
        freq["pct"] = (freq["count"] / max(len(modeling_df), 1) * 100).round(2)
        freq["is_rare_under_1pct"] = freq["pct"] < 1.0
        frequency_tables.append(freq)

        if column_name in skip_plot_cols:
            continue

        if len(counts) <= 1:
            continue

        plot_counts = counts

        if len(counts) > max_plot_categories:
            top_counts = counts.head(max_plot_categories)
            other_count = counts.iloc[max_plot_categories:].sum()

            if other_count > 0:
                plot_counts = pd.concat(
                    [
                        top_counts,
                        pd.Series({"<other_categories>": other_count}),
                    ]
                )
            else:
                plot_counts = top_counts

        fig, ax = plt.subplots(figsize=(10, 5.5))
        plot_counts.plot(kind="bar", ax=ax)

        ax.set_title(f"Frequency of {pretty_label(column_name)}", fontsize=14, pad=12)
        ax.set_xlabel(pretty_label(column_name), fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.tick_params(axis="x", rotation=35, labelsize=10)
        ax.tick_params(axis="y", labelsize=10)

        add_bar_labels(ax, fmt="{:.0f}")

        plot_path = EDA_CATEGORICAL_PLOTS_DIR / f"categorical_{column_name}_frequency.png"
        save_figure(fig, plot_path)
        plot_paths.append(plot_path)

    if not frequency_tables:
        return (
            pd.DataFrame(
                columns=["column", "category", "count", "pct", "is_rare_under_1pct"]
            ),
            plot_paths,
        )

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

    available_binary_cols = [
        col for col in BINARY_COLS
        if col in numeric_df.columns
    ]

    numeric_df = numeric_df.drop(columns=available_binary_cols, errors="ignore")

    plot_paths: list[Path] = []

    for column_name in numeric_df.columns:
        series = numeric_df[column_name].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(series, bins=bins, edgecolor="white")

        ax.set_title(f"Distribution of {pretty_label(column_name)}", fontsize=14, pad=12)
        ax.set_xlabel(pretty_label(column_name), fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.tick_params(axis="both", labelsize=10)

        plot_path = EDA_NUMERIC_PLOTS_DIR / f"numeric_{column_name}_histogram.png"
        save_figure(fig, plot_path)
        plot_paths.append(plot_path)

    return plot_paths

def binary_frequency_table(modeling_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for col in BINARY_COLS:
        if col not in modeling_df.columns:
            continue

        counts = modeling_df[col].value_counts(dropna=False)
        total = len(modeling_df)

        rows.append(
            {
                "column": col,
                "count_0": int(counts.get(0, 0)),
                "count_1": int(counts.get(1, 0)),
                "count_missing": int(modeling_df[col].isna().sum()),
                "pct_0": round(float(counts.get(0, 0) / total * 100), 2),
                "pct_1": round(float(counts.get(1, 0) / total * 100), 2),
                "pct_missing": round(float(modeling_df[col].isna().mean() * 100), 2),
            }
        )

    return pd.DataFrame(rows)

def get_platform_feature_columns(modeling_df: pd.DataFrame) -> list[str]:
    return [
        col for col in STEAM_FEATURE_COLS
        if col in modeling_df.columns
    ]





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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:

    steam_feature_cols = get_platform_feature_columns(modeling_df)

    gaming_feature_cols = [
        col for col in steam_feature_cols
        if pd.api.types.is_numeric_dtype(modeling_df[col])
    ]

    if not gaming_feature_cols:
        empty = pd.DataFrame()
        return (
            empty,
            empty,
            empty,
            empty,
            EDA_PLOTS_DIR / "steam_behavioral_feature_correlation_heatmap.png",
        )

    # -----------------------------
    # Feature-target correlations
    # -----------------------------
    gaming_target_corr = build_feature_target_correlation_table(
        modeling_df=modeling_df,
        feature_cols=gaming_feature_cols,
        target_col=target_col,
        coverage_group="steam_subset",
    )

    # -----------------------------
    # Correlation matrix
    # -----------------------------
    gaming_numeric_df = modeling_df[gaming_feature_cols].copy()

    corr_matrix = gaming_numeric_df.corr(
        numeric_only=True
    )

    # -----------------------------
    # High correlation pairs
    # -----------------------------
    high_pairs = []

    corr_cols = list(corr_matrix.columns)

    for idx_a in range(len(corr_cols)):
        for idx_b in range(idx_a + 1, len(corr_cols)):

            corr_value = corr_matrix.iloc[idx_a, idx_b]

            if (
                pd.notna(corr_value)
                and abs(corr_value) >= high_corr_threshold
            ):

                high_pairs.append(
                    {
                        "feature_a": corr_cols[idx_a],
                        "feature_b": corr_cols[idx_b],
                        "corr": round(float(corr_value), 4),
                        "abs_corr": round(float(abs(corr_value)), 4),
                    }
                )

    high_corr_pairs = (
        pd.DataFrame(high_pairs)
        .sort_values("abs_corr", ascending=False)
        .reset_index(drop=True)
        if high_pairs
        else pd.DataFrame(
            columns=[
                "feature_a",
                "feature_b",
                "corr",
                "abs_corr",
            ]
        )
    )

    # -----------------------------
    # Low variance screening
    # -----------------------------
    variance_df = pd.DataFrame(
        {
            "feature": gaming_numeric_df.columns,
            "variance": [
                float(
                    gaming_numeric_df[col].var(skipna=True)
                )
                for col in gaming_numeric_df.columns
            ],
            "n_unique": [
                int(
                    gaming_numeric_df[col].nunique(
                        dropna=True
                    )
                )
                for col in gaming_numeric_df.columns
            ],
        }
    )

    low_variance = (
        variance_df
        .sort_values("variance")
        .reset_index(drop=True)
    )

    # -----------------------------
    # Leakage screening
    # -----------------------------
    leakage_flags = gaming_target_corr.loc[
        gaming_target_corr[
            "abs_corr_with_target"
        ].notna()
        & (
            gaming_target_corr[
                "abs_corr_with_target"
            ] >= leakage_threshold
        ),
        [
            "coverage_group",
            "feature",
            "corr_with_target",
            "abs_corr_with_target",
        ],
    ].copy()

    if not leakage_flags.empty:

        leakage_flags["reason"] = (
            f"High absolute correlation with "
            f"{target_col}; review for potential "
            f"leakage or post-outcome information."
        )

    else:

        leakage_flags = pd.DataFrame(
            columns=[
                "coverage_group",
                "feature",
                "corr_with_target",
                "abs_corr_with_target",
                "reason",
            ]
        )

    # -----------------------------
    # Heatmap visualization
    # -----------------------------
    corr_matrix_plot = (
        corr_matrix.round(3)
        .rename(
            index=pretty_label,
            columns=pretty_label,
        )
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        corr_matrix_plot,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot=True,
        fmt=".3f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={
            "shrink": 0.8,
            "label": "Pearson Correlation",
        },
        ax=ax,
    )

    ax.set_title(
        "Correlation Heatmap of Steam Behavioral Features",
        fontsize=14,
        pad=14,
    )

    ax.tick_params(
        axis="x",
        rotation=35,
        labelsize=10,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
        labelsize=10,
    )

    heatmap_path = (
        EDA_PLOTS_DIR
        / "steam_behavioral_feature_correlation_heatmap.png"
    )

    save_figure(fig, heatmap_path)

    return (
        gaming_target_corr,
        high_corr_pairs,
        low_variance,
        leakage_flags,
        heatmap_path,
    )


def save_feature_target_correlation_barplot(
    other_target_corr_df: pd.DataFrame,
    gaming_target_corr_df: pd.DataFrame,
    target_col: str = "affective_valence",
    top_n: int = 15,
) -> Path:
    """Plot strongest feature-target correlations for numeric and binary predictors."""

    gaming_df = gaming_target_corr_df.copy()
    if not gaming_df.empty:
        gaming_df = gaming_df.rename(
            columns={
                "corr_with_target": "association_value",
                "abs_corr_with_target": "abs_association_value",
            }
        )
        gaming_df["feature_type"] = "steam_behavioral"
        gaming_df["metric"] = "pearson_corr"

    other_df = other_target_corr_df.copy()
    if not other_df.empty:
        other_df = other_df[
            other_df["metric"].eq("pearson_corr")
        ].copy()

    combined_df = pd.concat(
        [
            gaming_df[
                ["feature", "feature_type", "metric", "association_value", "abs_association_value"]
            ],
            other_df[
                ["feature", "feature_type", "metric", "association_value", "abs_association_value"]
            ],
        ],
        ignore_index=True,
    )

    combined_df = combined_df.dropna(subset=["association_value"])
    combined_df = combined_df.sort_values(
        "abs_association_value",
        ascending=False,
    ).head(top_n)

    plot_path = EDA_PLOTS_DIR / "feature_target_correlation_barplot.png"

    if combined_df.empty:
        return plot_path

    combined_df = combined_df.sort_values("association_value")
    labels = [pretty_label(x) for x in combined_df["feature"]]

    fig, ax = plt.subplots(figsize=(9, max(5, 0.38 * len(combined_df))))
    ax.barh(labels, combined_df["association_value"].astype(float))

    ax.axvline(0, linewidth=1)
    ax.set_title(
        f"Top Feature Correlations with {pretty_label(target_col)}",
        fontsize=14,
        pad=12,
    )
    ax.set_xlabel("Pearson Correlation", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)

    for patch in ax.patches:
        value = patch.get_width()
        ax.text(
            value,
            patch.get_y() + patch.get_height() / 2,
            f" {value:.3f}" if value >= 0 else f"{value:.3f} ",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
        )

    save_figure(fig, plot_path)
    return plot_path


def all_feature_high_correlation_pairs(
    modeling_df: pd.DataFrame,
    target_col: str = "affective_valence",
    high_corr_threshold: float = 0.8,
) -> pd.DataFrame:
    """Detect high correlations among all non-ID, non-target modeling features.
    """

    excluded_cols = {"pid", "survey_ts", target_col}

    feature_df = modeling_df[
        [col for col in modeling_df.columns if col not in excluded_cols]
    ].copy()

    if feature_df.empty:
        return pd.DataFrame(
            columns=["feature_a", "feature_b", "corr", "abs_corr"]
        )

    # Drop columns with all missing values
    feature_df = feature_df.dropna(axis=1, how="all")

    numeric_cols = [
        col for col in feature_df.columns
        if pd.api.types.is_numeric_dtype(feature_df[col])
    ]

    categorical_cols = [
        col for col in feature_df.columns
        if col not in numeric_cols
    ]

    encoded_parts = []

    if numeric_cols:
        encoded_parts.append(feature_df[numeric_cols])

    if categorical_cols:
        categorical_encoded = pd.get_dummies(
            feature_df[categorical_cols],
            dummy_na=False,
            drop_first=False,
        )
        encoded_parts.append(categorical_encoded)

    if not encoded_parts:
        return pd.DataFrame(
            columns=["feature_a", "feature_b", "corr", "abs_corr"]
        )

    encoded_df = pd.concat(encoded_parts, axis=1)

    # Remove constant columns because correlation is undefined
    encoded_df = encoded_df.loc[:, encoded_df.nunique(dropna=True) > 1]

    if encoded_df.shape[1] < 2:
        return pd.DataFrame(
            columns=["feature_a", "feature_b", "corr", "abs_corr"]
        )

    corr_matrix = encoded_df.corr(numeric_only=True)

    high_pairs = []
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

    if high_pairs:
        return (
            pd.DataFrame(high_pairs)
            .sort_values("abs_corr", ascending=False)
            .reset_index(drop=True)
        )

    return pd.DataFrame(
        columns=["feature_a", "feature_b", "corr", "abs_corr"]
    )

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
    target_summary_df: pd.DataFrame,
    outlier_rows_df: pd.DataFrame,
    categorical_freq_df: pd.DataFrame,
    binary_freq_df: pd.DataFrame,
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
    target_summary_df.to_csv(EDA_TABLES_DIR / "target_numeric_summary.csv", index=False)
    outlier_rows_df.to_csv(EDA_TABLES_DIR / "target_iqr_outlier_rows.csv", index=False)
    categorical_freq_df.to_csv(EDA_TABLES_DIR / "categorical_frequency_tables.csv", index=False)
    binary_freq_df.to_csv(EDA_TABLES_DIR / "binary_frequency_table.csv", index=False)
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

def build_steam_subset(modeling_df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with complete Steam telemetry features for Steam-only EDA/modeling."""

    missing_cols = [
        col for col in STEAM_FEATURE_COLS
        if col not in modeling_df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing Steam feature columns: {missing_cols}")

    steam_subset = modeling_df[
        modeling_df[STEAM_FEATURE_COLS].notna().all(axis=1)
    ].copy()

    if "survey_ts" in steam_subset.columns:
        steam_subset["survey_ts"] = pd.to_datetime(
            steam_subset["survey_ts"],
            utc=True,
            errors="coerce",
        )
        steam_subset = steam_subset.sort_values(["pid", "survey_ts"])

    steam_subset = steam_subset.reset_index(drop=True)

    return steam_subset

def build_categorical_level_frequency_tables(
    modeling_df: pd.DataFrame,
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Summarize category frequencies and identify rare levels."""

    rows = []

    for col in categorical_cols:

        if col not in modeling_df.columns:
            continue

        value_counts = (
            modeling_df[col]
            .astype("string")
            .fillna("<missing>")
            .value_counts(dropna=False, normalize=True)
        )

        raw_counts = (
            modeling_df[col]
            .astype("string")
            .fillna("<missing>")
            .value_counts(dropna=False)
        )

        for category, pct in value_counts.items():

            rows.append(
                {
                    "feature": col,
                    "category": category,
                    "count": int(raw_counts[category]),
                    "pct": round(float(pct * 100), 4),
                    "is_rare_lt_1pct": bool(pct < 0.01),
                    "is_rare_lt_5pct": bool(pct < 0.05),
                }
            )

    out = pd.DataFrame(rows)

    if not out.empty:
        out = out.sort_values(
            ["feature", "pct"],
            ascending=[True, False],
        ).reset_index(drop=True)

    return out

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
    

    target_summary_df, outlier_rows_df, hist_path, box_path = target_diagnostics(
        modeling_df,
        target_col=target_col,
    )
    numeric_hist_paths = save_numeric_feature_histograms(modeling_df)
    categorical_freq_df, categorical_plot_paths = categorical_frequency_tables(modeling_df)
    binary_freq_df = binary_frequency_table(modeling_df)
    missingness_heatmap_path = save_missingness_heatmap(modeling_df)
    other_target_corr_df = other_feature_target_correlations(
        modeling_df,
        target_col=target_col,
    )
    gaming_target_corr_df, high_corr_pairs_df, low_variance_df, leakage_flags_df, corr_heatmap_path = gaming_feature_correlation_outputs(
        modeling_df,
        target_col=target_col,
    )
    
    feature_target_corr_plot_path = save_feature_target_correlation_barplot(
        other_target_corr_df=other_target_corr_df,
        gaming_target_corr_df=gaming_target_corr_df,
        target_col=target_col,
        top_n=15,
    )

    all_high_corr_pairs_df = all_feature_high_correlation_pairs(
        modeling_df,
        target_col=target_col,
        high_corr_threshold=0.8,
    )
    all_high_corr_pairs_df.to_csv(
        EDA_TABLES_DIR / "all_feature_high_correlation_pairs.csv",
        index=False,
    )

    rare_level_cols = [
        "country",
        "gender",
        "ethnicity",
        "edu_lecel",
        "marital_status",
        "political_party",
        "employment",
        "sleep_diary_quality",
        "sleep_diary_day_type",
        "geo_area",

    ]

    categorical_level_summary_df = (
        build_categorical_level_frequency_tables(
            modeling_df=modeling_df,
            categorical_cols=rare_level_cols,
        )
    )

    categorical_level_summary_df.to_csv(
    EDA_TABLES_DIR / "categorical_level_frequency_summary.csv",
    index=False,
)
    write_target_outlier_note(target_col=target_col)

    save_eda_tables(
        general_info_df=general_info_df,
        overview_df=overview_df,
        numeric_summary_df=numeric_summary_df,
        missingness_df=missingness_df,
        target_summary_df=target_summary_df,
        outlier_rows_df=outlier_rows_df,
        categorical_freq_df=categorical_freq_df,
        binary_freq_df=binary_freq_df,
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
        feature_target_corr_plot_path,
    ] + numeric_hist_paths[:4] + categorical_plot_paths[:4]

    save_eda_summary_doc(
        modeling_df=modeling_df,
        general_info_df=general_info_df,
        overview_df=overview_df,
        missingness_df=missingness_df,
        target_summary_df=target_summary_df,
        other_target_corr_df=other_target_corr_df,
        gaming_target_corr_df=gaming_target_corr_df,
        high_corr_pairs_df=high_corr_pairs_df,
        leakage_flags_df=leakage_flags_df,
        low_variance_df=low_variance_df,
        key_plot_paths=summary_plot_paths,
    )





def main() -> None:
    print("Loading full modeling_dataset_V2...")
    modeling_df = pd.read_csv(FINAL_DATASET_PATH)

    if "survey_ts" in modeling_df.columns:
        modeling_df["survey_ts"] = pd.to_datetime(
            modeling_df["survey_ts"],
            utc=True,
            errors="coerce",
        )

    print(f"Full modeling dataset shape: {modeling_df.shape}")

    print("Building Steam-only subset...")
    steam_subset_df = build_steam_subset(modeling_df)

    steam_subset_df.to_csv(
        STEAM_SUBSET_DATASET_PATH,
        index=False,
        compression="gzip",
    )

    print(f"Saved Steam subset: {STEAM_SUBSET_DATASET_PATH}")
    print(f"Steam subset shape: {steam_subset_df.shape}")

    print("Running EDA V2 on Steam-only subset...")
    run_stage4_eda(steam_subset_df, target_col="affective_valence")

    print(f"Saved EDA Excel: {EDA_EXCEL_PATH}")
    print(f"Saved EDA Word summary: {EDA_SUMMARY_DOCX_PATH}")
    print(f"Saved EDA plots: {EDA_PLOTS_DIR}")
    print(f"Saved EDA tables: {EDA_TABLES_DIR}")


if __name__ == "__main__":
    main()


