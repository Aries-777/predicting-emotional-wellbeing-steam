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

SURVEY_DAILY_PATH = RAW_DIR / "survey_daily_raw.csv.gz"
NINTENDO_PATH = RAW_DIR / "telemetry_nintendo_raw.csv.gz"
STEAM_PATH = RAW_DIR / "telemetry_steam_raw.csv.gz"

SURVEY_DAILY_CLEAN_PATH = CLEAN_DIR / "survey_daily_clean.csv.gz"
NINTENDO_CLEAN_PATH = CLEAN_DIR / "telemetry_nintendo_clean.csv.gz"
STEAM_CLEAN_PATH = CLEAN_DIR / "telemetry_steam_clean.csv.gz"
CLEANING_REPORT_PATH = CLEAN_DIR / "cleaning_report.csv"
FINAL_DATASET_PATH = CLEAN_DIR / "modeling_dataset.csv.gz"
CODEBOOK_PATH = PROJECT_DIR / "open-play-1.1.0" / "codebook.xlsx"

EDA_DIR = PROJECT_DIR / "EDA"
EDA_PLOTS_DIR = EDA_DIR / "plots"
EDA_TABLES_DIR = EDA_DIR / "tables"
EDA_EXCEL_PATH = EDA_DIR / "eda_results.xlsx"
EDA_SUMMARY_DOCX_PATH = EDA_DIR / "eda_summary.docx"

NINTENDO_NON_GAME_KEYWORDS = [
    "eshop",
    "nintendo switch online",
    "netflix",
    "youtube",
    "hulu",
    "crunchyroll",
    "browser",
    "settings",
    "album",
    "news",
]


@dataclass
class CleaningSummary:
    table_name: str
    rows_input: int
    rows_output: int
    rows_removed: int



def ensure_output_dir() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def ensure_eda_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_TABLES_DIR.mkdir(parents=True, exist_ok=True)



def clean_survey_daily(path: Path) -> tuple[pd.DataFrame, CleaningSummary]:
    df = pd.read_csv(path)
    rows_input = len(df)

    # Keep all waves; remove duplicates by pid + date and keep latest timestamp.
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.sort_values(["pid", "date"]).drop_duplicates(subset=["pid", "date"], keep="last")

    rows_output = len(df)
    return (
        df,
        CleaningSummary(
            table_name="survey_daily",
            rows_input=rows_input,
            rows_output=rows_output,
            rows_removed=rows_input - rows_output,
        ),
    )



def remove_nintendo_non_game_rows(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    escaped = [re.escape(keyword) for keyword in keywords]
    pattern = "|".join(escaped)
    is_non_game = df["title_id"].fillna("").str.lower().str.contains(pattern, regex=True)
    return df.loc[~is_non_game].copy()



def merge_adjacent_sessions(df: pd.DataFrame, gap_minutes: int = 1) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    merged_rows: list[dict[str, object]] = []
    gap = pd.Timedelta(minutes=gap_minutes)

    for _, group in df.sort_values(["pid", "title_id", "session_start", "session_end"]).groupby(["pid", "title_id"], sort=False):
        current = group.iloc[0].to_dict()

        for _, row in group.iloc[1:].iterrows():
            start = row["session_start"]
            end = row["session_end"]
            current_end = current["session_end"]

            if pd.isna(start) or pd.isna(end) or pd.isna(current_end):
                merged_rows.append(current)
                current = row.to_dict()
                continue

            if start <= current_end + gap:
                if end > current_end:
                    current["session_end"] = end
            else:
                merged_rows.append(current)
                current = row.to_dict()

        merged_rows.append(current)

    out = pd.DataFrame(merged_rows)
    out["duration_minutes"] = (
        (out["session_end"] - out["session_start"]).dt.total_seconds() / 60.0
    )
    return out



def flag_three_plus_concurrent_sessions(df: pd.DataFrame) -> pd.Series:
    flagged = pd.Series(False, index=df.index)

    for _, group in df.sort_values(["pid", "session_start", "session_end"]).groupby("pid", sort=False):
        active: list[tuple[pd.Timestamp, int]] = []

        for idx, row in group.iterrows():
            start = row["session_start"]
            end = row["session_end"]

            if pd.isna(start) or pd.isna(end):
                continue

            while active and active[0][0] <= start:
                heapq.heappop(active)

            if len(active) >= 2:
                flagged.loc[idx] = True
                for _, active_idx in active:
                    flagged.loc[active_idx] = True

            heapq.heappush(active, (end, idx))

    return flagged



def clean_nintendo(path: Path) -> tuple[pd.DataFrame, CleaningSummary]:
    df = pd.read_csv(path)
    rows_input = len(df)

    df["session_start"] = pd.to_datetime(df["session_start"], utc=True, errors="coerce")
    df["session_end"] = pd.to_datetime(df["session_end"], utc=True, errors="coerce")

    df = df.dropna(subset=["session_start", "session_end"]).copy()
    df["duration_minutes"] = (df["session_end"] - df["session_start"]).dt.total_seconds() / 60.0
    df = df.loc[df["duration_minutes"] > 0].copy()

    df = df.drop_duplicates(subset=["pid", "session_start", "session_end", "title_id"], keep="first")
    df = remove_nintendo_non_game_rows(df, NINTENDO_NON_GAME_KEYWORDS)
    df = merge_adjacent_sessions(df, gap_minutes=1)


    df["duration_minutes"] = (df["session_end"] - df["session_start"]).dt.total_seconds() / 60.0

    now_utc = pd.Timestamp.now(tz="UTC")
    bad_future = (df["session_start"] > now_utc) | (df["session_end"] > now_utc)
    long_sessions = df["duration_minutes"] > 8 * 60
    very_short_sessions = df["duration_minutes"] < 1
    concurrency_3plus = flag_three_plus_concurrent_sessions(df)

    keep_mask = ~(bad_future | long_sessions | very_short_sessions | concurrency_3plus)
    df = df.loc[keep_mask].copy()

    rows_output = len(df)
    return (
        df,
        CleaningSummary(
            table_name="telemetry_nintendo",
            rows_input=rows_input,
            rows_output=rows_output,
            rows_removed=rows_input - rows_output,
        ),
    )



def clean_steam(path: Path) -> tuple[pd.DataFrame, CleaningSummary]:
    df = pd.read_csv(path)
    rows_input = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["playtime_forever"] = pd.to_numeric(df["playtime_forever"], errors="coerce")
    df = df.dropna(subset=["timestamp", "playtime_forever"]).copy()
    df = df.drop_duplicates(subset=["pid", "title_id", "timestamp", "playtime_forever"]).copy()
    df = df.sort_values(["pid", "title_id", "timestamp"]).copy()
    # --- compute within-game cumulative diff ---
    grouped = df.groupby(["pid", "title_id"], sort=False)
    df["time_diff_min"] = grouped["timestamp"].diff().dt.total_seconds().div(60)
    diff_minutes = grouped["playtime_forever"].diff()
    # quality flags for later inspection
    df["playtime_reset"] = diff_minutes < 0
    df["raw_diff_over_60"] = diff_minutes > 60
    df["hourly_minutes_raw"] = diff_minutes.fillna(0)
    # clean impossible values
    df["hourly_minutes_raw"] = df["hourly_minutes_raw"].clip(lower=0, upper=60)
    # --- assign each record to a natural hour bucket ---
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    # --- sum playtime within pid-hour-game first ---
    per_game_hour = (
        df.groupby(["pid", "hour_bucket", "title_id"], as_index=False, sort=False)
        .agg(
            hourly_minutes_raw=("hourly_minutes_raw", "sum"),
            records_in_hour=("timestamp", "size"),
            latest_timestamp=("timestamp", "max"),
            steam_id=("steam_id", "first") if "steam_id" in df.columns else ("title_id", "first"),
            game_ref=("game_ref", "first") if "game_ref" in df.columns else ("title_id", "first"),
            had_playtime_reset=("playtime_reset", "max"),
            had_raw_diff_over_60=("raw_diff_over_60", "max"),
        )
    )

    per_game_hour["hourly_minutes_raw"] = per_game_hour["hourly_minutes_raw"].clip(lower=0, upper=60)
    total_per_hour = per_game_hour.groupby(["pid", "hour_bucket"], sort=False)["hourly_minutes_raw"].transform("sum")
    scale = (60 / total_per_hour).where(total_per_hour > 60, other=1.0)

    per_game_hour["steam_hour_total_before_scaling"] = total_per_hour
    per_game_hour["steam_hour_scaled"] = total_per_hour > 60
    per_game_hour["hourly_minutes_clean"] = per_game_hour["hourly_minutes_raw"] * scale

    # make helper columns for later 24h features / session proxy
    per_game_hour["hour_has_play"] = per_game_hour["hourly_minutes_clean"] > 0

    rows_output = len(per_game_hour)

    return (
        per_game_hour.sort_values(["pid", "hour_bucket", "title_id"]).reset_index(drop=True),
        CleaningSummary(
            table_name="telemetry_steam",
            rows_input=rows_input,
            rows_output=rows_output,
            rows_removed=rows_input - len(df),  # rows removed during invalid/drop-duplicate stage
        ),
    )



def save_clean_outputs(
    survey_daily: pd.DataFrame,
    nintendo: pd.DataFrame,
    steam: pd.DataFrame,
    summaries: list[CleaningSummary],
) -> None:
    survey_daily.to_csv(SURVEY_DAILY_CLEAN_PATH, index=False, compression="gzip")
    nintendo.to_csv(NINTENDO_CLEAN_PATH, index=False, compression="gzip")
    steam.to_csv(STEAM_CLEAN_PATH, index=False, compression="gzip")

    report_df = pd.DataFrame([summary.__dict__ for summary in summaries])
    report_df.to_csv(CLEANING_REPORT_PATH, index=False)



# ---------------------------------------------------------------------------
# Stage 2 – Aggregation: gaming features in the 24 h window before each survey
# ---------------------------------------------------------------------------
def build_steam_player_hour_table(steam: pd.DataFrame) -> pd.DataFrame:
    """
    Convert cleaned Steam game-hour data into player-hour data.
    """
    steam_hour = steam[["pid", "hour_bucket", "hourly_minutes_clean"]].copy()
    steam_hour["hour_bucket"] = pd.to_datetime(steam_hour["hour_bucket"], utc=True)

    player_hour = (
        steam_hour.groupby(["pid", "hour_bucket"], as_index=False)
        .agg(total_minutes_hour=("hourly_minutes_clean", "sum"))
    )

    player_hour["has_play"] = player_hour["total_minutes_hour"] > 0
    player_hour = player_hour.sort_values(["pid", "hour_bucket"]).reset_index(drop=True)

    return player_hour

def aggregate_steam_24h(steam: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Steam gameplay features within the 24 complete hourly buckets
    preceding each participant's survey timestamp.
    Features produced (per pid × survey_ts):
      steam_minutes_24h        – total play minutes
      steam_unique_games_24h   – distinct games played
    """
    survey_keys = survey[["pid", "survey_ts"]].drop_duplicates().copy()
    survey_keys["survey_ts"] = pd.to_datetime(survey_keys["survey_ts"], utc=True)

    steam_sub = steam[["pid", "hour_bucket", "hourly_minutes_clean", "title_id"]].copy()
    steam_sub["hour_bucket"] = pd.to_datetime(steam_sub["hour_bucket"], utc=True)

    merged = survey_keys.merge(steam_sub, on="pid", how="left")

    # Use the 24 complete hourly buckets before the survey hour
    window_end = merged["survey_ts"].dt.floor("h")
    window_start = window_end - pd.Timedelta(hours=24)

    in_window = (
        (merged["hour_bucket"] >= window_start) &
        (merged["hour_bucket"] < window_end)
    )
    windowed = merged.loc[in_window].copy()

    active = windowed.loc[windowed["hourly_minutes_clean"] > 0].copy()

    total_agg = (
        windowed.groupby(["pid", "survey_ts"], as_index=False)
        .agg(steam_minutes_24h=("hourly_minutes_clean", "sum"))
    )

    active_agg = (
        active.groupby(["pid", "survey_ts"], as_index=False)
        .agg(steam_unique_games_24h=("title_id", "nunique"))
    )

    out = survey_keys.merge(total_agg, on=["pid", "survey_ts"], how="left")
    out = out.merge(active_agg, on=["pid", "survey_ts"], how="left")

    out["steam_minutes_24h"] = out["steam_minutes_24h"].fillna(0)
    out["steam_unique_games_24h"] = out["steam_unique_games_24h"].fillna(0)

    return out

def aggregate_steam_sessions_24h(steam: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Steam session-like features within the 24 complete hourly buckets
    preceding each participant's survey timestamp.

    Session definition (hour-based proxy):
      A session is a contiguous block of active hourly buckets.
      A new session starts when the gap between two active hour buckets is > 1 hour.

    Features produced (per pid × survey_ts):
      session_count_24h        – number of active hour-block sessions in the window
      max_session_length_24h   – maximum summed play minutes across one such session
    """
    survey_keys = survey[["pid", "survey_ts"]].drop_duplicates().copy()
    survey_keys["survey_ts"] = pd.to_datetime(survey_keys["survey_ts"], utc=True)

    player_hour = build_steam_player_hour_table(steam)

    # Keep only active hours for session construction
    player_hour = player_hour.loc[player_hour["has_play"]].copy()

    merged = survey_keys.merge(player_hour, on="pid", how="left")

    # Use the 24 complete hourly buckets before the survey hour
    window_end = merged["survey_ts"].dt.floor("h")
    window_start = window_end - pd.Timedelta(hours=24)

    in_window = (
        (merged["hour_bucket"] >= window_start) &
        (merged["hour_bucket"] < window_end)
    )
    windowed = merged.loc[in_window].copy()

    if windowed.empty:
        out = survey_keys.copy()
        out["session_count_24h"] = 0
        out["max_session_length_24h"] = 0.0
        return out

    windowed = windowed.sort_values(["pid", "survey_ts", "hour_bucket"]).copy()

    gap_hours = (
        windowed.groupby(["pid", "survey_ts"])["hour_bucket"]
        .diff()
        .dt.total_seconds()
        .div(3600)
    )

    windowed["new_session"] = gap_hours.isna() | (gap_hours > 1)
    windowed["session_idx"] = (
        windowed.groupby(["pid", "survey_ts"])["new_session"]
        .cumsum()
    )

    session_count = (
        windowed.groupby(["pid", "survey_ts"], as_index=False)
        .agg(session_count_24h=("new_session", "sum"))
    )

    session_lengths = (
        windowed.groupby(["pid", "survey_ts", "session_idx"], as_index=False)
        .agg(session_minutes=("total_minutes_hour", "sum"))
    )

    max_session = (
        session_lengths.groupby(["pid", "survey_ts"], as_index=False)
        .agg(max_session_length_24h=("session_minutes", "max"))
    )

    out = survey_keys.merge(session_count, on=["pid", "survey_ts"], how="left")
    out = out.merge(max_session, on=["pid", "survey_ts"], how="left")

    out["session_count_24h"] = out["session_count_24h"].fillna(0)
    out["max_session_length_24h"] = out["max_session_length_24h"].fillna(0)

    return out



def aggregate_nintendo_24h(nintendo: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Nintendo session-level data within the 24 complete hourly windows
    preceding each survey timestamp. Sessions crossing the window boundary are
    clipped so that only the overlapping portion is counted.

    Features produced (per pid × survey_ts):
      nintendo_minutes_24h       – total overlapping play minutes
      nintendo_session_count_24h – number of sessions with any overlap
      nintendo_unique_games_24h  – distinct titles played
    """
    survey_keys = survey[["pid", "survey_ts"]].drop_duplicates().copy()
    survey_keys["survey_ts"] = pd.to_datetime(survey_keys["survey_ts"], utc=True)

    nintendo_sub = nintendo[["pid", "session_start", "session_end", "title_id"]].copy()
    nintendo_sub["session_start"] = pd.to_datetime(nintendo_sub["session_start"], utc=True)
    nintendo_sub["session_end"] = pd.to_datetime(nintendo_sub["session_end"], utc=True)

    merged = survey_keys.merge(nintendo_sub, on="pid", how="left")

    # 与 Steam 保持一致：只使用问卷所在小时之前的 24 个完整小时窗口
    merged["window_end"] = merged["survey_ts"].dt.floor("h")
    merged["window_start"] = merged["window_end"] - pd.Timedelta(hours=24)

    in_window = (merged["session_start"] < merged["window_end"]) & (
        merged["session_end"] > merged["window_start"]
    )
    windowed = merged.loc[in_window].copy()

    if windowed.empty:
        out = survey_keys.copy()
        out["nintendo_minutes_24h"] = 0.0
        out["nintendo_session_count_24h"] = 0
        out["nintendo_unique_games_24h"] = 0
        return out

    # Clip sessions to the fixed window boundary
    overlap_start = windowed["session_start"].where(
        windowed["session_start"] > windowed["window_start"],
        windowed["window_start"],
    )
    overlap_end = windowed["session_end"].where(
        windowed["session_end"] < windowed["window_end"],
        windowed["window_end"],
    )

    windowed["overlap_minutes"] = (overlap_end - overlap_start).dt.total_seconds() / 60.0
    windowed = windowed.loc[windowed["overlap_minutes"] > 0].copy()

    agg = (
        windowed.groupby(["pid", "survey_ts"])
        .agg(
            nintendo_minutes_24h=("overlap_minutes", "sum"),
            nintendo_session_count_24h=("overlap_minutes", "count"),
            nintendo_unique_games_24h=("title_id", "nunique"),
        )
        .reset_index()
    )

    out = survey_keys.merge(agg, on=["pid", "survey_ts"], how="left")
    out["nintendo_minutes_24h"] = out["nintendo_minutes_24h"].fillna(0.0)
    out["nintendo_session_count_24h"] = out["nintendo_session_count_24h"].fillna(0)
    out["nintendo_unique_games_24h"] = out["nintendo_unique_games_24h"].fillna(0)

    return out


# ---------------------------------------------------------------------------
# Stage 3 – Merge: one row per pid × daily survey, gaming features attached
# ---------------------------------------------------------------------------


def merge_final_dataset(
    survey: pd.DataFrame,
    steam_agg: pd.DataFrame,
    nintendo_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join gaming aggregations onto the survey anchor table.

    One row per pid × survey_ts is retained from the survey table.
    Gaming aggregation columns are filled with 0 when no gameplay is observed
    in the corresponding 24h window.
    """
    # 防止聚合表意外重复键，避免 merge 后行数膨胀
    steam_agg = steam_agg.drop_duplicates(subset=["pid", "survey_ts"]).copy()
    nintendo_agg = nintendo_agg.drop_duplicates(subset=["pid", "survey_ts"]).copy()

    final = survey.merge(steam_agg, on=["pid", "survey_ts"], how="left")
    final = final.merge(nintendo_agg, on=["pid", "survey_ts"], how="left")

    gaming_cols = [
        col for col in final.columns
        if col.startswith("steam_") or col.startswith("nintendo_")
    ]
    final[gaming_cols] = final[gaming_cols].fillna(0)

    return final


def select_modeling_columns(final: pd.DataFrame) -> pd.DataFrame:
    """Keep only wellbeing targets and gaming-related columns for modeling."""
    requested_base_cols = [
        "pid",
        "survey_ts",
        "affective_valence",
        "life_sat",
        "most_recent_game",
        "most_recent_game_plat",
        "displaced_activity",
    ]

    social_gaming_cols = sorted(
        column_name
        for column_name in final.columns
        if column_name.startswith("social_gaming_")
    )
    aggregated_gaming_cols = sorted(
        column_name
        for column_name in final.columns
        if column_name.startswith("steam_") or column_name.startswith("nintendo_")
    )

    selected_cols = [
        column_name
        for column_name in requested_base_cols + social_gaming_cols + aggregated_gaming_cols
        if column_name in final.columns
    ]

    out = final[selected_cols].copy()
    out = out.sort_values(["pid", "survey_ts"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Stage 4 – EDA outputs based on checklist (excluding Data Source section)
# ---------------------------------------------------------------------------

'''
def load_codebook_lookup(codebook_path: Path) -> dict[str, dict[str, str]]:
    if not codebook_path.exists():
        return {}

    lookup: dict[str, dict[str, str]] = {}
    workbook = pd.ExcelFile(codebook_path)
    for sheet_name in workbook.sheet_names:
        if sheet_name == "Meta-info":
            continue

        sheet_df = pd.read_excel(codebook_path, sheet_name=sheet_name)
        if "Name" not in sheet_df.columns:
            continue

        for row in sheet_df.itertuples(index=False):
            variable_name = str(getattr(row, "Name", "")).strip()
            if not variable_name or variable_name.lower() == "nan":
                continue

            notes = str(getattr(row, "Notes", "")).strip()
            variable_type = str(getattr(row, "Variable_Type", getattr(row, "Variable Type", ""))).strip()
            stem = str(getattr(row, "Survey_Stem_text", getattr(row, "Survey Stem text", ""))).strip()

            description = notes if notes and notes.lower() != "nan" else stem
            if not description or description.lower() == "nan":
                description = "Description unavailable in codebook."

            lookup[variable_name] = {
                "codebook_sheet": sheet_name,
                "codebook_type": variable_type if variable_type and variable_type.lower() != "nan" else "",
                "description": description,
            }
    return lookup


def build_dataset_overview_table(modeling_df: pd.DataFrame, codebook_lookup: dict[str, dict[str, str]]) -> pd.DataFrame:
    derived_descriptions = {
        "steam_minutes_24h": "Derived feature: total Steam gaming minutes in the 24h window before survey submission.",
        "steam_unique_games_24h": "Derived feature: number of unique Steam games played in the 24h window before survey submission.",
        "nintendo_minutes_24h": "Derived feature: total Nintendo gaming minutes overlapping the 24h window before survey submission.",
        "nintendo_session_count_24h": "Derived feature: number of Nintendo sessions overlapping the 24h window before survey submission.",
        "nintendo_unique_games_24h": "Derived feature: number of unique Nintendo games played in the 24h window before survey submission.",
        "survey_ts": "Derived timestamp: survey submission time used as the anchor for 24h feature windows.",
    }

    overview_rows: list[dict[str, object]] = []
    for column_name in modeling_df.columns:
        series = modeling_df[column_name]
        dtype_name = str(series.dtype)

        if pd.api.types.is_numeric_dtype(series):
            broad_type = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            broad_type = "datetime"
        elif pd.api.types.is_string_dtype(series) or dtype_name == "object":
            broad_type = "categorical/text"
        else:
            broad_type = "other"

        codebook_info = codebook_lookup.get(column_name, {})
        description = codebook_info.get("description") or derived_descriptions.get(
            column_name,
            "No direct codebook definition found for this column.",
        )

        overview_rows.append(
            {
                "column": column_name,
                "dtype": dtype_name,
                "broad_type": broad_type,
                "non_missing_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
                "missing_pct": round(float(series.isna().mean() * 100), 2),
                "n_unique": int(series.nunique(dropna=True)),
                "codebook_sheet": codebook_info.get("codebook_sheet", ""),
                "codebook_variable_type": codebook_info.get("codebook_type", ""),
                "description": description,
            }
        )

    return pd.DataFrame(overview_rows)


def build_missingness_table(modeling_df: pd.DataFrame) -> pd.DataFrame:
    missing_df = pd.DataFrame(
        {
            "column": modeling_df.columns,
            "missing_count": modeling_df.isna().sum().values,
            "missing_pct": (modeling_df.isna().mean().values * 100).round(2),
        }
    )
    return missing_df.sort_values("missing_pct", ascending=False).reset_index(drop=True)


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


def target_diagnostics(modeling_df: pd.DataFrame, target_col: str = "affective_valence") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path, Path, Path]:
    target = modeling_df[target_col].dropna().astype(float)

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

    bands = pd.cut(
        target,
        bins=[-0.001, 20, 40, 60, 80, 100],
        labels=["very_low", "low", "mid", "high", "very_high"],
        include_lowest=True,
    )
    class_dist = bands.value_counts(dropna=False).rename_axis("affective_valence_band").reset_index(name="count")

    outlier_rows = modeling_df.loc[outlier_mask, ["pid", "survey_ts", target_col]].copy()

    hist_path = EDA_PLOTS_DIR / "affective_valence_histogram.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(target, bins=20, color="#4C78A8", edgecolor="white")
    ax.set_title("Affective Valence Distribution")
    ax.set_xlabel("affective_valence")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    box_path = EDA_PLOTS_DIR / "affective_valence_boxplot.png"
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.boxplot(target, vert=False)
    ax.set_title("Affective Valence Boxplot")
    ax.set_xlabel("affective_valence")
    fig.tight_layout()
    fig.savefig(box_path, dpi=150)
    plt.close(fig)

    band_plot_path = EDA_PLOTS_DIR / "affective_valence_band_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    class_dist.set_index("affective_valence_band")["count"].plot(kind="bar", ax=ax, color="#59A14F")
    ax.set_title("Affective Valence Class Distribution")
    ax.set_xlabel("Band")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(band_plot_path, dpi=150)
    plt.close(fig)

    return summary, class_dist, outlier_rows, hist_path, box_path, band_plot_path


def categorical_frequency_tables(modeling_df: pd.DataFrame) -> tuple[pd.DataFrame, list[Path]]:
    categorical_cols = [
        col
        for col in modeling_df.columns
        if modeling_df[col].dtype == "object" or str(modeling_df[col].dtype).startswith("string")
    ]

    frequency_tables: list[pd.DataFrame] = []
    plot_paths: list[Path] = []

    for col in categorical_cols:
        counts = modeling_df[col].fillna("<missing>").astype(str).value_counts(dropna=False)
        freq = counts.rename_axis("category").reset_index(name="count")
        freq.insert(0, "column", col)
        frequency_tables.append(freq)

        # Plot only low-cardinality columns so figures remain interpretable.
        if 1 < len(counts) <= 12:
            fig, ax = plt.subplots(figsize=(9, 4.5))
            counts.plot(kind="bar", ax=ax, color="#F28E2B")
            ax.set_title(f"{col} Frequency")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            plot_path = EDA_PLOTS_DIR / f"categorical_{col}_frequency.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            plot_paths.append(plot_path)

    if not frequency_tables:
        return pd.DataFrame(columns=["column", "category", "count"]), plot_paths

    return pd.concat(frequency_tables, ignore_index=True), plot_paths


def correlation_outputs(modeling_df: pd.DataFrame, target_col: str = "affective_valence") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    numeric_df = modeling_df.select_dtypes(include=["number"]).copy()
    corr_matrix = numeric_df.corr(numeric_only=True)

    # High-correlation pairs for multicollinearity scan.
    high_pairs: list[dict[str, object]] = []
    corr_cols = list(corr_matrix.columns)
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            corr_value = corr_matrix.iloc[i, j]
            if pd.notna(corr_value) and abs(corr_value) >= 0.8:
                high_pairs.append(
                    {
                        "feature_a": corr_cols[i],
                        "feature_b": corr_cols[j],
                        "corr": round(float(corr_value), 4),
                        "abs_corr": round(float(abs(corr_value)), 4),
                    }
                )
    high_corr_pairs = pd.DataFrame(high_pairs).sort_values("abs_corr", ascending=False) if high_pairs else pd.DataFrame(columns=["feature_a", "feature_b", "corr", "abs_corr"])

    target_corr = pd.DataFrame(columns=["feature", "corr_with_target", "abs_corr_with_target"])
    if target_col in corr_matrix.columns:
        target_series = corr_matrix[target_col].drop(index=[target_col], errors="ignore")
        target_corr = (
            target_series.rename_axis("feature")
            .reset_index(name="corr_with_target")
            .assign(abs_corr_with_target=lambda d: d["corr_with_target"].abs())
            .sort_values("abs_corr_with_target", ascending=False)
        )

    # Simple low-variance table for numeric features.
    variance_df = pd.DataFrame(
        {
            "feature": numeric_df.columns,
            "variance": [float(numeric_df[col].var(skipna=True)) for col in numeric_df.columns],
            "n_unique": [int(numeric_df[col].nunique(dropna=True)) for col in numeric_df.columns],
        }
    )
    low_variance = variance_df.sort_values("variance").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title("Numeric Feature Correlation Heatmap")
    fig.tight_layout()
    heatmap_path = EDA_PLOTS_DIR / "correlation_heatmap_numeric.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    return corr_matrix, high_corr_pairs, target_corr, low_variance, heatmap_path


def save_eda_tables(
    overview_df: pd.DataFrame,
    missingness_df: pd.DataFrame,
    target_summary_df: pd.DataFrame,
    target_class_df: pd.DataFrame,
    outlier_rows_df: pd.DataFrame,
    categorical_freq_df: pd.DataFrame,
    corr_matrix_df: pd.DataFrame,
    high_corr_pairs_df: pd.DataFrame,
    target_corr_df: pd.DataFrame,
    low_variance_df: pd.DataFrame,
) -> None:
    overview_df.to_csv(EDA_TABLES_DIR / "dataset_overview.csv", index=False)
    missingness_df.to_csv(EDA_TABLES_DIR / "missingness_by_column.csv", index=False)
    target_summary_df.to_csv(EDA_TABLES_DIR / "target_numeric_summary.csv", index=False)
    target_class_df.to_csv(EDA_TABLES_DIR / "target_class_distribution.csv", index=False)
    outlier_rows_df.to_csv(EDA_TABLES_DIR / "target_iqr_outlier_rows.csv", index=False)
    categorical_freq_df.to_csv(EDA_TABLES_DIR / "categorical_frequency_tables.csv", index=False)
    corr_matrix_df.to_csv(EDA_TABLES_DIR / "correlation_matrix_numeric.csv")
    high_corr_pairs_df.to_csv(EDA_TABLES_DIR / "high_correlation_pairs.csv", index=False)
    target_corr_df.to_csv(EDA_TABLES_DIR / "feature_target_correlation.csv", index=False)
    low_variance_df.to_csv(EDA_TABLES_DIR / "low_variance_numeric_features.csv", index=False)

    with pd.ExcelWriter(EDA_EXCEL_PATH, engine="openpyxl") as writer:
        overview_df.to_excel(writer, sheet_name="dataset_overview", index=False)
        missingness_df.to_excel(writer, sheet_name="missingness", index=False)
        target_summary_df.to_excel(writer, sheet_name="target_summary", index=False)
        target_class_df.to_excel(writer, sheet_name="target_bands", index=False)
        categorical_freq_df.to_excel(writer, sheet_name="categorical_freq", index=False)
        corr_matrix_df.to_excel(writer, sheet_name="corr_matrix")
        high_corr_pairs_df.to_excel(writer, sheet_name="high_corr_pairs", index=False)
        target_corr_df.to_excel(writer, sheet_name="target_corr", index=False)
        low_variance_df.to_excel(writer, sheet_name="low_variance", index=False)


def _add_small_table(document: Document, title: str, df: pd.DataFrame, max_rows: int = 12) -> None:
    document.add_heading(title, level=2)
    if df.empty:
        document.add_paragraph("No rows available.")
        return

    subset = df.head(max_rows)
    table = document.add_table(rows=1, cols=len(subset.columns))
    table.style = "Table Grid"
    for i, col in enumerate(subset.columns):
        table.rows[0].cells[i].text = str(col)
    for _, row in subset.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = "" if pd.isna(value) else str(value)


def save_eda_summary_doc(
    modeling_df: pd.DataFrame,
    overview_df: pd.DataFrame,
    missingness_df: pd.DataFrame,
    target_summary_df: pd.DataFrame,
    high_corr_pairs_df: pd.DataFrame,
    target_corr_df: pd.DataFrame,
    low_variance_df: pd.DataFrame,
    key_plot_paths: list[Path],
) -> None:
    document = Document()
    document.add_heading("EDA Summary For modeling_dataset", level=0)
    document.add_paragraph("Checklist scope: Dataset Overview, Target Diagnostics, Missing Data, Correlation Analysis, and Feature Selection/Engineering checks. Data Source section intentionally excluded.")
    document.add_paragraph(f"Rows: {len(modeling_df):,} | Columns: {modeling_df.shape[1]}")

    numeric_cols = [col for col in modeling_df.columns if pd.api.types.is_numeric_dtype(modeling_df[col])]
    categorical_cols = [col for col in modeling_df.columns if not pd.api.types.is_numeric_dtype(modeling_df[col])]
    total_cols = len(modeling_df.columns) if len(modeling_df.columns) else 1
    document.add_paragraph(
        f"Column split: {len(numeric_cols)} numeric ({len(numeric_cols)/total_cols*100:.1f}%), "
        f"{len(categorical_cols)} non-numeric ({len(categorical_cols)/total_cols*100:.1f}%)."
    )

    _add_small_table(document, "Dataset Overview (top columns)", overview_df)
    _add_small_table(document, "Highest Missingness Columns", missingness_df[["column", "missing_count", "missing_pct"]])
    _add_small_table(document, "Target Numeric Summary", target_summary_df)
    _add_small_table(document, "Highest Feature-Target Correlations", target_corr_df)
    _add_small_table(document, "High Multicollinearity Pairs (|r| >= 0.8)", high_corr_pairs_df)
    _add_small_table(document, "Low-Variance Numeric Features", low_variance_df)

    document.add_heading("Interpretation Notes", level=2)
    document.add_paragraph("Outliers are identified using IQR and retained for review unless domain reasoning supports removal.")
    document.add_paragraph("Missing values are reported explicitly; no broad imputation is applied at this EDA stage.")
    document.add_paragraph("Potential leakage risk should be reviewed for columns with high absolute correlation to affective_valence.")

    document.add_heading("Key Plots", level=2)
    for path in key_plot_paths:
        if path.exists():
            document.add_paragraph(path.name)
            document.add_picture(str(path), width=None)

    document.save(EDA_SUMMARY_DOCX_PATH)


def run_stage4_eda(modeling_df: pd.DataFrame) -> None:
    ensure_eda_dirs()

    codebook_lookup = load_codebook_lookup(CODEBOOK_PATH)
    overview_df = build_dataset_overview_table(modeling_df, codebook_lookup)
    missingness_df = build_missingness_table(modeling_df)

    target_summary_df, target_class_df, outlier_rows_df, hist_path, box_path, band_path = target_diagnostics(
        modeling_df,
        target_col="affective_valence",
    )
    missingness_heatmap_path = save_missingness_heatmap(modeling_df)
    categorical_freq_df, categorical_plot_paths = categorical_frequency_tables(modeling_df)
    corr_matrix_df, high_corr_pairs_df, target_corr_df, low_variance_df, corr_heatmap_path = correlation_outputs(
        modeling_df,
        target_col="affective_valence",
    )

    save_eda_tables(
        overview_df=overview_df,
        missingness_df=missingness_df,
        target_summary_df=target_summary_df,
        target_class_df=target_class_df,
        outlier_rows_df=outlier_rows_df,
        categorical_freq_df=categorical_freq_df,
        corr_matrix_df=corr_matrix_df,
        high_corr_pairs_df=high_corr_pairs_df,
        target_corr_df=target_corr_df,
        low_variance_df=low_variance_df,
    )

    summary_plot_paths = [
        hist_path,
        box_path,
        band_path,
        missingness_heatmap_path,
        corr_heatmap_path,
    ] + categorical_plot_paths[:3]

    save_eda_summary_doc(
        modeling_df=modeling_df,
        overview_df=overview_df,
        missingness_df=missingness_df,
        target_summary_df=target_summary_df,
        high_corr_pairs_df=high_corr_pairs_df,
        target_corr_df=target_corr_df,
        low_variance_df=low_variance_df,
        key_plot_paths=summary_plot_paths,
    )
'''

def main() -> None:
    ensure_output_dir()

    survey_daily_clean, survey_summary = clean_survey_daily(SURVEY_DAILY_PATH)
    nintendo_clean, nintendo_summary = clean_nintendo(NINTENDO_PATH)
    steam_clean, steam_summary = clean_steam(STEAM_PATH)

    save_clean_outputs(
        survey_daily=survey_daily_clean,
        nintendo=nintendo_clean,
        steam=steam_clean,
        summaries=[survey_summary, nintendo_summary, steam_summary],
    )

    print(f"Saved: {SURVEY_DAILY_CLEAN_PATH}")
    print(f"Saved: {NINTENDO_CLEAN_PATH}")
    print(f"Saved: {STEAM_CLEAN_PATH}")
    print(f"Saved: {CLEANING_REPORT_PATH}")

    # Stage 2 + 3: aggregate gaming per 24 h window, then merge onto survey.
    # survey_ts is the submission timestamp used as the window anchor.
    survey_daily_clean["survey_ts"] = pd.to_datetime(
        survey_daily_clean["date"], utc=True, errors="coerce"
    )

    print("Aggregating Steam 24 h features...")
    steam_24h = aggregate_steam_24h(steam_clean, survey_daily_clean)
    steam_session_24h = aggregate_steam_sessions_24h(steam_clean, survey_daily_clean)

    steam_features = steam_24h.merge(
        steam_session_24h,
        on=["pid", "survey_ts"],
        how="left"
    )
    print(f"  Steam aggregation rows: {len(steam_features):,}")

    print("Aggregating Nintendo 24 h features...")
    nintendo_agg = aggregate_nintendo_24h(nintendo_clean, survey_daily_clean)
    print(f"  Nintendo aggregation rows: {len(nintendo_agg):,}")

    print("Merging final dataset...")
    modeling_df = merge_final_dataset(
        survey=survey_daily_clean,
        steam_agg=steam_features,
        nintendo_agg=nintendo_agg,
    )
    modeling_df = select_modeling_columns(modeling_df)

    modeling_df.to_csv(FINAL_DATASET_PATH, index=False, compression="gzip")
    print(f"Saved: {FINAL_DATASET_PATH}")
    print(f"  Final dataset shape: {modeling_df.shape}")
    print(f"  Rows with non-zero Steam data:    {(modeling_df['steam_minutes_24h'] > 0).sum():,}")
    print(f"  Rows with non-zero Nintendo data: {(modeling_df['nintendo_minutes_24h'] > 0).sum():,}")
    print(f"  Rows with affective_valence:      {modeling_df['affective_valence'].notna().sum():,}")

    '''print("Running Stage 4 EDA and writing outputs to EDA folder…")
    run_stage4_eda(modeling_df)
    print(f"Saved EDA Excel: {EDA_EXCEL_PATH}")
    print(f"Saved EDA Word summary: {EDA_SUMMARY_DOCX_PATH}")
    print(f"Saved EDA plots: {EDA_PLOTS_DIR}")
    print(f"Saved EDA tables: {EDA_TABLES_DIR}")
'''

if __name__ == "__main__":
    main()
