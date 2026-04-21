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
NINTENDO_PATH = RAW_DIR / "telemetry_nintendo_raw.csv.gz"
STEAM_PATH = RAW_DIR / "telemetry_steam_raw.csv.gz"

SURVEY_DAILY_CLEAN_PATH = CLEAN_DIR / "survey_daily_clean.csv.gz"
NINTENDO_CLEAN_PATH = CLEAN_DIR / "telemetry_nintendo_clean.csv.gz"
STEAM_CLEAN_PATH = CLEAN_DIR / "telemetry_steam_clean.csv.gz"
CLEANING_REPORT_PATH = CLEAN_DIR / "cleaning_report.csv"
FINAL_DATASET_PATH = CLEAN_DIR / "modeling_dataset.csv.gz"
PROCESS_SURVEY_ANCHOR_PATH = PROCESS_DIR / "survey_daily_with_anchor.csv.gz"
PROCESS_STEAM_PLAYER_HOUR_PATH = PROCESS_DIR / "steam_player_hour.csv.gz"
PROCESS_STEAM_24H_PATH = PROCESS_DIR / "steam_24h.csv.gz"
PROCESS_STEAM_SESSION_24H_PATH = PROCESS_DIR / "steam_session_24h.csv.gz"
PROCESS_STEAM_FEATURES_PATH = PROCESS_DIR / "steam_features_merged.csv.gz"
PROCESS_NINTENDO_24H_PATH = PROCESS_DIR / "nintendo_24h.csv.gz"
PROCESS_MODELING_MERGED_PATH = PROCESS_DIR / "modeling_dataset_merged_full.csv.gz"
PROCESS_MODELING_SELECTED_PATH = PROCESS_DIR / "modeling_dataset_selected.csv.gz"
CODEBOOK_PATH = PROJECT_DIR / "open-play-1.1.0" / "codebook.xlsx"

EDA_DIR = PROJECT_DIR / "EDA"
EDA_PLOTS_DIR = EDA_DIR / "plots"
EDA_NUMERIC_PLOTS_DIR = EDA_PLOTS_DIR / "numeric_features"
EDA_CATEGORICAL_PLOTS_DIR = EDA_PLOTS_DIR / "categorical_features"
EDA_TABLES_DIR = EDA_DIR / "tables"
EDA_EXCEL_PATH = EDA_DIR / "eda_results.xlsx"
EDA_SUMMARY_DOCX_PATH = EDA_DIR / "eda_summary.docx"
EDA_GENERAL_INFO_PATH = EDA_TABLES_DIR / "dataset_general_info.csv"
EDA_NUMERIC_FEATURE_SUMMARY_PATH = EDA_TABLES_DIR / "numeric_feature_summary.csv"
EDA_TARGET_OUTLIER_NOTE_PATH = EDA_TABLES_DIR / "target_outlier_note.txt"
EDA_LEAKAGE_FLAGS_PATH = EDA_TABLES_DIR / "potential_leakage_flags.csv"
EDA_PLATFORM_COVERAGE_PATH = EDA_TABLES_DIR / "platform_coverage_summary.csv"
EDA_OTHER_TARGET_CORR_PATH = EDA_TABLES_DIR / "other_feature_target_correlation.csv"
EDA_GAMING_TARGET_CORR_PATH = EDA_TABLES_DIR / "gaming_feature_target_correlation_by_coverage.csv"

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
    PROCESS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_eda_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_NUMERIC_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_CATEGORICAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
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


def save_process_outputs(
    survey_anchor: pd.DataFrame,
    steam_player_hour: pd.DataFrame,
    steam_24h: pd.DataFrame,
    steam_session_24h: pd.DataFrame,
    steam_features: pd.DataFrame,
    nintendo_24h: pd.DataFrame,
    modeling_merged: pd.DataFrame,
    modeling_selected: pd.DataFrame,
) -> None:
    survey_anchor.to_csv(PROCESS_SURVEY_ANCHOR_PATH, index=False, compression="gzip")
    steam_player_hour.to_csv(PROCESS_STEAM_PLAYER_HOUR_PATH, index=False, compression="gzip")
    steam_24h.to_csv(PROCESS_STEAM_24H_PATH, index=False, compression="gzip")
    steam_session_24h.to_csv(PROCESS_STEAM_SESSION_24H_PATH, index=False, compression="gzip")
    steam_features.to_csv(PROCESS_STEAM_FEATURES_PATH, index=False, compression="gzip")
    nintendo_24h.to_csv(PROCESS_NINTENDO_24H_PATH, index=False, compression="gzip")
    modeling_merged.to_csv(PROCESS_MODELING_MERGED_PATH, index=False, compression="gzip")
    modeling_selected.to_csv(PROCESS_MODELING_SELECTED_PATH, index=False, compression="gzip")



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
    window_record_counts = (
        windowed.groupby(["pid", "survey_ts"], as_index=False)
        .agg(steam_window_record_count_24h=("hour_bucket", "size"))
    )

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
    out = out.merge(window_record_counts, on=["pid", "survey_ts"], how="left")

    has_window_records = out["steam_window_record_count_24h"].notna()
    out.loc[has_window_records & out["steam_unique_games_24h"].isna(), "steam_unique_games_24h"] = 0
    out = out.drop(columns=["steam_window_record_count_24h"])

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
    player_hour_all = player_hour.copy()

    # Keep only active hours for session construction
    player_hour = player_hour.loc[player_hour["has_play"]].copy()

    merged_all = survey_keys.merge(player_hour_all, on="pid", how="left")

    window_end_all = merged_all["survey_ts"].dt.floor("h")
    window_start_all = window_end_all - pd.Timedelta(hours=24)

    in_window_all = (
        (merged_all["hour_bucket"] >= window_start_all) &
        (merged_all["hour_bucket"] < window_end_all)
    )
    windowed_all = merged_all.loc[in_window_all].copy()

    window_record_counts = (
        windowed_all.groupby(["pid", "survey_ts"], as_index=False)
        .agg(steam_window_record_count_24h=("hour_bucket", "size"))
    )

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
        session_count = pd.DataFrame(columns=["pid", "survey_ts", "session_count_24h"])
        max_session = pd.DataFrame(columns=["pid", "survey_ts", "max_session_length_24h"])
    else:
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
    out = out.merge(window_record_counts, on=["pid", "survey_ts"], how="left")

    has_window_records = out["steam_window_record_count_24h"].notna()
    out.loc[has_window_records & out["session_count_24h"].isna(), "session_count_24h"] = 0
    out.loc[has_window_records & out["max_session_length_24h"].isna(), "max_session_length_24h"] = 0
    out = out.drop(columns=["steam_window_record_count_24h"])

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
        out["nintendo_minutes_24h"] = pd.NA
        out["nintendo_session_count_24h"] = pd.NA
        out["nintendo_unique_games_24h"] = pd.NA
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
    steam_session_cols = [
        "session_count_24h",
        "max_session_length_24h",
    ]
    aggregated_gaming_cols = sorted(
        column_name
        for column_name in final.columns
        if column_name.startswith("steam_")
        or column_name.startswith("nintendo_")
        or column_name in steam_session_cols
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


def categorical_frequency_tables(modeling_df: pd.DataFrame, max_plot_categories: int = 15) -> tuple[pd.DataFrame, list[Path]]:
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


def get_platform_feature_columns(modeling_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    steam_feature_cols = sorted(
        column_name
        for column_name in modeling_df.columns
        if column_name.startswith("steam_") or column_name in {"session_count_24h", "max_session_length_24h"}
    )
    nintendo_feature_cols = sorted(
        column_name
        for column_name in modeling_df.columns
        if column_name.startswith("nintendo_")
    )
    return steam_feature_cols, nintendo_feature_cols


def build_platform_coverage_table(modeling_df: pd.DataFrame) -> pd.DataFrame:
    steam_feature_cols, nintendo_feature_cols = get_platform_feature_columns(modeling_df)

    if steam_feature_cols:
        has_steam_coverage = modeling_df[steam_feature_cols].notna().any(axis=1)
    else:
        has_steam_coverage = pd.Series(False, index=modeling_df.index)

    if nintendo_feature_cols:
        has_nintendo_coverage = modeling_df[nintendo_feature_cols].notna().any(axis=1)
    else:
        has_nintendo_coverage = pd.Series(False, index=modeling_df.index)

    total_rows = max(len(modeling_df), 1)
    coverage_rows = [
        {
            "coverage_group": "steam",
            "covered_rows": int(has_steam_coverage.sum()),
            "uncovered_rows": int((~has_steam_coverage).sum()),
            "coverage_pct": round(float(has_steam_coverage.mean() * 100), 2),
        },
        {
            "coverage_group": "nintendo",
            "covered_rows": int(has_nintendo_coverage.sum()),
            "uncovered_rows": int((~has_nintendo_coverage).sum()),
            "coverage_pct": round(float(has_nintendo_coverage.mean() * 100), 2),
        },
        {
            "coverage_group": "both",
            "covered_rows": int((has_steam_coverage & has_nintendo_coverage).sum()),
            "uncovered_rows": int(total_rows - (has_steam_coverage & has_nintendo_coverage).sum()),
            "coverage_pct": round(float((has_steam_coverage & has_nintendo_coverage).mean() * 100), 2),
        },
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
    steam_feature_cols, nintendo_feature_cols = get_platform_feature_columns(modeling_df)
    excluded_cols = {"pid", "survey_ts", target_col, *steam_feature_cols, *nintendo_feature_cols}
    other_feature_cols = [
        column_name
        for column_name in modeling_df.columns
        if column_name not in excluded_cols and pd.api.types.is_numeric_dtype(modeling_df[column_name])
    ]

    out = build_feature_target_correlation_table(
        modeling_df=modeling_df,
        feature_cols=other_feature_cols,
        target_col=target_col,
        coverage_group="all_rows",
    )
    return out.drop(columns=["coverage_group"], errors="ignore")


def gaming_feature_correlation_outputs(
    modeling_df: pd.DataFrame,
    target_col: str = "affective_valence",
    high_corr_threshold: float = 0.8,
    leakage_threshold: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    steam_feature_cols, nintendo_feature_cols = get_platform_feature_columns(modeling_df)
    gaming_feature_cols = [
        column_name
        for column_name in sorted(set(steam_feature_cols + nintendo_feature_cols))
        if pd.api.types.is_numeric_dtype(modeling_df[column_name])
    ]

    if not gaming_feature_cols:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, EDA_PLOTS_DIR / "correlation_heatmap_numeric.png"

    has_steam_coverage = modeling_df[steam_feature_cols].notna().any(axis=1) if steam_feature_cols else pd.Series(False, index=modeling_df.index)
    has_nintendo_coverage = modeling_df[nintendo_feature_cols].notna().any(axis=1) if nintendo_feature_cols else pd.Series(False, index=modeling_df.index)

    correlation_frames = []
    if steam_feature_cols:
        correlation_frames.append(
            build_feature_target_correlation_table(
                modeling_df.loc[has_steam_coverage],
                steam_feature_cols,
                target_col,
                "steam_covered",
            )
        )
    if nintendo_feature_cols:
        correlation_frames.append(
            build_feature_target_correlation_table(
                modeling_df.loc[has_nintendo_coverage],
                nintendo_feature_cols,
                target_col,
                "nintendo_covered",
            )
        )
    gaming_target_corr = (
        pd.concat(correlation_frames, ignore_index=True)
        if correlation_frames
        else pd.DataFrame(columns=["coverage_group", "feature", "n_complete_cases", "corr_with_target", "abs_corr_with_target"])
    )

    gaming_numeric_df = modeling_df[gaming_feature_cols].copy()
    corr_matrix = gaming_numeric_df.corr(numeric_only=True)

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
    survey_anchor = survey_daily_clean.copy()

    print("Aggregating Steam 24 h features...")
    steam_player_hour = build_steam_player_hour_table(steam_clean)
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
    modeling_merged = merge_final_dataset(
        survey=survey_daily_clean,
        steam_agg=steam_features,
        nintendo_agg=nintendo_agg,
    )
    modeling_df = select_modeling_columns(modeling_merged)

    save_process_outputs(
        survey_anchor=survey_anchor,
        steam_player_hour=steam_player_hour,
        steam_24h=steam_24h,
        steam_session_24h=steam_session_24h,
        steam_features=steam_features,
        nintendo_24h=nintendo_agg,
        modeling_merged=modeling_merged,
        modeling_selected=modeling_df,
    )

    modeling_df.to_csv(FINAL_DATASET_PATH, index=False, compression="gzip")
    print(f"Saved: {FINAL_DATASET_PATH}")
    print(f"Saved process tables: {PROCESS_DIR}")
    print(f"  Final dataset shape: {modeling_df.shape}")
    print(f"  Rows with non-zero Steam data:    {(modeling_df['steam_minutes_24h'] > 0).sum():,}")
    print(f"  Rows with non-zero Nintendo data: {(modeling_df['nintendo_minutes_24h'] > 0).sum():,}")
    print(f"  Rows with affective_valence:      {modeling_df['affective_valence'].notna().sum():,}")

    print("Running Stage 4 EDA on modeling_dataset...")
    run_stage4_eda(modeling_df, target_col="affective_valence")
    print(f"Saved EDA Excel: {EDA_EXCEL_PATH}")
    print(f"Saved EDA Word summary: {EDA_SUMMARY_DOCX_PATH}")
    print(f"Saved EDA plots: {EDA_PLOTS_DIR}")
    print(f"Saved EDA tables: {EDA_TABLES_DIR}")



if __name__ == "__main__":
    main()
