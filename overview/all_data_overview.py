from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from docx import Document

try:
	import matplotlib.pyplot as plt
except ModuleNotFoundError:
	plt = None


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "open-play-1.1.0" / "data" / "raw"
CODEBOOK_PATH = PROJECT_DIR / "open-play-1.1.0" / "codebook.xlsx"
SUMMARY_OUTPUT_PATH = DATA_DIR / "raw_gz_summary.docx"
DAILY_RAW_PATH = DATA_DIR / "survey_daily_raw.csv.gz"
STEAM_RAW_PATH = DATA_DIR / "telemetry_steam_raw.csv.gz"
NINTENDO_RAW_PATH = DATA_DIR / "telemetry_nintendo_raw.csv.gz"
TARGET_OUTPUT_DIR = DATA_DIR / "target_variable_checks"

RELEVANT_MISSINGNESS_FILES = {
	"survey_daily": DAILY_RAW_PATH,
	"telemetry_steam": STEAM_RAW_PATH,
	"telemetry_nintendo": NINTENDO_RAW_PATH,
}

FILE_TO_CODEBOOK_TAB = {
	"survey_intake": "Intake",
	"survey_biweekly": "Panel",
	"survey_daily": "Panel",
	"telemetry_nintendo": "Nintendo",
	"telemetry_xbox": "Xbox",
	"telemetry_steam": "Steam",
	"telemetry_steam_account_linking": "Steam",
	"telemetry_steam_owned_games": "Steam",
	"telemetry_ios": "iOS",
	"telemetry_android": "Android",
	"cognitive_tasks": "Cognitive",
	"timeuse": "Time Use",
}


@dataclass
class FileSummary:
	file_name: str
	display_name: str
	content_summary: str
	file_size_mb: float
	rows: int
	columns: int
	distinct_pid: int | None
	column_names: list[str]
	column_type_map: dict[str, str]
	numeric_column_pct: float
	categorical_column_pct: float
	other_column_pct: float
	sample_rows: pd.DataFrame


def normalize_file_name(file_name: str) -> str:
	normalized_name = file_name
	for suffix in (".csv.gz", ".gz", ".csv"):
		if normalized_name.endswith(suffix):
			normalized_name = normalized_name[: -len(suffix)]
	if normalized_name.endswith("_raw"):
		normalized_name = normalized_name[: -len("_raw")]
	return normalized_name.replace(".", "")


def load_codebook_content_lookup(codebook_path: Path) -> dict[str, str]:
	if not codebook_path.exists():
		return {}

	meta_info = pd.read_excel(codebook_path, sheet_name="Meta-info")
	meta_info = meta_info[["Tab", "Content"]].dropna(subset=["Tab"])
	return {
		str(row.Tab).strip().lower(): str(row.Content).strip()
		for row in meta_info.itertuples(index=False)
		if pd.notna(row.Content)
	}


def get_content_summary(display_name: str, content_lookup: dict[str, str]) -> str:
	tab_name = FILE_TO_CODEBOOK_TAB.get(display_name)
	if not tab_name:
		return "No codebook summary found."

	return content_lookup.get(tab_name.lower(), "No codebook summary found.")


def count_rows_and_distinct_pid(file_path: Path, columns: list[str], chunksize: int = 200_000) -> tuple[int, int | None]:
	if not columns:
		return 0, None

	probe_column = "pid" if "pid" in columns else columns[0]
	row_count = 0
	unique_pid: set[str] = set()

	for chunk in pd.read_csv(file_path, usecols=[probe_column], chunksize=chunksize):
		row_count += len(chunk)
		if probe_column == "pid":
			unique_pid.update(chunk["pid"].dropna().astype(str).unique())

	distinct_pid = len(unique_pid) if "pid" in columns else None
	return row_count, distinct_pid


def infer_column_types(file_path: Path, sample_size: int = 2_000) -> dict[str, str]:
	# Read a modest sample to infer practical pandas dtypes for the overview table.
	sample_df = pd.read_csv(file_path, nrows=sample_size)
	column_type_map: dict[str, str] = {}

	for column_name, dtype in sample_df.dtypes.items():
		dtype_name = str(dtype)
		if pd.api.types.is_bool_dtype(dtype):
			column_type_map[column_name] = "bool"
		elif pd.api.types.is_numeric_dtype(dtype):
			column_type_map[column_name] = "numeric"
		elif pd.api.types.is_datetime64_any_dtype(dtype):
			column_type_map[column_name] = "datetime"
		elif dtype_name.startswith("string"):
			column_type_map[column_name] = "string"
		else:
			column_type_map[column_name] = "categorical"

	return column_type_map


def summarize_column_type_shares(column_type_map: dict[str, str]) -> tuple[float, float, float]:
	# Report the share of columns that are numeric, categorical-like, or other.
	total_columns = len(column_type_map)
	if total_columns == 0:
		return 0.0, 0.0, 0.0

	numeric_like = {"numeric", "bool"}
	categorical_like = {"categorical", "string"}

	numeric_count = sum(column_type in numeric_like for column_type in column_type_map.values())
	categorical_count = sum(column_type in categorical_like for column_type in column_type_map.values())
	other_count = total_columns - numeric_count - categorical_count

	return (
		round(numeric_count / total_columns * 100, 2),
		round(categorical_count / total_columns * 100, 2),
		round(other_count / total_columns * 100, 2),
	)


def summarize_file(file_path: Path, content_lookup: dict[str, str]) -> FileSummary:
	header_only = pd.read_csv(file_path, nrows=0)
	column_names = header_only.columns.tolist()
	row_count, distinct_pid = count_rows_and_distinct_pid(file_path, column_names)
	sample_rows = pd.read_csv(file_path, nrows=5)
	column_type_map = infer_column_types(file_path)
	numeric_column_pct, categorical_column_pct, other_column_pct = summarize_column_type_shares(column_type_map)
	display_name = normalize_file_name(file_path.name)

	return FileSummary(
		file_name=file_path.name,
		display_name=display_name,
		content_summary=get_content_summary(display_name, content_lookup),
		file_size_mb=round(file_path.stat().st_size / (1024 * 1024), 2),
		rows=row_count,
		columns=len(column_names),
		distinct_pid=distinct_pid,
		column_names=column_names,
		column_type_map=column_type_map,
		numeric_column_pct=numeric_column_pct,
		categorical_column_pct=categorical_column_pct,
		other_column_pct=other_column_pct,
		sample_rows=sample_rows,
	)


def print_summary(summary: FileSummary) -> None:
	print(f"\n{'=' * 100}")
	print(f"FILE: {summary.file_name}")
	print(f"FILE SIZE (MB): {summary.file_size_mb}")
	print(f"ROWS: {summary.rows:,}")
	print(f"COLUMNS: {summary.columns}")
	print(f"DISTINCT PID: {summary.distinct_pid if summary.distinct_pid is not None else 'N/A'}")
	print(
		"COLUMN TYPE SPLIT: "
		f"Numeric {summary.numeric_column_pct}% | "
		f"Categorical {summary.categorical_column_pct}% | "
		f"Other {summary.other_column_pct}%"
	)
	print(f"COLUMN NAMES: {preview_columns(summary.column_names, summary.column_type_map, limit=len(summary.column_names))}")

	print("SAMPLE ROWS:")
	print(summary.sample_rows.to_string(index=False))


def preview_columns(column_names: list[str], column_type_map: dict[str, str], limit: int = 10) -> str:
	if not column_names:
		return "0/0 columns shown"

	shown_count = min(len(column_names), limit)
	preview = ", ".join(
		f"{column_name}({column_type_map.get(column_name, 'unknown')})"
		for column_name in column_names[:shown_count]
	)
	return f"{shown_count}/{len(column_names)} columns shown: {preview}"


def format_column_type_split(summary: FileSummary) -> str:
	# Keep the type-share summary compact enough to fit inside the Word overview table.
	return (
		f"Numeric {summary.numeric_column_pct}% | "
		f"Categorical {summary.categorical_column_pct}% | "
		f"Other {summary.other_column_pct}%"
	)


def add_summary_overview_table(document: Document, summaries: list[FileSummary]) -> None:
	table = document.add_table(rows=1, cols=7)
	table.style = "Table Grid"
	headers = table.rows[0].cells
	headers[0].text = "File"
	headers[1].text = "Content Summary"
	headers[2].text = "Rows"
	headers[3].text = "Columns"
	headers[4].text = "Distinct PID"
	headers[5].text = "Column Type Split"
	headers[6].text = "Column Preview"

	for summary in summaries:
		cells = table.add_row().cells
		cells[0].text = summary.display_name
		cells[1].text = summary.content_summary
		cells[2].text = f"{summary.rows:,}"
		cells[3].text = str(summary.columns)
		cells[4].text = str(summary.distinct_pid) if summary.distinct_pid is not None else "N/A"
		cells[5].text = format_column_type_split(summary)
		cells[6].text = preview_columns(summary.column_names, summary.column_type_map)


def add_sample_rows_table(document: Document, sample_rows: pd.DataFrame) -> None:
	if sample_rows.empty:
		document.add_paragraph("No sample rows available.")
		return

	table = document.add_table(rows=1, cols=len(sample_rows.columns))
	table.style = "Table Grid"

	for index, column_name in enumerate(sample_rows.columns):
		table.rows[0].cells[index].text = str(column_name)

	for _, row in sample_rows.iterrows():
		cells = table.add_row().cells
		for index, value in enumerate(row):
			cells[index].text = "" if pd.isna(value) else str(value)


def summarize_missingness(file_path: Path, chunksize: int = 200_000) -> pd.DataFrame:
	# Compute explicit missing counts and percentages for every variable in a raw table.
	header_only = pd.read_csv(file_path, nrows=0)
	column_names = header_only.columns.tolist()
	missing_counts = pd.Series(0, index=column_names, dtype="int64")
	total_rows = 0

	for chunk in pd.read_csv(file_path, chunksize=chunksize):
		total_rows += len(chunk)
		missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0)

	missing_df = pd.DataFrame(
		{
			"variable": column_names,
			"missing_count": [int(missing_counts[column_name]) for column_name in column_names],
		}
	)
	missing_df["non_missing_count"] = total_rows - missing_df["missing_count"]
	missing_df["missing_pct"] = (
		missing_df["missing_count"] / total_rows * 100
	).round(2) if total_rows else 0.0
	return missing_df


def add_dataframe_table(document: Document, df: pd.DataFrame) -> None:
	# Render a dataframe into a Word table for the summary document.
	if df.empty:
		document.add_paragraph("No rows available.")
		return

	table = document.add_table(rows=1, cols=len(df.columns))
	table.style = "Table Grid"

	for index, column_name in enumerate(df.columns):
		table.rows[0].cells[index].text = str(column_name)

	for _, row in df.iterrows():
		cells = table.add_row().cells
		for index, value in enumerate(row):
			cells[index].text = "" if pd.isna(value) else str(value)


def save_summary_docx(summaries: list[FileSummary]) -> None:
	document = Document()
	document.add_heading("Raw Data GZ Summary", level=0)
	document.add_paragraph(f"Raw folder: {DATA_DIR}")
	document.add_paragraph(f"Files summarized: {len(summaries)}")
	document.add_paragraph(
		"This report summarizes every .gz file in the raw folder and uses the codebook meta information in the overview table when available."
	)

	document.add_heading("Overview", level=1)
	add_summary_overview_table(document, summaries)

	document.add_page_break()
	document.add_heading("Missing Value Analysis For Relevant Tables", level=1)
	document.add_paragraph(
		"This section reports missingness for the tables most relevant to the current thesis plan: survey_daily, telemetry_steam, and telemetry_nintendo. Missing percentage is shown for every variable so missing-data severity can be assessed before later aggregation and merging."
	)

	for display_name, file_path in RELEVANT_MISSINGNESS_FILES.items():
		if not file_path.exists():
			continue

		missing_df = summarize_missingness(file_path)
		document.add_heading(display_name, level=2)
		document.add_paragraph(f"Source file: {file_path.name}")
		add_dataframe_table(document, missing_df)

	for summary in summaries:
		document.add_page_break()
		document.add_heading(summary.file_name, level=1)
		document.add_paragraph(f"Compressed file size (MB): {summary.file_size_mb:.2f}")
		document.add_paragraph(f"Rows: {summary.rows:,}")
		document.add_paragraph(f"Columns: {summary.columns}")
		document.add_paragraph(
			f"Distinct PID: {summary.distinct_pid}" if summary.distinct_pid is not None else "Distinct PID: N/A"
		)
		document.add_paragraph(f"Column Names: {', '.join(summary.column_names)}")
		document.add_heading("Sample Rows", level=2)
		add_sample_rows_table(document, summary.sample_rows)

	document.save(SUMMARY_OUTPUT_PATH)


def ensure_target_output_dir() -> None:
	# Keep all target diagnostics in one folder so plots and tables are easy to find.
	TARGET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_daily_target_data() -> pd.DataFrame:
	# Load the daily survey table once and parse the timestamp used in later checks.
	daily = pd.read_csv(DAILY_RAW_PATH)
	daily["date"] = pd.to_datetime(daily["date"], utc=True, errors="coerce")
	return daily


def save_dataframe_csv(df: pd.DataFrame, filename: str) -> None:
	# Small helper so all outputs land in the same target diagnostics folder.
	df.to_csv(TARGET_OUTPUT_DIR / filename, index=False)


def plot_histogram(series: pd.Series, title: str, filename: str) -> None:
	# Histogram helps assess the overall shape and whether transformation might be needed.
	fig, ax = plt.subplots(figsize=(8, 5))
	ax.hist(series.dropna(), bins=20, color="#4C78A8", edgecolor="white")
	ax.set_title(title)
	ax.set_xlabel(series.name)
	ax.set_ylabel("Count")
	fig.tight_layout()
	fig.savefig(TARGET_OUTPUT_DIR / filename, dpi=150)
	plt.close(fig)


def plot_boxplot(series: pd.Series, title: str, filename: str) -> None:
	# Boxplot gives a quick visual check of spread and IQR-based outlier points.
	fig, ax = plt.subplots(figsize=(8, 2.5))
	ax.boxplot(series.dropna(), vert=False)
	ax.set_title(title)
	ax.set_xlabel(series.name)
	fig.tight_layout()
	fig.savefig(TARGET_OUTPUT_DIR / filename, dpi=150)
	plt.close(fig)


def plot_bar_from_counts(counts: pd.Series, title: str, xlabel: str, filename: str) -> None:
	# Bar plots are useful for binned target classes and categorical survey features.
	fig, ax = plt.subplots(figsize=(9, 5))
	counts.plot(kind="bar", ax=ax, color="#59A14F")
	ax.set_title(title)
	ax.set_xlabel(xlabel)
	ax.set_ylabel("Count")
	ax.tick_params(axis="x", rotation=45)
	fig.tight_layout()
	fig.savefig(TARGET_OUTPUT_DIR / filename, dpi=150)
	plt.close(fig)


def run_affective_valence_diagnostics() -> None:
	# This block runs the full target diagnostics checklist on affective_valence.
	ensure_target_output_dir()
	daily = load_daily_target_data()

	# Focus the target checks on rows where the target is observed.
	target_df = daily.loc[daily["affective_valence"].notna()].copy()
	target = target_df["affective_valence"].astype(float)

	# Numeric summary gives the main descriptive statistics for the target variable.
	q1 = target.quantile(0.25)
	q3 = target.quantile(0.75)
	iqr = q3 - q1
	lower_bound = q1 - 1.5 * iqr
	upper_bound = q3 + 1.5 * iqr
	outlier_mask = (target < lower_bound) | (target > upper_bound)

	target_summary = pd.DataFrame(
		[
			("rows_total", len(daily)),
			("rows_with_target", len(target_df)),
			("rows_missing_target", int(daily["affective_valence"].isna().sum())),
			("distinct_pid_with_target", int(target_df["pid"].astype(str).nunique())),
			("mean", round(target.mean(), 4)),
			("median", round(target.median(), 4)),
			("std", round(target.std(), 4)),
			("min", round(target.min(), 4)),
			("max", round(target.max(), 4)),
			("q1", round(q1, 4)),
			("q3", round(q3, 4)),
			("iqr", round(iqr, 4)),
			("skewness", round(target.skew(), 4)),
			("iqr_lower_bound", round(lower_bound, 4)),
			("iqr_upper_bound", round(upper_bound, 4)),
			("n_iqr_outliers", int(outlier_mask.sum())),
			("pct_iqr_outliers", round(outlier_mask.mean() * 100, 4)),
		],
		columns=["metric", "value"],
	)
	save_dataframe_csv(target_summary, "affective_valence_numeric_summary.csv")

	# A simple class-style distribution helps identify imbalance if the target is later binned.
	target_bins = pd.cut(
		target,
		bins=[-0.001, 20, 40, 60, 80, 100],
		labels=["very_low", "low", "mid", "high", "very_high"],
		include_lowest=True,
	)
	class_distribution = target_bins.value_counts(dropna=False).rename_axis("affective_valence_band").reset_index(name="count")
	save_dataframe_csv(class_distribution, "affective_valence_class_distribution.csv")

	# Save rows flagged by the IQR rule, but keep them for now because the 0-100 scale is bounded.
	outlier_rows = target_df.loc[outlier_mask, ["pid", "wave", "date", "affective_valence"]].copy()
	save_dataframe_csv(outlier_rows, "affective_valence_iqr_outlier_rows.csv")

	# Store a short interpretation note so later decisions are documented alongside the outputs.
	outlier_note = pd.DataFrame(
		[
			("interpretation", "IQR outliers are flagged for review only. Because affective_valence is a bounded 0-100 self-report scale, extreme values may still be valid and should not be removed automatically."),
		],
		columns=["field", "value"],
	)
	save_dataframe_csv(outlier_note, "affective_valence_outlier_note.csv")

	# Visual checks for distribution and outliers.
	plot_histogram(target, "Affective Valence Histogram", "affective_valence_histogram.png")
	plot_boxplot(target, "Affective Valence Boxplot", "affective_valence_boxplot.png")
	plot_bar_from_counts(
		class_distribution.set_index("affective_valence_band")["count"],
		"Affective Valence Binned Distribution",
		"Affective Valence Band",
		"affective_valence_class_distribution.png",
	)

	# Frequency tables and bar plots for survey categorical features support the last checklist item.
	categorical_columns = [
		column_name
		for column_name in daily.columns
		if daily[column_name].dtype == "object" or str(daily[column_name].dtype) == "bool"
	]

	frequency_tables: list[pd.DataFrame] = []
	for column_name in categorical_columns:
		counts = daily[column_name].fillna("<missing>").astype(str).value_counts(dropna=False)
		frequency_table = counts.rename_axis("category").reset_index(name="count")
		frequency_table.insert(0, "column", column_name)
		frequency_tables.append(frequency_table)

		# Only plot low-cardinality variables to keep the output folder readable.
		if 1 < len(counts) <= 12:
			plot_bar_from_counts(
				counts,
				f"{column_name} Frequency",
				column_name,
				f"categorical_{column_name}_frequency.png",
			)

	if frequency_tables:
		categorical_frequency_df = pd.concat(frequency_tables, ignore_index=True)
		save_dataframe_csv(categorical_frequency_df, "survey_daily_categorical_frequencies.csv")

	print(f"\nTarget variable diagnostics saved to: {TARGET_OUTPUT_DIR}")


def main() -> None:
	gz_files = sorted(DATA_DIR.glob("*.gz"))
	if not gz_files:
		print("No .gz files found in the raw data folder.")
		return

	content_lookup = load_codebook_content_lookup(CODEBOOK_PATH)
	summaries = [summarize_file(file_path, content_lookup) for file_path in gz_files]

	print(f"Found {len(summaries)} gz files in {DATA_DIR}")
	for summary in summaries:
		print_summary(summary)

	save_summary_docx(summaries)
	print(f"\nSummary report saved to: {SUMMARY_OUTPUT_PATH}")
	run_affective_valence_diagnostics()


if __name__ == "__main__":
	main()

