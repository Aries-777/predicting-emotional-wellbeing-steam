from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


DATA_PATH = Path("open-play-1.1.0/data/raw/clean/modeling_dataset.csv.gz")
OUTPUT_DIR = Path("model_outputs_classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "affective_valence"
TIME_COL = "survey_ts"

FEATURE_COLS = [
    "session_count_24h",
    "steam_minutes_24h",
    "steam_unique_games_24h",
    "max_session_length_24h",
]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_modeling_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    return df


def add_valence_class(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["valence_class"] = pd.cut(
        df[TARGET_COL],
        bins=[0, 30, 60, 100],
        labels=["low", "mid", "high"],
        include_lowest=True,
    )

    return df


def prepare_steam_classification_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_valence_class(df)

    required_cols = FEATURE_COLS + [TARGET_COL, "valence_class", TIME_COL]

    model_df = df.dropna(subset=required_cols).copy()
    model_df = model_df.sort_values(TIME_COL).reset_index(drop=True)

    return model_df


def time_ordered_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * (1 - test_size))

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    return train_df, test_df


def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_rf_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )


def evaluate_cv(model: Pipeline, X: pd.DataFrame, y: pd.Series, model_name: str) -> dict:
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
    }

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    return {
        "model": model_name,
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
        "cv_balanced_accuracy_std": float(scores["test_balanced_accuracy"].std()),
        "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
        "cv_f1_macro_std": float(scores["test_f1_macro"].std()),
        "cv_f1_weighted_mean": float(scores["test_f1_weighted"].mean()),
        "cv_f1_weighted_std": float(scores["test_f1_weighted"].std()),
    }


def evaluate_test(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> tuple[dict, np.ndarray]:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    result = {
        "model": model_name,
        "test_accuracy": float(accuracy_score(y_test, preds)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
        "test_f1_macro": float(f1_score(y_test, preds, average="macro")),
        "test_f1_weighted": float(f1_score(y_test, preds, average="weighted")),
    }

    return result, preds


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    labels = ["low", "mid", "high"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    cm_df.to_csv(output_dir / f"{model_name}_confusion_matrix.csv")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(values_format="d")
    plt.title(f"Confusion Matrix: {model_name}")
    plt.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path,
) -> None:
    report = classification_report(
        y_true,
        y_pred,
        labels=["low", "mid", "high"],
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(output_dir / f"{model_name}_classification_report.csv")


def main() -> None:
    print("Loading modeling dataset...")
    df = load_modeling_data(DATA_PATH)
    print(f"Raw dataset shape: {df.shape}")

    print("Preparing Steam-only classification dataset...")
    steam_df = prepare_steam_classification_dataset(df)
    print(f"Steam-only usable rows: {len(steam_df):,}")

    print("\nClass distribution:")
    print(steam_df["valence_class"].value_counts(dropna=False))

    train_df, test_df = time_ordered_split(steam_df, TEST_SIZE)

    print(f"\nTrain rows: {len(train_df):,}")
    print(f"Test rows: {len(test_df):,}")
    print(f"Train time range: {train_df[TIME_COL].min()} -> {train_df[TIME_COL].max()}")
    print(f"Test time range:  {test_df[TIME_COL].min()} -> {test_df[TIME_COL].max()}")

    print("\nTrain class distribution:")
    print(train_df["valence_class"].value_counts(normalize=True))

    print("\nTest class distribution:")
    print(test_df["valence_class"].value_counts(normalize=True))

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["valence_class"]

    X_test = test_df[FEATURE_COLS]
    y_test = test_df["valence_class"]

    logistic_pipe = build_logistic_pipeline()
    rf_pipe = build_rf_pipeline()

    print("\nRunning 5-fold CV on training set...")
    logistic_cv = evaluate_cv(logistic_pipe, X_train, y_train, "LogisticRegression")
    rf_cv = evaluate_cv(rf_pipe, X_train, y_train, "RandomForestClassifier")

    print("Logistic Regression CV:", logistic_cv)
    print("Random Forest CV:", rf_cv)

    print("\nTraining final models and evaluating on test set...")
    logistic_test, logistic_preds = evaluate_test(
        logistic_pipe,
        X_train,
        y_train,
        X_test,
        y_test,
        "LogisticRegression",
    )

    rf_test, rf_preds = evaluate_test(
        rf_pipe,
        X_train,
        y_train,
        X_test,
        y_test,
        "RandomForestClassifier",
    )

    print("Logistic Regression Test:", logistic_test)
    print("Random Forest Test:", rf_test)

    pred_df = test_df[[TIME_COL, TARGET_COL, "valence_class"]].copy()
    pred_df["logistic_pred"] = logistic_preds
    pred_df["rf_pred"] = rf_preds
    pred_df.to_csv(OUTPUT_DIR / "classification_test_predictions.csv", index=False)

    save_confusion_matrix(y_test, logistic_preds, "logistic_regression", OUTPUT_DIR)
    save_confusion_matrix(y_test, rf_preds, "random_forest", OUTPUT_DIR)

    save_classification_report(y_test, logistic_preds, "logistic_regression", OUTPUT_DIR)
    save_classification_report(y_test, rf_preds, "random_forest", OUTPUT_DIR)

    summary = {
        "data": {
            "raw_rows": int(len(df)),
            "steam_usable_rows": int(len(steam_df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "classification_target": "valence_class",
            "class_definition": {
                "low": "0 <= affective_valence <= 30",
                "mid": "30 < affective_valence <= 60",
                "high": "60 < affective_valence <= 100",
            },
            "time_col": TIME_COL,
            "split_method": "time-ordered 80/20",
            "cv_method": "5-fold stratified CV on training set",
        },
        "cv_results": {
            "LogisticRegression": logistic_cv,
            "RandomForestClassifier": rf_cv,
        },
        "test_results": {
            "LogisticRegression": logistic_test,
            "RandomForestClassifier": rf_test,
        },
    }

    with open(OUTPUT_DIR / "classification_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / 'classification_test_predictions.csv'}")
    print(f"- {OUTPUT_DIR / 'logistic_regression_confusion_matrix.csv'}")
    print(f"- {OUTPUT_DIR / 'random_forest_confusion_matrix.csv'}")
    print(f"- {OUTPUT_DIR / 'logistic_regression_classification_report.csv'}")
    print(f"- {OUTPUT_DIR / 'random_forest_classification_report.csv'}")
    print(f"- {OUTPUT_DIR / 'classification_model_summary.json'}")


if __name__ == "__main__":
    main()