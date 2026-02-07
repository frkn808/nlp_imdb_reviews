# src/sentiment_analysis.py
"""
Rule-based sentiment analysis with VADER for the IMDB dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from config import MODELS_DIR, PROCESSED_DATA_DIR

VADER_LEXICON_URL = (
    "https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/"
    "vaderSentiment/vader_lexicon.txt"
)


def _require_vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "vaderSentiment ist nicht installiert. Bitte ausfuehren: pip install vaderSentiment"
        ) from exc
    return SentimentIntensityAnalyzer


def ensure_vader_lexicon(models_dir: Path = MODELS_DIR) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    lexicon_path = models_dir / "vader_lexicon.txt"
    if not lexicon_path.exists():
        import urllib.request

        print(f"Lade VADER-Lexikon nach: {lexicon_path}")
        urllib.request.urlretrieve(VADER_LEXICON_URL, lexicon_path)
    return lexicon_path


def get_analyzer(models_dir: Path = MODELS_DIR):
    SentimentIntensityAnalyzer = _require_vader()
    lexicon_path = ensure_vader_lexicon(models_dir)
    return SentimentIntensityAnalyzer(lexicon_file=str(lexicon_path))


def add_vader_scores(df: pd.DataFrame, text_col: str = "review") -> pd.DataFrame:
    if text_col not in df.columns:
        raise KeyError(f"Spalte '{text_col}' nicht im DataFrame gefunden.")

    analyzer = get_analyzer()
    scores = df[text_col].fillna("").apply(analyzer.polarity_scores)
    scores_df = pd.DataFrame(list(scores)).rename(
        columns={
            "neg": "vader_neg",
            "neu": "vader_neu",
            "pos": "vader_pos",
            "compound": "vader_compound",
        }
    )
    return pd.concat([df.reset_index(drop=True), scores_df], axis=1)


def add_vader_label(
    df: pd.DataFrame, compound_col: str = "vader_compound"
) -> pd.DataFrame:
    if compound_col not in df.columns:
        raise KeyError(f"Spalte '{compound_col}' nicht im DataFrame gefunden.")

    def label_from_compound(score: float) -> str:
        if score >= 0.05:
            return "positive"
        if score <= -0.05:
            return "negative"
        return "neutral"

    df = df.copy()
    df["vader_label"] = df[compound_col].apply(label_from_compound)
    return df


def summarize_vader(
    df: pd.DataFrame, label_col: str = "sentiment"
) -> Dict[str, object]:
    label_counts = df["vader_label"].value_counts(dropna=False)
    neutral_rate = (df["vader_label"] == "neutral").mean()
    compound_mean_by_label = df.groupby(label_col)["vader_compound"].mean()
    return {
        "label_counts": label_counts,
        "neutral_rate": neutral_rate,
        "compound_mean_by_label": compound_mean_by_label,
    }


def evaluate_vader(
    df: pd.DataFrame, label_col: str = "sentiment"
) -> Tuple[float, str, "pd.DataFrame"]:
    from sklearn.metrics import classification_report, confusion_matrix

    non_neutral = df[df["vader_label"] != "neutral"]
    coverage = len(non_neutral) / len(df)
    y_true = non_neutral[label_col]
    y_pred = non_neutral["vader_label"]
    report = classification_report(y_true, y_pred, digits=3)
    matrix = confusion_matrix(y_true, y_pred, labels=["negative", "positive"])
    return coverage, report, matrix


def load_imdb_preprocessed(path: Path | None = None) -> pd.DataFrame:
    target_path = path or (PROCESSED_DATA_DIR / "imdb_preprocessed.csv")
    if not target_path.exists():
        raise FileNotFoundError(
            f"Vorverarbeiteter Datensatz nicht gefunden: {target_path}. "
            "Bitte Notebook 01 ausfuehren."
        )
    return pd.read_csv(target_path)


def main() -> None:
    df = load_imdb_preprocessed()
    df = add_vader_scores(df, text_col="review")
    df = add_vader_label(df)

    summary = summarize_vader(df)
    print("VADER Label-Anzahlen:", summary["label_counts"])
    print("Neutral-Anteil:", f"{summary['neutral_rate']:.2%}")
    print("Mittlerer Compound-Score je Label:", summary["compound_mean_by_label"])

    coverage, report, matrix = evaluate_vader(df)
    print("Abdeckung (nicht-neutrale Vorhersagen):", f"{coverage:.2%}")
    print(report)
    print("Konfusionsmatrix [negativ, positiv]:")
    print(matrix)
