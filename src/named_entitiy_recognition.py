"""
NER-Funktionen für IMDB-Reviews mit spaCy.

Funktionen:
- load_spacy_english_model: lädt das englische spaCy Modell
- run_ner_on_texts: führt NER über eine Textliste aus und sammelt Statistiken
- compute_ner_basic_stats: berechnet einfache Kennzahlen zu NER-Ergebnissen
- get_top_entities_for_label: häufigste Entitäten pro Label
- plot_label_distribution: Balkendiagramm der Entitätstypen
- plot_entities_per_review_distribution: Histogramm Entitäten je Review
- plot_top_entities_for_label: Balkendiagramm der Top Entitäten eines Labels
- show_ner_examples: Beispielhafte NER-Ausgabe für einige Reviews
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, List, Dict, Tuple, Any
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

from config import SPACY_MODEL_DIR, SPACY_MODEL_NAME


def _resolve_spacy_model_dir() -> Path | None:
    if not SPACY_MODEL_DIR.exists():
        return None

    if (SPACY_MODEL_DIR / "config.cfg").exists():
        return SPACY_MODEL_DIR

    meta_path = SPACY_MODEL_DIR / "meta.json"
    if meta_path.exists():
        try:
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            version = meta.get("version")
        except Exception:
            version = None
        if version:
            candidate = SPACY_MODEL_DIR / f"{SPACY_MODEL_NAME}-{version}"
            if (candidate / "config.cfg").exists():
                return candidate

    for candidate in sorted(SPACY_MODEL_DIR.glob(f"{SPACY_MODEL_NAME}-*")):
        if (candidate / "config.cfg").exists():
            return candidate

    return None


def _ensure_spacy_model_dir() -> Path | None:
    resolved = _resolve_spacy_model_dir()
    if resolved is not None:
        return resolved

    try:
        from spacy.cli import download  # type: ignore
        from spacy.util import get_package_path  # type: ignore
    except Exception:
        return None

    try:
        download(SPACY_MODEL_NAME)
    except Exception:
        pass

    try:
        package_path = get_package_path(SPACY_MODEL_NAME)
    except Exception:
        return None

    try:
        SPACY_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(package_path, SPACY_MODEL_DIR, dirs_exist_ok=True)
    except Exception:
        return None

    return _resolve_spacy_model_dir()



def load_spacy_english_model():
    """
    Laedt das englische spaCy Modell aus data/models.

    Gibt das geladene nlp Objekt zurueck oder wirft eine verstaendliche Ausnahme,
    falls spaCy oder das Modell nicht installiert ist.
    """
    try:
        import spacy  # type: ignore
    except ImportError as error:
        message = (
            "spaCy ist nicht installiert.\n"
            "Installiere es zum Beispiel mit:\n"
            "  pip install spacy\n"
        )
        raise RuntimeError(message) from error

    spacy_model_path = _ensure_spacy_model_dir()
    if spacy_model_path and spacy_model_path.exists():
        return spacy.load(spacy_model_path)

    message = (
        f"Das spaCy Modell '{SPACY_MODEL_NAME}' wurde nicht gefunden.\n"
        f"Erwarteter Pfad: {SPACY_MODEL_DIR}\n"
        "Installiere es zum Beispiel mit:\n"
        f"  python -m spacy download {SPACY_MODEL_NAME}\n"
    )
    raise RuntimeError(message)


def run_ner_on_texts(
    texts: Iterable[str],
    nlp,
    batch_size: int = 64,
    n_process: int = 1,
    progress_every: int = 2000,
) -> tuple[list[int], Counter, Dict[str, Counter]]:
    """
    Führt NER über eine Menge von Texten aus und sammelt Statistiken.

    Parameter:
        texts:
            Beliebiges Iterable von Zeichenketten (zum Beispiel Liste von Reviews).
        nlp:
            spaCy Sprachmodell, zum Beispiel load_spacy_english_model().
        batch_size:
            Stapelgröße für nlp.pipe (beschleunigt die Verarbeitung).
        n_process:
            Anzahl Prozesse für nlp.pipe (1 = kein Multiprocessing).
        progress_every:
            Nach wie vielen Dokumenten ein Fortschrittsstatus ausgegeben wird.

    Rückgabe:
        entities_per_review:
            Liste: für jedes Dokument die Anzahl erkannter Entitäten.
        entity_label_counts:
            Counter: Häufigkeit jedes Entitätstyps (Label).
        entity_text_counts_by_label:
            Wörterbuch: label -> Counter(text -> Häufigkeit).
    """
    entities_per_review: list[int] = []
    entity_label_counts: Counter = Counter()
    entity_text_counts_by_label: Dict[str, Counter] = defaultdict(Counter)

    texts_list = list(texts)
    total = len(texts_list)
    print(f"Starte NER auf {total} Dokumenten ...")

    for index, document in enumerate(
        nlp.pipe(texts_list, batch_size=batch_size, n_process=n_process)
    ):
        entities = list(document.ents)
        entities_per_review.append(len(entities))

        for ent in entities:
            label = ent.label_
            text = ent.text.strip()
            if not text:
                continue
            entity_label_counts[label] += 1
            entity_text_counts_by_label[label][text] += 1

        if progress_every and (index + 1) % progress_every == 0:
            print(f"  {index + 1} / {total} Dokumente verarbeitet ...")

    print("NER abgeschlossen.")
    return entities_per_review, entity_label_counts, entity_text_counts_by_label


def compute_ner_basic_stats(
    entities_per_review: list[int],
    entity_label_counts: Counter,
) -> dict[str, Any]:
    """
    Berechnet grundlegende Statistiken über die NER-Ergebnisse.

    Rückgabe:
        Wörterbuch mit:
            - total_reviews
            - total_entities
            - average_entities_per_review
            - reviews_with_at_least_one_entity
            - share_with_entity
            - entity_label_counts
    """
    total_reviews = len(entities_per_review)
    total_entities = sum(entities_per_review)
    average_entities_per_review = (
        total_entities / total_reviews if total_reviews else 0.0
    )
    reviews_with_at_least_one_entity = sum(
        1 for value in entities_per_review if value > 0
    )
    share_with_entity = (
        reviews_with_at_least_one_entity / total_reviews if total_reviews else 0.0
    )

    stats = {
        "total_reviews": total_reviews,
        "total_entities": total_entities,
        "average_entities_per_review": average_entities_per_review,
        "reviews_with_at_least_one_entity": reviews_with_at_least_one_entity,
        "share_with_entity": share_with_entity,
        "entity_label_counts": entity_label_counts,
    }

    return stats


def print_ner_basic_stats(stats: dict[str, Any]) -> None:
    """
    Gibt die von compute_ner_basic_stats berechneten Kennzahlen lesbar aus.
    """
    print("\n=== NER Basisstatistiken ===")
    print("Anzahl analysierter Reviews           :", stats["total_reviews"])
    print("Gesamtzahl erkannter Entitäten        :", stats["total_entities"])
    print(
        "Durchschnittliche Entitäten pro Review:",
        f"{stats['average_entities_per_review']:.2f}",
    )
    print(
        "Reviews mit mindestens einer Entität  :",
        stats["reviews_with_at_least_one_entity"],
    )
    print(
        "Anteil solcher Reviews                :",
        f"{stats['share_with_entity']:.2%}",
    )

    entity_label_counts: Counter = stats["entity_label_counts"]
    print("\n=== Verteilung nach Entitätstyp (Label) ===")
    for label, count in entity_label_counts.most_common():
        print(f"{label:>10s} : {count:6d}")


def get_top_entities_for_label(
    entity_text_counts_by_label: Dict[str, Counter],
    label: str,
    top_n: int = 10,
) -> list[tuple[str, int]]:
    """
    Liefert die häufigsten Entitäten für ein gegebenes Label.

    Rückgabe:
        Liste von (Text, Häufigkeit) Paaren, höchstens top_n Einträge.
        Leere Liste, falls das Label nicht vorhanden ist.
    """
    if label not in entity_text_counts_by_label:
        return []

    return entity_text_counts_by_label[label].most_common(top_n)


def plot_label_distribution(entity_label_counts: Counter) -> None:
    """
    Balkendiagramm der Häufigkeiten aller Entitätstypen.
    """
    if not entity_label_counts:
        print("Keine Entitäten vorhanden, Diagramm entfällt.")
        return

    labels = list(entity_label_counts.keys())
    counts = [entity_label_counts[label] for label in labels]

    plt.figure(figsize=(10, 4))
    plt.bar(labels, counts)
    plt.title("Verteilung der erkannten Entitätstypen (spaCy NER)")
    plt.xlabel("Entitätstyp (Label)")
    plt.ylabel("Anzahl erkannter Entitäten")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_entities_per_review_distribution(entities_per_review: list[int]) -> None:
    """
    Histogramm der Anzahl Entitäten pro Review.
    """
    if not entities_per_review:
        print("Keine Einträge in entities_per_review, Diagramm entfällt.")
        return

    plt.figure(figsize=(8, 4))
    plt.hist(entities_per_review, bins=20)
    plt.title("Verteilung der Anzahl Entitäten pro Review")
    plt.xlabel("Anzahl Entitäten im Review")
    plt.ylabel("Häufigkeit")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_top_entities_for_label(
    entity_text_counts_by_label: Dict[str, Counter],
    label: str,
    top_n: int = 15,
) -> None:
    """
    Balkendiagramm der häufigsten Entitäten für ein bestimmtes Label.
    """
    top_entities = get_top_entities_for_label(
        entity_text_counts_by_label=entity_text_counts_by_label,
        label=label,
        top_n=top_n,
    )

    if not top_entities:
        print(
            f"Keine Entitäten mit Label '{label}' vorhanden, Diagramm entfällt."
        )
        return

    entity_names, entity_counts = zip(*top_entities)

    plt.figure(figsize=(8, 5))
    plt.barh(entity_names, entity_counts)
    plt.gca().invert_yaxis()
    plt.title(
        f"Top {len(entity_names)} Entitäten für Label '{label}' (spaCy NER)"
    )
    plt.xlabel("Häufigkeit")
    plt.tight_layout()
    plt.show()


def show_ner_examples(
    nlp,
    dataframe,
    text_column: str = "review",
    label_column: str | None = "sentiment",
    number_of_examples: int = 3,
) -> None:
    """
    Gibt für einige Zeilen eines DataFrames beispielhafte NER-Ausgaben aus.

    Parameter:
        nlp:
            spaCy Modell.
        dataframe:
            Pandas DataFrame, mindestens mit der Spalte text_column.
        text_column:
            Name der Spalte mit dem Text.
        label_column:
            Optional: Name der Spalte mit Labeln (zum Beispiel 'sentiment').
        number_of_examples:
            Anzahl der anzuzeigenden Beispiele.
    """
    from itertools import islice

    print("\n=== Beispielhafte NER-Ausgabe für einige Reviews ===")

    for dataframe_index, row in islice(
        dataframe.iterrows(), number_of_examples
    ):
        text = str(row[text_column])
        document = nlp(text)

        print("\n" + "=" * 80)
        print(f"Review Index im DataFrame: {dataframe_index}")
        if label_column is not None and label_column in dataframe.columns:
            print("Label:", row[label_column])

        print("\nReview (gekürzt):")
        print(text[:400], "..." if len(text) > 400 else "")

        print("\nErkannte Entitäten (Text, Label, Start, Ende):")
        if not document.ents:
            print("  (keine Entitäten erkannt)")
        else:
            for ent in document.ents:
                print(
                    f"  {ent.text!r:<30s}  -> {ent.label_:>10s}  "
                    f"(Span: {ent.start_char:4d}-{ent.end_char:4d})"
                )
