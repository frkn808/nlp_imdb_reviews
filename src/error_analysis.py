# src/error_analysis.py
"""
Hilfsfunktionen für die Analyse von Fehlklassifikationen.

Diese Funktionen sind bewusst generisch gehalten, so dass sie mit
beliebigen scikit-learn Klassifikatoren und LabelEncodern genutzt
werden können.
"""

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import LabelEncoder
import pandas as pd


def finde_falschklassifizierte(
    classifier: ClassifierMixin,
    label_encoder: LabelEncoder,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    anzahl: int = 5,
) -> List[Dict[str, Any]]:
    """
    Bestimmt die ersten 'anzahl' falsch klassifizierten Beispiele.

    Es wird davon ausgegangen, dass:
      - classifier.predict(...) kodierte Labels zurückgibt
      - label_encoder die Kodierung der Labels vorgibt
    """
    encoded_true = label_encoder.transform(test_labels)
    encoded_pred = classifier.predict(test_features)

    decoded_true = label_encoder.inverse_transform(encoded_true)
    decoded_pred = label_encoder.inverse_transform(encoded_pred)

    falsch: List[Dict[str, Any]] = []

    for index in range(len(decoded_true)):
        if decoded_true[index] != decoded_pred[index]:
            falsch.append(
                {
                    "index_im_test": index,
                    "wahres_label": decoded_true[index],
                    "vorhergesagtes_label": decoded_pred[index],
                }
            )
        if len(falsch) >= anzahl:
            break

    return falsch


def zeige_falschklassifiziert(
    falschliste: List[Dict[str, Any]],
    gesamtdaten: pd.DataFrame,
    index_spalte_dataframe: str = "review",
    lemma_spalte_dataframe: str = "lemmas",
    index_abbildung_test_zu_global: Optional[np.ndarray] = None,
) -> None:
    """
    Gibt die falsch klassifizierten Beispiele lesbar auf der Konsole aus.

    Wenn 'index_abbildung_test_zu_global' übergeben wird, wird der
    Index im Testset auf die Zeilennummer im ursprünglichen DataFrame
    abgebildet. Andernfalls wird der Testindex direkt verwendet.
    """
    for eintrag in falschliste:
        print("=" * 80)
        index_im_test = eintrag["index_im_test"]

        if index_abbildung_test_zu_global is not None:
            original_index = int(index_abbildung_test_zu_global[index_im_test])
        else:
            original_index = index_im_test

        print(f"Globaler Index im DataFrame: {original_index}")
        print(f"Wahres Label        : {eintrag['wahres_label']}")
        print(f"Vorhergesagtes Label: {eintrag['vorhergesagtes_label']}")

        if index_spalte_dataframe in gesamtdaten.columns:
            text = str(gesamtdaten.loc[original_index, index_spalte_dataframe])
            print("\nReview Text (gekürzt):")
            print(text[:500], "..." if len(text) > 500 else "")
        else:
            print("\nReview Text Spalte wurde nicht gefunden.")

        if lemma_spalte_dataframe in gesamtdaten.columns:
            lemmas = gesamtdaten.loc[original_index, lemma_spalte_dataframe]
            print("\nLemmata:")
            print(lemmas[:40])
        else:
            print("\nLemma Spalte wurde nicht gefunden.")

        print()
