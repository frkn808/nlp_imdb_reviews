#features.py
"""
Feature-Erzeugung:
- Vokabular bestimmen (Top-K-Wörter)
- Dokumente -> Bag-of-Words (Counts)
- Binäre BoW-Features
"""

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import TOP_K_VOCAB_SIZE


def build_top_k_vocabulary(
    lemma_series: pd.Series,
    vocabulary_size: int = TOP_K_VOCAB_SIZE,
) -> List[str]:
    """
    Bestimmt die Top-K häufigsten Wörter aus einer pd.Series von Lemmalisten.
    """
    all_lemmas: List[str] = []
    for lemma_list in lemma_series:
        if isinstance(lemma_list, list):
            all_lemmas.extend(lemma_list)

    lemma_counter = Counter(all_lemmas)
    most_common_words = [word for word, _ in lemma_counter.most_common(vocabulary_size)]
    return most_common_words


def build_word_to_index_map(vocabulary: List[str]) -> Dict[str, int]:
    """Erzeugt eine Mapping-Tabelle: Wort -> Index."""
    return {word: index for index, word in enumerate(vocabulary)}


def document_to_count_vector(
    lemmas: List[str], word_to_index: Dict[str, int], vocabulary_size: int
) -> np.ndarray:
    """
    Wandelt eine Lemmaliste in einen Count-Vektor (Länge = vocabulary_size) um.
    """
    count_vector = np.zeros(vocabulary_size, dtype=np.int32)
    if not isinstance(lemmas, list):
        return count_vector

    for lemma in lemmas:
        if lemma in word_to_index:
            count_vector[word_to_index[lemma]] += 1

    return count_vector


def create_bow_matrix(
    lemma_series: pd.Series, vocabulary: List[str]
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Erzeugt aus einer Lemma-Spalte eine BoW-Matrix (Counts) und gibt zusätzlich das
    Wort->Index-Mapping zurück.
    """
    vocabulary_size = len(vocabulary)
    word_to_index = build_word_to_index_map(vocabulary)
    document_vectors: List[np.ndarray] = []

    for lemma_list in lemma_series:
        count_vector = document_to_count_vector(
            lemmas=lemma_list,
            word_to_index=word_to_index,
            vocabulary_size=vocabulary_size,
        )
        document_vectors.append(count_vector)

    bow_matrix = np.vstack(document_vectors)
    return bow_matrix, word_to_index


def convert_counts_to_binary(count_matrix: np.ndarray) -> np.ndarray:
    """
    Wandelt Count-Matrix (BoW) in binäre Merkmalsmatrix um (0/1).
    """
    return (count_matrix > 0).astype(np.float32)
