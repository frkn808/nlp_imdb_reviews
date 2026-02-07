#bow_features.py
"""
Bag-of-Words Feature Engineering:
- Top-K Vokabular
- Count-Matrix (Dokument-Term-Matrix)
"""

from collections import Counter
from typing import List, Dict, Tuple


def build_top_k_vocabulary(
    lemma_list: List[List[str]],
    vocabulary_size: int,
) -> List[str]:
    """
    Zählt alle Lemmas und nimmt die Top-K Wörter.
    """
    counter = Counter()
    for lemmas in lemma_list:
        counter.update(lemmas)

    return [w for w, _ in counter.most_common(vocabulary_size)]


def create_bow_matrix(
    lemma_series,
    vocabulary: List[str],
) -> Tuple[List[List[int]], Dict[str, int]]:
    """
    Wandelt eine Liste von Lemma-Listen in eine Count-Matrix um.
    """
    word_to_index = {w: i for i, w in enumerate(vocabulary)}
    matrix = []

    for lemmas in lemma_series:
        vec = [0] * len(vocabulary)
        for token in lemmas:
            if token in word_to_index:
                vec[word_to_index[token]] += 1
        matrix.append(vec)

    return matrix, word_to_index
