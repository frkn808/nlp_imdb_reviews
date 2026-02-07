# src/topic_modeling_utils.py
"""
Hilfsfunktionen für Themen Modellierung mit Latent Dirichlet Allocation.

Enthält Funktionen zur:
- Berechnung des Kohärenzmaßes für Latent Dirichlet Allocation
- Evaluation verschiedener Themenanzahlen
"""

from typing import List, Tuple, Iterable, Any

from gensim.models.ldamodel import LdaModel
from gensim.models.coherencemodel import CoherenceModel


def berechne_kohärenz(
    lda_modell: LdaModel,
    dokumente: Iterable[Iterable[str]],
    wörterbuch: Any,
    maß: str = "c_v",
) -> float:
    """
    Berechnet ein Kohärenzmaß für ein Latent Dirichlet Allocation Modell.

    :param lda_modell: trainiertes LdaModel
    :param dokumente: Liste von Dokumenten (Lemmata Listen)
    :param wörterbuch: Gensim Wörterbuch
    :param maß: Art der Kohärenz ("c_v", "u_mass", "c_uci", "c_npmi")
    """
    kohärenz_modell = CoherenceModel(
        model=lda_modell,
        texts=dokumente,
        dictionary=wörterbuch,
        coherence=maß,
    )
    return kohärenz_modell.get_coherence()


def teste_verschiedene_themen_anzahlen(
    corpus: Any,
    dokumente: Iterable[Iterable[str]],
    wörterbuch: Any,
    themen_anzahlen: List[int],
    zufalls_startwert: int = 42,
) -> List[Tuple[int, float]]:
    """
    Trainiert mehrere Latent Dirichlet Allocation Modelle mit unterschiedlichen
    Themenanzahlen und berechnet jeweils die Kohärenz.

    :return: Liste von Tupeln (Anzahl Themen, Kohärenzwert)
    """
    ergebnisse: List[Tuple[int, float]] = []

    for anzahl_themen in themen_anzahlen:
        print("-" * 60)
        print(f"Trainiere Latent Dirichlet Allocation Modell mit {anzahl_themen} Themen ...")

        modell = LdaModel(
            corpus=corpus,
            id2word=wörterbuch,
            num_topics=anzahl_themen,
            random_state=zufalls_startwert,
            update_every=1,
            chunksize=2000,
            passes=10,
            alpha="auto",
            per_word_topics=False,
        )

        kohärenz_wert = berechne_kohärenz(
            lda_modell=modell,
            dokumente=dokumente,
            wörterbuch=wörterbuch,
            maß="c_v",
        )

        print(f"Kohärenz für {anzahl_themen} Themen: {kohärenz_wert:.4f}")
        ergebnisse.append((anzahl_themen, kohärenz_wert))

    return ergebnisse
