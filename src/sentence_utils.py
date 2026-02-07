"""
Hilfsfunktionen für Satzverarbeitung:
- Satzsegmentierung anhand von . ! ?
- <s> </s> Marker
- Train/Test-Split auf Satzebene
- Vokabularaufbau
- OOV-Mapping
"""

import random
from collections import Counter
from typing import Iterable, List, Tuple

from config import RANDOM_SEED


# -------------------------------------------------------------------------
# Satzsegmentierung aus Lemmas / Tokens
# -------------------------------------------------------------------------

def build_sentences_from_tokens(tokens: List[str]) -> List[List[str]]:
    """
    Bildet Sätze aus einer Tokenliste.
    
    Satzendezeichen: ., !, ?

    Diese Zeichen dienen nur als Trenner und werden nicht in die Sätze übernommen.

    Beispiel:
    ["i", "love", "this", "movie", ".", "truly", "great", "!"]
    ->
    [
        ["i", "love", "this", "movie"],
        ["truly", "great"]
    ]
    """
    sentences = []
    current_sentence = []

    for token in tokens:
        if token in {".", "!", "?"}:     # Satzende
            if current_sentence:
                sentences.append(current_sentence)
                current_sentence = []
        else:
            current_sentence.append(token)

    if current_sentence:
        sentences.append(current_sentence)

    return sentences


def build_sentences_from_lemma_column(lemma_lists: Iterable[List[str]]) -> List[List[str]]:
    """
    Erhält eine Iterable von Tokenlisten (z. B. deine Lemma-Spalte)
    und macht daraus eine flache Liste von Sätzen.

    Iteriert über jedes Review und baut daraus Sätze.
    """
    all_sentences = []
    for lemmas in lemma_lists:
        sents = build_sentences_from_tokens(lemmas)
        all_sentences.extend(sents)
    return all_sentences

# -------------------------------------------------------------------------
# Variante B: Ganzer Review = ein Satz (keine Satztrennung)
# -------------------------------------------------------------------------

def build_whole_review_sentences(lemma_lists: Iterable[List[str]]) -> List[List[str]]:
    """
    Erzeugt 'Sätze' ohne echte Satztrennung.
    Jeder Review wird zu genau einem Satz.
    
    Regeln:
    - Entfernt nur Satzzeichen ., !, ?
    - KEINE Segmentierung anhand dieser Zeichen
    - Gibt eine Liste von Sätzen zurück (ein Satz pro Review)

    Beispiel:
        ["i","love","this","movie",".","truly","great","!"]
    wird zu:
        ["i","love","this","movie","truly","great"]
    """
    sentences = []

    for tokens in lemma_lists:
        # Satzzeichen entfernen, aber nicht splitten
        cleaned = [t for t in tokens if t not in {".", "!", "?"}]

        if cleaned:
            sentences.append(cleaned)

    return sentences

# -------------------------------------------------------------------------
# MARKER-FUNKTION
# -------------------------------------------------------------------------

def add_sentence_markers(sentences: Iterable[Iterable[str]]) -> List[List[str]]:
    """
    Fügt <s> und </s> an jede Satzliste an.
    Erwartet: sentences = Liste von Tokenlisten (Sätze)
    """
    output = []
    for tokens in sentences:
        cleaned = [t.lower() for t in tokens if t]
        if not cleaned:
            continue
        output.append(["<s>"] + cleaned + ["</s>"])
    return output


# -------------------------------------------------------------------------
# Train-Test-Split
# -------------------------------------------------------------------------

def train_test_split_sentences(
    sentences: List[List[str]], train_fraction: float
) -> Tuple[List[List[str]], List[List[str]]]:
    indices = list(range(len(sentences)))
    random.seed(RANDOM_SEED)
    random.shuffle(indices)

    cutoff = int(train_fraction * len(indices))
    train_idx = indices[:cutoff]
    test_idx = indices[cutoff:]

    return [sentences[i] for i in train_idx], [sentences[i] for i in test_idx]


# -------------------------------------------------------------------------
# Vokabular
# -------------------------------------------------------------------------

def build_vocabulary(
    train_sentences: List[List[str]], minimum_frequency: int = 2
) -> set[str]:
    word_counter = Counter(w for sent in train_sentences for w in sent if w != "<s>")

    vocab = {w for w, cnt in word_counter.items() if cnt >= minimum_frequency}
    vocab.update({"<s>", "</s>", "<UNK>"})
    return vocab


# -------------------------------------------------------------------------
# OOV-Mapping
# -------------------------------------------------------------------------

def map_oov_tokens(sentence: List[str], vocabulary: set[str]) -> List[str]:
    return [w if w in vocabulary else "<UNK>" for w in sentence]


def apply_oov_mapping(sentences: List[List[str]], vocabulary: set[str]) -> List[List[str]]:
    return [map_oov_tokens(sentence, vocabulary) for sentence in sentences]
