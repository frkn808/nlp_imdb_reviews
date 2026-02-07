"""
Unigram Sprachmodell und Bigram Sprachmodell mit Perplexität.
"""

import math
from collections import Counter
from typing import List, Tuple


class UnigramModel:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.unigram_counts: Counter[str] = Counter()
        self.total: int = 0
        self.vocabulary: set[str] = set()

    def fit(self, sentences: List[List[str]], vocabulary: set[str]) -> None:
        """
        Zählt die Wortvorkommen in allen Sätzen und speichert das Vokabular.
        """
        self.vocabulary = vocabulary
        self.unigram_counts = Counter(word for sentence in sentences for word in sentence)
        self.total = sum(self.unigram_counts.values())

    def probability(self, word: str) -> float:
        """
        Gibt die geglättete Wahrscheinlichkeit eines Wortes zurück.
        """
        vocabulary_size = len(self.vocabulary)
        return (self.unigram_counts[word] + self.alpha) / (
            self.total + self.alpha * vocabulary_size
        )

    def perplexity(self, sentences: List[List[str]]) -> float:
        """
        Berechnet die Perplexität des Modells auf einer Menge von Sätzen.
        Das Startsymbol <s> wird dabei ignoriert.
        """
        log_sum = 0.0
        token_count = 0

        for sentence in sentences:
            for word in sentence:
                if word == "<s>":
                    continue
                probability = self.probability(word)
                log_sum += math.log(probability)
                token_count += 1

        if token_count == 0:
            return float("inf")

        return math.exp(-log_sum / token_count)


class BigramModel:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.context_counts: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, sentences: List[List[str]], vocabulary: set[str]) -> None:
        """
        Zählt Bigramme (vorheriges Wort, aktuelles Wort) und die Kontextvorkommen.
        """
        self.vocabulary = vocabulary
        for sentence in sentences:
            for previous_word, current_word in zip(sentence[:-1], sentence[1:]):
                self.bigram_counts[(previous_word, current_word)] += 1
                self.context_counts[previous_word] += 1

    def conditional_probability(self, previous_word: str, current_word: str) -> float:
        """
        Berechnet die bedingte Wahrscheinlichkeit P(aktuelles Wort | vorheriges Wort)
        mit additiver Glättung.
        """
        vocabulary_size = len(self.vocabulary)
        numerator = self.bigram_counts[(previous_word, current_word)] + self.alpha
        denominator = self.context_counts[previous_word] + self.alpha * vocabulary_size
        return numerator / denominator

    def perplexity(self, sentences: List[List[str]]) -> float:
        """
        Berechnet die Perplexität auf Basis der Bigram Wahrscheinlichkeiten.
        """
        log_sum = 0.0
        bigram_count = 0

        for sentence in sentences:
            for previous_word, current_word in zip(sentence[:-1], sentence[1:]):
                probability = self.conditional_probability(previous_word, current_word)
                log_sum += math.log(probability)
                bigram_count += 1

        if bigram_count == 0:
            return float("inf")

        return math.exp(-log_sum / bigram_count)

    def top_bigrams(self, top_n: int = 20) -> list[tuple[tuple[str, str], float]]:
        """
        Gibt die häufigsten Bigramme anhand der Modellwahrscheinlichkeit zurück.
        """
        scored: list[tuple[tuple[str, str], float]] = []

        for (previous_word, current_word), _ in self.bigram_counts.items():
            probability = self.conditional_probability(previous_word, current_word)
            scored.append(((previous_word, current_word), probability))

        scored_sorted = sorted(scored, key=lambda pair: pair[1], reverse=True)
        return scored_sorted[:top_n]
