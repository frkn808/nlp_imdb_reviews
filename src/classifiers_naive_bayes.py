#classifiers_naive_bayes.py
"""
Naive-Bayes-Textklassifikation auf Basis von Bag-of-Words-Features.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def train_naive_bayes_bow(
    count_matrix: np.ndarray,
    labels: np.ndarray,
    laplace_alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Trainiert einen Naive-Bayes-Klassifikator mit BoW-Count-Features.

    :param count_matrix: (n_documents, vocabulary_size)
    :param labels: Klassenlabels (z.B. Strings oder ints)
    :param laplace_alpha: Laplace-Glättung
    :return: (unique_classes, log_priors, log_likelihoods)
    """
    unique_classes = np.unique(labels)
    number_of_documents, vocabulary_size = count_matrix.shape

    log_priors = np.zeros(len(unique_classes), dtype=float)
    log_likelihoods = np.zeros((len(unique_classes), vocabulary_size), dtype=float)

    for class_index, current_class in enumerate(unique_classes):
        documents_of_class = count_matrix[labels == current_class]
        number_of_documents_in_class = documents_of_class.shape[0]

        log_priors[class_index] = math.log(
            number_of_documents_in_class / number_of_documents
        )

        word_counts_in_class = documents_of_class.sum(axis=0)  # shape (V,)
        total_word_count_in_class = word_counts_in_class.sum()

        log_likelihoods[class_index, :] = np.log(
            (word_counts_in_class + laplace_alpha)
            / (total_word_count_in_class + laplace_alpha * vocabulary_size)
        )

    return unique_classes, log_priors, log_likelihoods


def predict_naive_bayes_bow(
    count_matrix: np.ndarray,
    unique_classes: np.ndarray,
    log_priors: np.ndarray,
    log_likelihoods: np.ndarray,
) -> np.ndarray:
    """
    Sagt Klassenlabels für eine BoW-Count-Matrix vorher.
    """
    number_of_documents, _ = count_matrix.shape
    predictions: List[object] = []

    for document_index in range(number_of_documents):
        feature_vector = count_matrix[document_index]
        log_posterior = log_priors + (feature_vector * log_likelihoods).sum(axis=1)
        best_class_index = np.argmax(log_posterior)
        predictions.append(unique_classes[best_class_index])

    return np.array(predictions)


def evaluate_classifier(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    positive_label: str = "positive",
) -> Dict[str, object]:
    """
    Berechnet Accuracy, Precision, Recall, F1 und gibt zusätzlich einen String-Report zurück.
    """
    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, pos_label=positive_label)
    recall = recall_score(true_labels, predicted_labels, pos_label=positive_label)
    f1 = f1_score(true_labels, predicted_labels, pos_label=positive_label)
    report = classification_report(true_labels, predicted_labels)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
    }
