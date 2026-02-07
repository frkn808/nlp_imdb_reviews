#classifiers_mlp.py
"""
MLP-Klassifikatoren für:
- binäre BoW-Features
- beliebige dichte Embeddings (z.B. Word2Vec oder spaCy-Dokumentvektoren)
"""

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder


def train_mlp_classifier(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    hidden_layer_sizes: Tuple[int, ...] = (128, 64, 128),
    random_state: int = 42,
    max_iter: int = 100,
) -> Tuple[MLPClassifier, LabelEncoder, int]:
    """
    Trainiert ein MLP auf beliebigen Features (BoW binär, Word-Embeddings usw.)

    :return: (trainiertes_MLP, label_encoder, index_positiver_klasse)
    """
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    if "positive" in label_encoder.classes_:
        positive_class_index = int(
            np.where(label_encoder.classes_ == "positive")[0][0]
        )
    else:
        positive_class_index = 1 if len(label_encoder.classes_) > 1 else 0

    mlp_classifier = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=5,
        validation_fraction=0.1,
        random_state=random_state,
        verbose=False,
    )

    mlp_classifier.fit(feature_matrix, encoded_labels)

    return mlp_classifier, label_encoder, positive_class_index


def evaluate_mlp_classifier(
    mlp_classifier: MLPClassifier,
    label_encoder: LabelEncoder,
    positive_class_index: int,
    test_features: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, object]:
    """
    Evaluiert ein trainiertes MLP und gibt Metriken + Reports zurück.
    """
    encoded_test_labels = label_encoder.transform(test_labels)
    encoded_predictions = mlp_classifier.predict(test_features)

    accuracy = accuracy_score(encoded_test_labels, encoded_predictions)
    precision = precision_score(
        encoded_test_labels,
        encoded_predictions,
        pos_label=positive_class_index,
        zero_division=0,
    )
    recall = recall_score(
        encoded_test_labels,
        encoded_predictions,
        pos_label=positive_class_index,
        zero_division=0,
    )
    f1 = f1_score(
        encoded_test_labels,
        encoded_predictions,
        pos_label=positive_class_index,
        zero_division=0,
    )

    decoded_test_labels = label_encoder.inverse_transform(encoded_test_labels)
    decoded_predictions = label_encoder.inverse_transform(encoded_predictions)

    report = classification_report(decoded_test_labels, decoded_predictions, digits=4)
    confusion = confusion_matrix(decoded_test_labels, decoded_predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
        "confusion_matrix": confusion,
    }
