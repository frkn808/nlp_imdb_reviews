#run_full_experiment.py
"""
Führt einen vollständigen Durchlauf durch:
- Daten laden
- Preprocessing (Tokens, Stems, Lemmas)
- Sprachmodelle (Unigram/Bigram + Perplexity)
- BoW-Features
- Naive Bayes
- MLP mit binären BoW-Features

Dieser Script soll möglichst nah an deinem bisherigen Notebook-/Skript-Workflow sein.
"""

from itertools import islice

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    IMDB_CSV_PATH,
    TRAIN_FRACTION,
    RANDOM_SEED,
    TOP_K_VOCAB_SIZE,
)
from src import preprocessing
from src import language_models
from src.features import (
    build_top_k_vocabulary,
    create_bow_matrix,
    convert_counts_to_binary,
)
from src.classifiers_naive_bayes import (
    train_naive_bayes_bow,
    predict_naive_bayes_bow,
    evaluate_classifier,
)
from src.classifiers_mlp import train_mlp_classifier, evaluate_mlp_classifier


def main() -> None:
    # ===========
    # 1) Daten laden & Preprocessing
    # ===========
    print(f"Lade IMDB-Daten aus: {IMDB_CSV_PATH}")
    reviews_df = pd.read_csv(IMDB_CSV_PATH)
    reviews_df = reviews_df.sample(
        frac=TRAIN_FRACTION, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    print("Preprocessing (Tokenisierung + Stopwörter entfernen)...")
    reviews_df["tokens_clean"] = reviews_df["review"].apply(
        preprocessing.tokenize_and_remove_stopwords
    )

    print("Stemming...")
    reviews_df["stems"] = reviews_df["tokens_clean"].apply(preprocessing.stem_tokens)
    reviews_df["text_stems"] = reviews_df["stems"].apply(lambda x: " ".join(x))

    print("Lemmatisierung...")
    reviews_df["lemmas"] = reviews_df["tokens_clean"].apply(
        preprocessing.compute_lemmas
    )
    reviews_df["text_lemmas"] = reviews_df["lemmas"].apply(lambda x: " ".join(x))

    print("\nBeispiel (erste 2 Einträge):")
    print(
        reviews_df[["tokens_clean", "stems", "lemmas"]]
        .head(2)
        .to_string(index=False)
    )

    # ===========
    # 2) Sprachmodelle (LM) – Unigram/Bigram
    # ===========
    print("\nBaue Sätze mit <s> und </s> für LM...")
    sentences = language_models.add_sentence_markers(reviews_df["lemmas"])

    train_sentences, test_sentences = language_models.train_test_split_sentences(
        sentences, train_fraction=0.8
    )
    vocabulary = language_models.build_vocabulary(train_sentences, minimum_frequency=2)

    train_sentences_mapped = language_models.apply_oov_mapping(
        train_sentences, vocabulary
    )
    test_sentences_mapped = language_models.apply_oov_mapping(
        test_sentences, vocabulary
    )

    unigram_model = language_models.UnigramModel(alpha=0.5)
    unigram_model.fit(train_sentences_mapped, vocabulary)

    bigram_model = language_models.BigramModel(alpha=0.5)
    bigram_model.fit(train_sentences_mapped, vocabulary)

    perplexity_unigram = unigram_model.perplexity(test_sentences_mapped)
    perplexity_bigram = bigram_model.perplexity(test_sentences_mapped)

    print("\n=== Perplexities (auf 20% Test der Stichprobe) ===")
    print(f"Unigram-Perplexity : {perplexity_unigram:.3f}")
    print(f"Bigram-Perplexity  : {perplexity_bigram:.3f}")
    print("Besser (niedriger):", "Bigram" if perplexity_bigram < perplexity_unigram else "Unigram")

    # ===========
    # 3) BoW-Features für Klassifikation
    # ===========
    print("\nErzeuge Top-K-Vokabular und BoW-Features...")
    top_k_words = build_top_k_vocabulary(
        reviews_df["lemmas"], vocabulary_size=TOP_K_VOCAB_SIZE
    )
    print(f"Verwende Top {len(top_k_words)} Wörter als Features.")

    count_matrix, word_to_index = create_bow_matrix(
        lemma_series=reviews_df["lemmas"], vocabulary=top_k_words
    )
    labels = reviews_df["sentiment"].values

    (
        count_train,
        count_test,
        labels_train,
        labels_test,
    ) = train_test_split(
        count_matrix,
        labels,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    # ===========
    # 4) Naive Bayes
    # ===========
    print("\n==============================")
    print("Naive-Bayes-Textklassifikation (BoW-Counts)")
    print("==============================")

    unique_classes, log_priors, log_likelihoods = train_naive_bayes_bow(
        count_train, labels_train, laplace_alpha=1.0
    )
    nb_predictions = predict_naive_bayes_bow(
        count_test, unique_classes, log_priors, log_likelihoods
    )

    nb_metrics = evaluate_classifier(
        true_labels=labels_test,
        predicted_labels=nb_predictions,
        positive_label="positive",
    )

    print("\n📈 Evaluation (Naive Bayes):")
    print(f"Accuracy : {nb_metrics['accuracy']:.4f}")
    print(f"Precision: {nb_metrics['precision']:.4f}")
    print(f"Recall   : {nb_metrics['recall']:.4f}")
    print(f"F1-Score : {nb_metrics['f1']:.4f}")
    print("\nDetaillierter Report:")
    print(nb_metrics["report"])

    # ===========
    # 5) MLP mit binären BoW-Features
    # ===========
    print("\n==============================")
    print("MLP – binäre Bag-of-Words-Features")
    print("==============================")

    binary_matrix = convert_counts_to_binary(count_matrix)
    (
        binary_train,
        binary_test,
        binary_labels_train,
        binary_labels_test,
    ) = train_test_split(
        binary_matrix,
        labels,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    mlp_classifier, label_encoder, positive_class_index = train_mlp_classifier(
        feature_matrix=binary_train,
        labels=binary_labels_train,
        hidden_layer_sizes=(128, 64, 128),
        random_state=RANDOM_SEED,
        max_iter=100,
    )

    mlp_metrics = evaluate_mlp_classifier(
        mlp_classifier=mlp_classifier,
        label_encoder=label_encoder,
        positive_class_index=positive_class_index,
        test_features=binary_test,
        test_labels=binary_labels_test,
    )

    print("\n📈 Evaluation (MLP, binäre Features):")
    print(f"Accuracy : {mlp_metrics['accuracy']:.4f}")
    print(f"Precision: {mlp_metrics['precision']:.4f}")
    print(f"Recall   : {mlp_metrics['recall']:.4f}")
    print(f"F1-Score : {mlp_metrics['f1']:.4f}")
    print("\nDetaillierter Report:")
    print(mlp_metrics["report"])
    print("Confusion matrix (MLP) – rows=true, cols=pred:")
    print(mlp_metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
