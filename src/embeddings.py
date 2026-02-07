#embeddings.py
"""
Dokument-Embeddings:
- Word2Vec über gensim (z.B. 'word2vec-google-news-300')
- optional spaCy-Dokumentvektoren als Fallback / Alternative
"""

from typing import List, Optional
from pathlib import Path

import numpy as np

from config import MODELS_DIR

# gensim ist optional, wird aber in requirements.txt installiert
try:
    import gensim.downloader as gensim_api  # type: ignore
except Exception:
    gensim_api = None
    print(
        "[embeddings] Hinweis: gensim ist nicht verfügbar. "
        "Word2Vec-Embeddings können nicht genutzt werden."
    )

# spaCy ist optional
try:
    import spacy  # type: ignore

    try:
        spacy_embedding_model = spacy.load("en_core_web_lg")
    except OSError:
        spacy_embedding_model = None
        print(
            "[embeddings] Hinweis: spaCy-Modell 'en_core_web_lg' nicht installiert.\n"
            "Installiere es mit:\n  python -m spacy download en_core_web_lg"
        )
except Exception:
    spacy_embedding_model = None
    print(
        "[embeddings] Hinweis: spaCy ist nicht verfügbar. "
        "spaCy-Dokumentvektoren können nicht genutzt werden."
    )


def load_word2vec_google_news():
    """
    Lädt das vortrainierte GoogleNews-300-Modell über gensim.
    Speichert das Modell unter data/models/word2vec und lädt es von dort.
    """
    if gensim_api is None:
        raise RuntimeError("gensim ist nicht verfügbar.")
    model_name = "word2vec-google-news-300"
    models_dir = MODELS_DIR / "word2vec"
    model_path = models_dir / f"{model_name}.kv"

    if model_path.exists():
        from gensim.models import KeyedVectors  # type: ignore

        print(f"\nLade Word2Vec-Modell aus Cache: {model_path}")
        return KeyedVectors.load(str(model_path), mmap="r")

    print(f"\nLade Word2Vec-Modell '{model_name}' (einmaliger Download) ...")
    model = gensim_api.load(model_name)
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"[embeddings] Konnte Modell nicht nach {model_path} speichern."
        ) from exc
    print(f"Modell gespeichert: {model_path}")
    return model


def lemmas_to_word2vec_mean(
    lemmas: List[str],
    word2vec_model,
    embedding_dimension: int,
) -> np.ndarray:
    """
    Wandelt eine Lemma-Liste in den Durchschnitts-Vektor der enthaltenen Word2Vec-Wortvektoren um.
    """
    if not isinstance(lemmas, list) or len(lemmas) == 0:
        return np.zeros(embedding_dimension, dtype=np.float32)

    vectors = []
    keyed_vectors = word2vec_model

    for lemma in lemmas:
        token = lemma.lower()
        if token in keyed_vectors.key_to_index:
            vectors.append(keyed_vectors[token])

    if not vectors:
        return np.zeros(embedding_dimension, dtype=np.float32)

    return np.mean(vectors, axis=0).astype(np.float32)


def lemmas_to_spacy_doc_vector(lemmas: List[str]) -> Optional[np.ndarray]:
    """
    Nutzt ein spaCy-Modell mit Vektoren, um einen Dokumentvektor zu berechnen.
    """
    if spacy_embedding_model is None or not lemmas:
        return None

    document = spacy_embedding_model(" ".join(lemmas))
    vector = document.vector
    if vector is None or vector.size == 0:
        return None

    return vector.astype(np.float32)
