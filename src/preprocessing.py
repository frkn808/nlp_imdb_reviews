import re
import shutil
from pathlib import Path
from collections.abc import Iterable
from typing import List, Optional, Set

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TreebankWordTokenizer
from nltk.stem.snowball import SnowballStemmer

from config import SPACY_MODEL_DIR, SPACY_MODEL_NAME


# ---------------------------------------------------------------------------
# Wichtige Wörter, die trotz Stoppwort-Filter erhalten bleiben sollen
# (Sentiment-Signal: Negationen, Intensivierer, Abschwächer, Abwesenheit)
# ---------------------------------------------------------------------------

IMPORTANT_WORDS: Set[str] = {
    "not", "no", "never", "none",
    "n't", "n’t", "n‘t",
    "cannot", "can't",
    "very", "too", "so", "really", "just",
    "hardly", "barely",
    "without",
    "anything", "nothing",
}

IMPORTANT_WORDS = {w.lower() for w in IMPORTANT_WORDS}


# ---------------------------------------------------------------------------
# NLTK-Ressourcen (idempotent)
# ---------------------------------------------------------------------------

nltk.download("stopwords", quiet=True)

tokenizer = TreebankWordTokenizer()

# NLTK Stopwords laden und IMPORTANT_WORDS daraus entfernen
english_stopwords = set(stopwords.words("english"))
english_stopwords.difference_update(IMPORTANT_WORDS)

stemmer = SnowballStemmer("english")


# ---------------------------------------------------------------------------
# spaCy Modell finden / laden
# ---------------------------------------------------------------------------

def _resolve_spacy_model_dir() -> Optional[Path]:
    if not SPACY_MODEL_DIR.exists():
        return None

    if (SPACY_MODEL_DIR / "config.cfg").exists():
        return SPACY_MODEL_DIR

    meta_path = SPACY_MODEL_DIR / "meta.json"
    if meta_path.exists():
        try:
            import json
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            version = meta.get("version")
        except Exception:
            version = None

        if version:
            candidate = SPACY_MODEL_DIR / f"{SPACY_MODEL_NAME}-{version}"
            if (candidate / "config.cfg").exists():
                return candidate

    for candidate in sorted(SPACY_MODEL_DIR.glob(f"{SPACY_MODEL_NAME}-*")):
        if (candidate / "config.cfg").exists():
            return candidate

    return None


def _ensure_spacy_model_dir() -> Optional[Path]:
    resolved = _resolve_spacy_model_dir()
    if resolved is not None:
        return resolved

    try:
        from spacy.cli import download  # type: ignore
        from spacy.util import get_package_path  # type: ignore
    except Exception:
        return None

    try:
        download(SPACY_MODEL_NAME)
    except Exception:
        pass

    try:
        package_path = get_package_path(SPACY_MODEL_NAME)
    except Exception:
        return None

    try:
        SPACY_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(package_path, SPACY_MODEL_DIR, dirs_exist_ok=True)
    except Exception:
        return None

    return _resolve_spacy_model_dir()


spacy_model = None


def _apply_important_words_to_spacy(nlp) -> None:
    """
    Entfernt IMPORTANT_WORDS aus spaCy Defaults.stop_words und markiert die Lexeme als nicht-Stoppwort.
    Das wirkt nur dann, wenn später spaCy-Stoppwort-Filter genutzt wird.
    """
    try:
        for w in IMPORTANT_WORDS:
            if w in nlp.Defaults.stop_words:
                nlp.Defaults.stop_words.remove(w)
    except Exception:
        pass

    # Lexeme ebenfalls korrigieren (robust, auch für Varianten mit Apostroph)
    try:
        for w in IMPORTANT_WORDS:
            lex = nlp.vocab[w]
            lex.is_stop = False
    except Exception:
        pass


def _load_spacy_model():
    global spacy_model
    if spacy_model is not None:
        return spacy_model

    try:
        import spacy  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "[preprocessing] spaCy ist nicht verfuegbar. Lemmatisierung ist nicht moeglich."
        ) from exc

    spacy_model_path = _ensure_spacy_model_dir()
    if not spacy_model_path or not spacy_model_path.exists():
        raise RuntimeError(
            "[preprocessing] spaCy-Modell nicht gefunden. "
            f"Erwarteter Pfad: {SPACY_MODEL_DIR}"
        )

    try:
        spacy_model = spacy.load(spacy_model_path, disable=["ner"])
        _apply_important_words_to_spacy(spacy_model)
    except Exception as exc:
        raise RuntimeError(
            "[preprocessing] spaCy-Modell konnte nicht geladen werden. "
            f"Pfad: {spacy_model_path}"
        ) from exc

    return spacy_model


# ---------------------------------------------------------------------------
# Grundbereinigung (HTML entfernen)
# ---------------------------------------------------------------------------

def basic_html_cleanup(text: str) -> str:
    """
    Entfernt typische HTML-Elemente wie <br>, <br/>, <br />, mehrfach hintereinander,
    und alle übrigen HTML-Tags.
    """
    text = str(text)

    # Alle Varianten von <br>, <br/>, <br />, auch mehrfach hintereinander
    text = re.sub(r"(?is)(<\s*br\s*/?\s*>)+", " ", text)

    # Alle übrigen HTML-Tags entfernen
    text = re.sub(r"(?is)<[^>]+>", " ", text)

    return text


def normalize_special_characters(text: str) -> str:
    """
    Gemeinsame Normalisierung:
    - typografische Apostrophe vereinheitlichen
    - ,  -> weg
    - "  -> weg
    - + - = * (auch Mehrfachsterne) -> weg
    - doppelte Apostrophe / Backticks -> weg
    - Mehrfachpunkte (3 oder mehr) -> komplett weg
    - Mehrfach-! und Mehrfach-? -> auf ein Zeichen reduzieren
    """
    text = str(text)

    # Typografische Apostrophe vereinheitlichen (wichtig für n't / n’t)
    text = text.replace("’", "'").replace("‘", "'")

    # Kommas und doppelte Anführungszeichen entfernen
    text = text.replace(",", " ")
    text = text.replace("\"", " ")

    # +, -, =, * entfernen
    text = re.sub(r"[+\-=*]+", " ", text)

    # doppelte / mehrfache Apostrophe und Backticks entfernen, einfache ' bleiben
    text = re.sub(r"[`']{2,}", " ", text)

    # Mehrfachpunkte (Ellipsen) komplett entfernen
    text = re.sub(r"\.{3,}", " ", text)

    # Mehrfach-! und -? auf eins reduzieren
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)

    # Whitespace normalisieren
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize_and_lower(text: str) -> List[str]:
    """
    Zentraler Helfer:
    - tokenisiert mit TreebankWordTokenizer
    - wandelt alles in Kleinbuchstaben um
    """
    tokens = tokenizer.tokenize(text)
    return [t.lower() for t in tokens if t.strip()]


# ---------------------------------------------------------------------------
# Spezielle Varianten der Zeichenbereinigung
# ---------------------------------------------------------------------------

def clean_text_keep_stopwords_without_special_character(text: str) -> str:
    """
    Variante für:
        tokens_with_stopwords_without_special_character

    - HTML entfernen
    - Sonderzeichen normalisieren
    - Erlaubt nur: A-Z, a-z, 0-9, Leerzeichen, ., !, ?, '
    """
    text = basic_html_cleanup(text)
    text = normalize_special_characters(text)

    # Alles entfernen, was nicht A-Z, a-z, 0-9, Leerzeichen, ., !, ?, '
    text = re.sub(r"[^A-Za-z0-9\s\.\!\?']", " ", text)

    # Whitespace normalisieren
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_without_special_characters(text: str) -> str:
    """
    Variante für:
        tokens_without_stopwords_and_special_characters

    - HTML entfernen
    - Sonderzeichen normalisieren
    - Erlaubt nur: A-Z, a-z, 0-9, Leerzeichen, ., !, ?, '
    """
    text = basic_html_cleanup(text)
    text = normalize_special_characters(text)

    text = re.sub(r"[^A-Za-z0-9\s\.\!\?']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Tokenisierung und Stoppwörter
# ---------------------------------------------------------------------------

def tokenize_raw(text: str) -> List[str]:
    """
    tokens_raw:
    - Entfernt HTML
    - Normalisiert Sonderzeichen
    - Tokenisierung
    - Lowercasing direkt hier am Anfang
    """
    cleaned = basic_html_cleanup(text)
    cleaned = normalize_special_characters(cleaned)
    return _tokenize_and_lower(cleaned)


def remove_stopwords_from_tokens(tokens: Iterable[str]) -> List[str]:
    """
    Entfernt englische Stoppwörter aus einer Tokenliste.

    Wichtige Wörter (IMPORTANT_WORDS) bleiben erhalten.
    """
    out: List[str] = []
    for token in tokens:
        t = token.lower()
        if t in IMPORTANT_WORDS:
            out.append(token)
            continue
        if t in english_stopwords:
            continue
        out.append(token)
    return out


def tokens_without_stopwords_from_raw(text: str) -> List[str]:
    """
    Erzeugt tokens_without_stopwords:
    - tokens_raw aus review
    - anschließend Stoppwörter entfernen (IMPORTANT_WORDS bleiben)
    """
    tokens = tokenize_raw(text)
    return remove_stopwords_from_tokens(tokens)


def tokenize_with_stopwords_without_special_character(text: str) -> List[str]:
    """
    Erzeugt tokens_with_stopwords_without_special_character:
    - HTML entfernen
    - Sonderzeichen bereinigen
    - Tokenisieren + Lowercasing
    (Stoppwörter bleiben erhalten)
    """
    cleaned = clean_text_keep_stopwords_without_special_character(text)
    return _tokenize_and_lower(cleaned)


def tokenize_without_stopwords_and_special_characters(text: str) -> List[str]:
    """
    Erzeugt tokens_without_stopwords_and_special_characters:
    - HTML entfernen
    - Sonderzeichen bereinigen
    - Tokenisieren + Lowercasing
    - Stoppwörter entfernen (IMPORTANT_WORDS bleiben)
    """
    cleaned = clean_text_without_special_characters(text)
    tokens = _tokenize_and_lower(cleaned)
    return remove_stopwords_from_tokens(tokens)


# ---------------------------------------------------------------------------
# Stemming
# ---------------------------------------------------------------------------

def stem_tokens(tokens: Iterable[str]) -> List[str]:
    """
    Wendet Snowball-Stemming auf eine Tokenliste an.
    """
    return [stemmer.stem(str(token).lower()) for token in tokens]


# ---------------------------------------------------------------------------
# Lemmatisierung
# ---------------------------------------------------------------------------

def lemmatize_with_spacy(tokens: List[str]) -> List[str]:
    """Lemmatisiert Tokens mit spaCy."""
    if not tokens:
        return []
    model = _load_spacy_model()
    document = model(" ".join(tokens))
    return [token.lemma_.lower() for token in document if token.text.strip()]


def compute_lemmas(tokens: List[str]) -> List[str]:
    """Liefert Lemmata zu einer Tokenliste (spaCy)."""
    return lemmatize_with_spacy(list(tokens))


def preprocess_all_columns(text: str) -> dict:
    """
    Berechnet alle Spalten in einem Durchlauf, damit Saeubern und Tokenisieren
    nicht mehrfach wiederholt wird.
    """
    # 1) Raw: HTML + Normalisierung + Tokenisierung
    tokens_raw = tokenize_raw(text)

    # 2) Ohne Stoppwoerter (IMPORTANT_WORDS bleiben)
    tokens_without_stopwords = remove_stopwords_from_tokens(tokens_raw)

    # 3) Varianten mit Sonderzeichen-Regeln
    tokens_with_stopwords_without_special_character = tokenize_with_stopwords_without_special_character(text)
    tokens_without_stopwords_and_special_characters = tokenize_without_stopwords_and_special_characters(text)

    # 4) Stemming
    stems_with_stopwords_without_special_character = stem_tokens(tokens_with_stopwords_without_special_character)
    stems_without_stopwords_and_special_characters = stem_tokens(tokens_without_stopwords_and_special_characters)

    # 5) Lemmatisierung
    lemmas_with_stopwords_without_special_character = compute_lemmas(tokens_with_stopwords_without_special_character)
    lemmas_without_stopwords_and_special_characters = compute_lemmas(tokens_without_stopwords_and_special_characters)

    return {
        "tokens_raw": tokens_raw,
        "tokens_without_stopwords": tokens_without_stopwords,
        "tokens_with_stopwords_without_special_character": tokens_with_stopwords_without_special_character,
        "tokens_without_stopwords_and_special_characters": tokens_without_stopwords_and_special_characters,
        "stems_with_stopwords_without_special_character": stems_with_stopwords_without_special_character,
        "stems_without_stopwords_and_special_characters": stems_without_stopwords_and_special_characters,
        "lemmas_with_stopwords_without_special_character": lemmas_with_stopwords_without_special_character,
        "lemmas_without_stopwords_and_special_characters": lemmas_without_stopwords_and_special_characters,
    }
