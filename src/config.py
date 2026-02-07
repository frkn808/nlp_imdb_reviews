#config.py
"""
Zentrale Konfiguration für das IMDB Natural Language Processing Projekt.
"""

from pathlib import Path

# Projektwurzel = Ordner, in dem src/ liegt
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Datenverzeichnisse
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = DATA_DIR / "models"
METRICS_DIR: Path = DATA_DIR / "metrics"

# spaCy Modelle
SPACY_MODEL_NAME: str = "en_core_web_lg"
SPACY_MODELS_DIR: Path = MODELS_DIR / "spacy"
SPACY_MODEL_DIR: Path = SPACY_MODELS_DIR / SPACY_MODEL_NAME

# Standard-Dateiname für das IMDB Datenset
IMDB_CSV_FILENAME: str = "IMDB Dataset.csv"
IMDB_CSV_PATH: Path = RAW_DATA_DIR / IMDB_CSV_FILENAME

# Reproduzierbarkeit
RANDOM_SEED: int = 42
TRAIN_FRACTION: float = 0.80

# Merkmalsdimensionen
TOP_K_VOCAB_SIZE: int = 1000  # für Bag of Words Merkmale

