"""
Download-Helper für das IMDB-Dataset.
Verwendet kagglehub statt opendatasets.
Prüft vorher, ob die Datei bereits in data/raw/ vorhanden ist.
"""

from pathlib import Path
import shutil
import kagglehub  # type: ignore

from src.config import RAW_DATA_DIR


IMDB_FILE_NAME = "IMDB Dataset.csv"
KAGGLE_ID = "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"


def imdb_dataset_exists() -> bool:
    """
    Prüft, ob das IMDB Dataset.csv bereits existiert.
    """
    target = RAW_DATA_DIR / IMDB_FILE_NAME
    return target.exists()


def download_imdb_dataset_kaggle() -> None:
    """
    Lädt das IMDB-Dataset via kagglehub herunter, falls nicht vorhanden.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if imdb_dataset_exists():
        print(f"✓ Datensatz bereits vorhanden: {RAW_DATA_DIR / IMDB_FILE_NAME}")
        return

    print("⏬ Datensatz nicht gefunden – lade via kagglehub...")

    # Lade das Dataset mit kagglehub
    path_to_downloaded = kagglehub.dataset_download(KAGGLE_ID)
    download_path = Path(path_to_downloaded)

    print(f"→ kagglehub Download erfolgte hier: {download_path}")

    # Die CSV suchen
    downloaded_csv = list(download_path.rglob("*.csv"))

    if not downloaded_csv:
        print("⚠ Keine CSV gefunden! Struktur des Kaggle-Datasets prüfen.")
        return

    # Normalerweise gibt es nur eine CSV
    source_csv = downloaded_csv[0]

    # Zielpfad
    target_csv = RAW_DATA_DIR / IMDB_FILE_NAME

    print(f"→ Kopiere {source_csv.name} nach {target_csv}")

    shutil.copy2(source_csv, target_csv)

    if imdb_dataset_exists():
        print(f"✓ Download abgeschlossen: {target_csv}")
    else:
        print("⚠ CSV wurde kopiert, aber Ziel-Datei fehlt. Bitte prüfen!")


if __name__ == "__main__":
    download_imdb_dataset_kaggle()
