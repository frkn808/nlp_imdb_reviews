import json
from pathlib import Path

# Speicherort zentral definieren (z. B. data/models/metrics.json)
METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics" / "metrics.json"

# Ordner anlegen, falls nicht vorhanden
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)


def save_metric(key: str, value):
    """
    Speichert einen einzelnen Wert unter einem Key.
    Beispiel: save_metric("mlp_accuracy_bow", 0.8566)
    """
    data = {}

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}

    data[key] = value

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_metric(key: str, default=None):
    """
    Lädt einen einzelnen gespeicherten Wert.
    """
    if not METRICS_PATH.exists():
        return default

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            return default

    return data.get(key, default)


def load_all_metrics():
    """
    Lädt das gesamte Dictionary, z. B. für Vergleichsdiagramme.
    """
    if not METRICS_PATH.exists():
        return {}

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}
