# NLP IMDb Movie Project

> Dieses Repository ist Teil des **NLP-Kurses von Prof. Dr. Anna Kruspe** an der **Hochschule München**.
>
> Alle Aufgaben des Kurses wurden vollständig in **Jupyter Notebooks** bearbeitet, die sich im Ordner `notebooks/` befinden.

---

## 📌 Projektübersicht
In diesem Projekt bearbeiten wir verschiedene Aufgaben aus dem Bereich **Natural Language Processing (NLP)** anhand von IMDb-Filmbewertungen. Der Fokus liegt auf der praktischen Umsetzung der Aufgabenstellungen aus dem Kurs mithilfe von Python, Jupyter Notebooks und gängigen NLP-Bibliotheken.

---

## ⚙️ Setup

### 1️⃣ Virtuelle Umgebung (Python 3.11)
**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
```

**macOS/Linux (bash/zsh):**
```bash
python3 -m venv .venv311
source .venv311/bin/activate
```

### 2️⃣ Abhängigkeiten installieren
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
### 3️⃣ spaCy-Modell herunterladen
```bash
python -m spacy download en_core_web_lg
```

⸻

## 📓 Jupyter Notebooks

### 📊 Datensatz

Die verwendeten Daten stammen von **Kaggle (IMDb Movie Reviews Dataset)**:  
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Der Datensatz wird im Notebook **`00` automatisch über die Kaggle-API heruntergeladen** und weiterverarbeitet.  
Falls der automatische Download nicht funktionieren sollte, kann der Datensatz auch manuell von der Kaggle-Website heruntergeladen werden.

In diesem Fall:
1. Den Datensatz auf Kaggle herunterladen  
2. Einen Ordner `raw/` im Verzeichnis `data/` erstellen  
3. Die heruntergeladenen Rohdaten in den Ordner `data/raw/` ablegen  
   Die Datei sollte dabei **`IMDB Dataset.csv`** genannt werden.

Anschließend kann das Notebook `00` erneut ausgeführt oder mit den weiteren Notebooks fortgefahren werden.

### ▶️ Ausführung der Notebooks
Bitte stellen Sie sicher, dass Sie in Jupyter die virtuelle Umgebung .venv311 als Kernel auswählen.

Alle Aufgaben werden schrittweise in den Notebooks im Ordner `notebooks/` gelöst.  

Zunächst sollten **die Notebooks `00` und `01`** ausgeführt werden, da sie die grundlegende Vorverarbeitung der Daten enthalten.  
Alternativ haben wir die **bereits vorverarbeitete CSV-Datei** im Ordner `data/` beigelegt.  
Bei Verwendung dieser Dateien können die Notebooks `00` und `01` übersprungen werden, und es kann direkt mit den nachfolgenden Notebooks fortgefahren werden.

⸻

## 📁 Ordnerstruktur

NLP_IMDBMOVIE/  
│  
│── data/           # Heruntergeladene oder erzeugte Daten  
│── notebooks/      # Jupyter Notebooks mit Outputs zur Bearbeitung der Aufgaben  
│── src/            # Python-Quellcode (Funktionen für die Notebooks)  
│── task/           # Aufgabenstellungen des Kurses  
│    
│── .gitignore  
│── CONTRIBUTION.md # Beschreibung der Zusammenarbeit im Team  
│── README.md  
│── requirements.txt  


⸻

## 🤝 Zusammenarbeit

Details zur Arbeitsweise und Zusammenarbeit im Team sind in der Datei CONTRIBUTION.md dokumentiert.

## 👥 Teammitglieder

- Furkan Aksakal
- Enes Yasaroglu
- Martin Rein

⸻

## Kurskontext

Kurs: Natural Language Processing
Dozentin: Prof. Dr. Anna Kruspe
Hochschule: Hochschule München

⸻

Dieses README dient als strukturierte Übersicht für Setup, Projektinhalt und Organisation des Repositories.