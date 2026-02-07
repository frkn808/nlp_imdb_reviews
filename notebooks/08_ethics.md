# Ethische Analyse & Risiko-Bewertung (Gesamtprojekt)

Wir analysieren unser NLP-Projekt basierend auf den identifizierten **Risikoquellen**. Wir betrachten dabei nicht nur das technische Modell, sondern die Auswirkungen auf Nutzer und Markt.


## 1. Analyse der Risikoquellen (Bezug zum IMDb-Datensatz)

### 1.1 Geistiges Eigentum (Intellectual Property)
Hier besteht ein Konflikt zwischen dem Trainieren von Modellen und den Rechten der Autoren.
* **Das Risiko:** Wir nutzen Tausende von Rezensionen, die kreative Schöpfungen individueller Nutzer sind, um unsere Modelle (z.B. Word2Vec oder den Classifier) zu trainieren.
* **Problem:** Wenn wir (oder Firmen wie OpenAI/Google) diese Daten ohne Zustimmung nutzen, profitieren wir von der "Gratis-Arbeit" der Kritiker. Ein generatives Modell könnte später Kritiken im Stil dieser Autoren schreiben, ohne sie zu vergüten.
* **Rechtliche Grauzone:** Text & Data Mining (TDM) ist oft erlaubt, aber die Grenze zur Urheberrechtsverletzung ist fließend, besonders wenn das Modell die Daten "reproduziert".

### 1.2 Vorsätzlicher Betrug und Täuschung
Dies ist das größte Risiko bei der Anwendung von **Sentiment-Klassifikatoren** (Notebook 03).
* **Astroturfing & Bots:** Ein gut trainierter Klassifikator kann umgedreht werden ("Adversarial Attack" oder generative Nutzung), um massenhaft Fake-Reviews zu erstellen, die genau die Wörter enthalten, die der Algorithmus als "positiv" wertet.
* **Manipulation:** Firmen könnten solche Modelle nutzen, um negative Kritiken automatisch zu erkennen und zu verstecken ("Shadowbanning"), bevor sie viral gehen. Das täuscht ein falsches Meinungsbild vor.

### 1.3 Wettbewerbsschutz
Daten sind Macht.
* **Scraping als Wettbewerbsvorteil:** Wenn wir die IMDb-Datenbank scrapen, nutzen wir die Infrastruktur eines potenziellen Konkurrenten, um ein eigenes Produkt zu bauen. Das kann als unlauterer Wettbewerb gelten.
* **Automatisierte Marktverzerrung:** Wenn ein NLP-Modell systematisch die Filme eines bestimmten Studios schlechter bewertet (z.B. durch Bias in den Trainingsdaten), entsteht ein unfairer Wettbewerbsnachteil für dieses Studio.

### 1.4 Verbraucherschutz
Der Endnutzer verlässt sich auf die Aggregation der Reviews (z.B. "80% Positiv").
* **Bias in Embeddings (Word2Vec):** Wir haben gesehen, dass Word2Vec Analogien lernt (`Man` is to `Computer` as `Woman` is to `Homemaker`?). Wenn solche sexistischen oder rassistischen Biases im Modell stecken, werden Filme mit weiblichen Hauptdarstellern oder Minderheiten eventuell ungerechtfertigt negativer klassifiziert.
* **Folge:** Der Verbraucher erhält verzerrte Empfehlungen und wird in seiner Kaufentscheidung (Kinoticket, Streaming-Abo) fehlgeleitet.

### 1.5 Transparenzpflichten
* **Kennzeichnung:** Wenn wir aus unserem Modell einen Chatbot bauen würden, der über Filme diskutiert, muss für den Nutzer klar erkennbar sein, dass er mit einer Maschine spricht (keine Täuschung über die menschliche Natur).

---

## 2. DSGVO und EU AI Act

### Ist die DSGVO (GDPR) relevant?
**Nein**
* Die DSGVO bezieht sich nur auf persönliche Daten natürlicher Personen und deren automatische Verarbeitung.   

### Einordnung im EU AI Act
Der EU AI Act bewertet Risiken von KI-Systemen:
* **Unser Sentiment-Classifier:** Fällt vermutlich unter **"Begrenztes Risiko" (Limited Risk)** oder **"Minimales Risiko"**. Es entscheidet nicht über Kreditwürdigkeit oder Gesundheit.
* **Pflichten:** Die Hauptpflicht ist Transparenz. Nutzer müssen wissen, wenn sie mit KI interagieren oder wenn Inhalte (wie Zusammenfassungen von Reviews) KI-generiert sind ("Deepfakes" im Textbereich).
* **Verbotene Praktiken:** Würden wir das Modell nutzen, um "Subliminale Techniken" anzuwenden (Nutzer unbewusst manipulieren, einen Film zu hassen), wäre das verboten.

---

## 3. Ethische Chancen (Positive Impact)

Wenn wir die Risiken (Bias, Datenschutz) in den Griff bekommen, bietet NLP auf diesem Datensatz große Chancen:

1.  **Schutz vor Hate Speech:** Unsere Klassifikatoren könnten trainiert werden, um nicht nur "negatives Sentiment", sondern toxische Sprache, Rassismus und Mobbing in Kommentaren zu erkennen und Communities sicherer zu machen.
2.  **Effiziente Filterung:** Topic Modeling hilft Nutzern, sofort zu sehen, *warum* ein Film schlecht ist (z.B. Thema "Kameraführung" vs. Thema "Langweiliger Plot"), statt 1000 Texte lesen zu müssen.
3.  **Kulturelle Analyse:** Durch die Analyse der Embeddings können wir gesellschaftliche Stereotypen in der Filmwelt aufdecken (z.B. "Wie werden Frauen in Actionfilmen beschrieben?") und so einen Diskurs über Gleichberechtigung anstoßen.