# FinTech AI-Screener

Eine Python-Pipeline, die Börsendaten automatisiert einliest, technische Indikatoren berechnet, daraus Handelssignale ableitet und die Ergebnisse von einem lokal laufenden KI-Modell einordnen lässt. Das Ergebnis wird als HTML-Dashboard mit Charts ausgegeben.

Entstanden als schulisches und privates Projekt an der Schnittstelle von Datenanalyse und Finanzmärkten.

---

## Screenshots

![Dashboard](docs/Dashboard_AI_Analyses.png)
![Kurse](docs/NVDA_analyse.png)


---

## Funktionsweise

| Schritt | Was passiert |
|---|---|
| **1. Datenbeschaffung** | Historische Schlusskurse (1 Jahr, Tagesintervall) für SAP, Deutsche Bank, Apple und NVIDIA über `yfinance` |
| **2. Aufbereitung** | Bereinigung mit Pandas, Berechnung des 20-Tage-Durchschnitts (MA20) |
| **3. Technische Analyse** | Eigene Implementierung des RSI (Relative Strength Index, 14 Tage) |
| **4. Signallogik** | Regelbasierte Ableitung von BUY / SELL / HOLD aus Kurs, MA20 und RSI |
| **5. KI-Bewertung** | Lokales Sprachmodell (Ollama) bewertet je Aktie das Risiko und begründet die Einschätzung |
| **6. Ausgabe** | Kurs- und RSI-Charts (Matplotlib) sowie ein HTML-Dashboard mit farbcodierter Ergebnistabelle |

---

## Technische Details

**Signallogik**
- `BUY` — Kurs unter MA20 **und** RSI < 35 (mögliche Unterbewertung)
- `SELL` — Kurs über MA20 **und** RSI > 65 (mögliche Überbewertung)
- `HOLD` — alle übrigen Fälle

**KI-Anbindung**
Das Modell wird angewiesen, ausschließlich strukturiertes JSON zurückzugeben. Da Sprachmodelle dieses Format nicht zuverlässig einhalten, extrahiert ein Regex-Fallback das JSON-Objekt aus der Antwort. Schlägt auch das fehl, greift eine Fehlerbehandlung, damit die Pipeline nicht abbricht.

---

## Verwendete Technologien

`Python` · `Pandas` · `yfinance` · `Ollama` · `Matplotlib` · `HTML/CSS`

---

## Ausführen

```bash
pip install pandas yfinance ollama matplotlib
python main.py
```

Voraussetzung: Ollama läuft lokal mit dem in `KI_MODELL` hinterlegten Modell.

Ausgabedateien: `dashboard.html`, `ki_report.csv`, `<TICKER>_analyse.png`

---

## Dokumentation

- [Projektdokumentation](docs/Tien_Nguyen_FinTech_DataPipeline.pdf)
- [Präsentation](docs/Projekt_Tien_Präsentation.pdf)

---

## Hinweis

Dieses Projekt dient ausschließlich Lern- und Demonstrationszwecken. Die generierten Signale und KI-Einschätzungen sind keine Anlageberatung.
