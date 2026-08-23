import pandas as pd  # Tabellen
import yfinance as yf  # Börsendaten
import json  # Datenformate
import re  # Für die Textmuster
import ollama  # Die lokale KI
import matplotlib.pyplot as plt  # Für die Diagramme
import matplotlib.dates as mdates  # Für die Datumsachse

# Die Konstanten
TICKER_LISTE = ["SAP.DE", "DBK.DE", "AAPL", "NVDA"]
TICKER_NAMEN = {
    "SAP.DE": "SAP",
    "DBK.DE": "Deutsche Bank",
    "AAPL": "Apple",
    "NVDA": "NVIDIA",
}
ZEITRAUM = "1y"
INTERVALL = "1d"
KI_MODELL = "gemma4:12b"


def berechne_rsi(series, period=14):
    delta = series.diff()
    # Nimmt die Spalte der reinen Aktienkursen (series) und wandelt diese in eine neue Spalte mit den täglichen Kurssprüngen in delta um
    gewinn = delta.clip(lower=0)
    # Filtert die Tage mit Verlusten raus also wenn das Delta negativ war wird es auf 0 gesetzt
    verlust = (-delta).clip(lower=0)
    # Filtert die Gewinntage und setzt Gewinne auf 0 und Verluste (negative Zahlen) werden positiv

    avg_gewinne = gewinn.rolling(window=period).mean()
    # Geht durch die Tabelle und berechnet für jeden Tag den Durchschnitt der Gewinne der letzten 14 Tage
    avg_verluste = verlust.rolling(window=period).mean()
    # Macht das selbe nur für die Verluste

    rs = avg_gewinne / avg_verluste
    # Berechnet den RS (Relative Strength) zwischen den durchschnittlichen Gewinne und Verluste
    rsi = 100 - (100 / (1 + rs))
    # Berechnet den RSI mit der Formel. Ergebnis immer von 0 bis 100 Skala

    return rsi


def signale_generieren(row, ticker):
    # Es prüft ein einzeln Aktie von einem einzigen Tag (Zeile) und prüft die Logik

    kuerzer = ticker.replace(".DE", "")
    # Macht das .DE weg von den Tickern
    kurs = row[ticker]
    # Holt den echten Schlusskurs der Aktie an diesem Tag aus der Zeile
    ma20 = row[f"{kuerzer}_MA20"]
    # Holt den 20-Tage durchschnitt der Aktie aus der Zeile
    rsi_val = row[f"{kuerzer}_RSI"]
    # Holt den berechneten RSI Wert der Aktie aus der Zeile

    if kurs < ma20 and rsi_val < 35:
        return "BUY"  # Unterbewertet
    elif kurs > ma20 and rsi_val > 65:
        return "SELL"  # Überbewertet
    else:
        return "HOLD"  # Nichts tun


def ki_risikobewertung(TICKER, kurs, ma20, rsi, signal):
    # Gibt der lokalen KI die Daten und sorgt das die Antwort sauber verarbeitet wird

    prompt = f"""Du bist ein professioneller Finanzanalyst. Bewerte das Risiko für die folgende Aktie.

    Aktie: {TICKER}
    Aktueller Kurs:  {kurs:.2f}
    MA20 (20-Tage durchschnitt):  {ma20:.2f}
    RSI (14 Tage):   {rsi:.1f}
    Algorithmisches Signal: {signal}

    Antwort NUR im JSON-Format, ohne unnötige Wörter und ohne weitere Erklärung:
    {{"risiko": "LOW" oder "MEDIUM" oder "HIGH", "begruendung": "Ein Satz Begründung"}}"""
    # Der Prompt an die KI durch den f string werden die Zahlen als Text auch geschickt

    try:
        antwort = ollama.chat(
            model=KI_MODELL, messages=[{"role": "user", "content": prompt}]
        )
        # Sendet den Prompt an die KI und wartet auf die Antwort
        text = antwort["message"]["content"].strip()
        # Holt den Kontent der Textantwort der KI von Ollama heraus

        match = re.search(r"\{.*?\}", text, re.DOTALL)
        # Sucht im Text nach den geschweiften Klammern falls die KI fälschlicherweise was um die JSON was geschrieben hat
        if match:
            return json.loads(match.group())
            # Wandelt den JSON Text in ein Python Dictionary um damit man damit was anfangen kann
        return {"risiko": "MEDIUM", "begruendung": text[:120]}

    except Exception as e:
        return {"risiko": "N/A", "begruendung": f"KI_Fehler: {e}"}
        # Falls die KI nicht funktioniert oder die JSON fehlerhaft ist, gibt es eine Fehlermeldung ab


def ki_analyse(df, TICKER_LISTE):
    # Nimmt 2 Parameter df und TICKER_LISTE
    letzter_tag = df.iloc[-1]
    # Mit .iloc[-1] wird auf die aller letzte Zeile des DataFrames zugegriffen, da es chronologisch sortiert ist also der aktuellste Handelstag.
    ergebnisse = []
    # Leere Liste wo dann die Analyseergebnisse zu jeder Aktie gesammelt wird
    for ticker in TICKER_LISTE:
        kuerzer = ticker.replace(".DE", "")
        kurs = letzter_tag[ticker]
        # Nimmt die zuvor extrahierte letzte Zeile also letztem Tag und liest den Wert aus der jeweilligen Aktie
        ma20 = letzter_tag[f"{kuerzer}_MA20"]
        # Spaltenname wird erzeugt und der zugehörige MA20 Wert wird geladen zum Tag
        rsi_val = letzter_tag[f"{kuerzer}_RSI"]
        # Genauso nochmal nur für den RSI Wert geladen für den Tag
        signal = letzter_tag[f"{kuerzer}_Signal"]
        # Der generiert Signal (BUY / SELL / HOLD) wird geladen

        ki_out = ki_risikobewertung(ticker, kurs, ma20, rsi_val, signal)
        # Funktion für die KI Bewertung wird aufgerufen und die jeweiligen Daten werden dieser gegeben.
        # Die KI verarbeitet dann den Kontext und die ausgegebene JSON basiertes Python Dictionary wird dann gespeichert
        ergebnisse.append(
            # Fügt der erstellten Liste ein Element hinzu was ein Schlüssel-Wert Paar ist (Dictionary {}) das die Informationen der Aktie bündelt für später
            {
                "Ticker": kuerzer,
                # gekürzter Name
                "Name": TICKER_NAMEN[ticker],
                # Vollständiger Name
                "Kurs": round(kurs, 2),
                # Die Aktie gerundet auf 2 Nachkommastellen
                "MA20": round(ma20, 2),
                # Der MA20 Wert gerundet auf 2 Nachkommastellen
                "RSI": round(rsi_val, 1),
                # Der RSI Wert auf 1 Nachkommastelle gerundet
                "Signal": signal,
                # Der Signal (BUY / SELL / HOLD)
                "KI-Risiko": ki_out.get("risiko", "N/A"),
                # nutzt .get("risiko", "N/A") als Absicherung falls das Feld risiko in JSON vergessen hat und das Programm nicht abstürzt
                "KI-Begruendung": ki_out.get("begruendung", ""),
                # Liest die Text Begründung der KI aus und falls nicht vorhanden bleibt das Feld "" leer
            }
        )

    df_report = pd.DataFrame(ergebnisse)
    # Die vollständige Liste wird nun in ein neues eigenständiges DataFrame konvertiert, also eine neue Tabelle
    df_report.to_csv("ki_report.csv", index=False)
    # Die erstellte Tabelle wird als CSV Datei auf die Festplatte erstellt, index=False verhindert das Pandas unbenannte unnötige Spalten erstellt
    return df_report


def erstelle_diagramme(df, ticker_liste):
    print("\n[INFO] Erstelle Chart-Diagramme...")
    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        name = TICKER_NAMEN[ticker]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
        )
        fig.suptitle(f"{name} ({ticker}) – Kursanalyse", fontsize=14, fontweight="bold")

        # Kurs + MA20
        ax1.plot(df.index, df[ticker], label="Kurs", color="#1f77b4", linewidth=1.5)
        ax1.plot(
            df.index,
            df[f"{kurzer}_MA20"],
            label="MA20",
            color="#ff7f0e",
            linewidth=1.5,
            linestyle="--",
        )

        # Signale einzeichnen
        buy_tage = df[df[f"{kurzer}_Signal"] == "BUY"]
        sell_tage = df[df[f"{kurzer}_Signal"] == "SELL"]
        ax1.scatter(
            buy_tage.index,
            buy_tage[ticker],
            marker="^",
            color="green",
            s=60,
            zorder=5,
            label="BUY",
        )
        ax1.scatter(
            sell_tage.index,
            sell_tage[ticker],
            marker="v",
            color="red",
            s=60,
            zorder=5,
            label="SELL",
        )
        ax1.set_ylabel("Kurs")
        ax1.legend(loc="upper left")
        ax1.grid(alpha=0.3)

        # RSI
        ax2.plot(
            df.index,
            df[f"{kurzer}_RSI"],
            color="purple",
            linewidth=1.2,
            label="RSI (14)",
        )
        ax2.axhline(70, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        ax2.axhline(30, color="green", linestyle="--", linewidth=0.8, alpha=0.7)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI")
        ax2.grid(alpha=0.3)

        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.xticks(rotation=30)
        plt.tight_layout()

        # Direkt im Hauptordner speichern, damit das HTML es findet
        plt.savefig(f"{kurzer}_analyse.png", dpi=150, bbox_inches="tight")
        plt.close()


def dashboard_erstellen(df_report, ticker_liste):
    # Tabelle generieren & einfärben
    tabellen_html = df_report.to_html(index=False, classes="fintech-table")
    replacements = {
        "<td>BUY</td>": "<td><span class='badge buy'>BUY</span></td>",
        "<td>SELL</td>": "<td><span class='badge sell'>SELL</span></td>",
        "<td>HOLD</td>": "<td><span class='badge hold'>HOLD</span></td>",
        "<td>HIGH</td>": "<td><span class='badge sell'>HIGH</span></td>",
        "<td>LOW</td>": "<td><span class='badge buy'>LOW</span></td>",
        "<td>MEDIUM</td>": "<td><span class='badge hold'>MEDIUM</span></td>",
    }
    for alt, neu in replacements.items():
        tabellen_html = tabellen_html.replace(alt, neu)

    # Die Bild-Sektionen für HTML zusammenbauen
    charts_html = ""
    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        name = TICKER_NAMEN[ticker]
        charts_html += f"""
        <div class="chart-card">
            <h2>{name} ({kurzer})</h2>
            <img src="{kurzer}_analyse.png" alt="Analyse {name}">
        </div>
        """

    # Das HTML-Gerüst mit CSS für die Bildboxen
    html_geruest = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>FinTech KI Dashboard</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background-color: #f4f7f6; margin: 40px; color: #333; }}
        .container {{ max-width: 1100px; margin: 0 auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }}
        h1 {{ color: #2c3e50; margin-top: 0; border-bottom: 2px solid #eaeaea; padding-bottom: 15px; }}
        p {{ color: #7f8c8d; font-size: 14px; }}
        
        .fintech-table {{ width: 100%; border-collapse: collapse; margin: 25px 0 50px 0; font-size: 15px; }}
        .fintech-table th {{ background-color: #2c3e50; color: white; padding: 14px; }}
        .fintech-table td {{ padding: 14px; border-bottom: 1px solid #edf2f7; }}
        
        .badge {{ padding: 6px 12px; border-radius: 20px; font-weight: bold; font-size: 12px; display: inline-block; }}
        .buy {{ background-color: #c6f6d5; color: #22543d; }}
        .sell {{ background-color: #fed7d7; color: #742a2a; }}
        .hold {{ background-color: #edf2f7; color: #4a5568; }}
        
        /* NEU: Styling für die Bild-Karten */
        .chart-card {{ background: #fafafa; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px; margin-bottom: 30px; text-align: center; }}
        .chart-card h2 {{ text-align: left; color: #2d3748; font-size: 18px; margin-top: 0; }}
        .chart-card img {{ max-width: 100%; height: auto; border-radius: 4px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }}
    </style>
</head>
<body>
    <div class="container">
        <h1>FinTech AI-Screener Dashboard</h1>
        <p>Letztes Update: {pd.Timestamp.now().strftime("%d.%m.%Y %H:%M:%S")} Uhr | Lokale KI: {KI_MODELL}</p>
        
        {tabellen_html}
        
        <hr style="border: 0; border-top: 2px solid #eaeaea; margin: 40px 0;">
        <h1>Historische Chartanalysen</h1>
        
        {charts_html}
        
    </div>
</body>
</html>"""

    with open("dashboard.html", "w", encoding="utf-8") as f:
        f.write(html_geruest)
    print("[INFO] Dashboard erfolgreich als 'dashboard.html' gespeichert!")


def marktdaten_laden(TICKER_LISTE, ZEITRAUM, INTERVALL):
    # Die eigentliche Datenverarbeitung ist hier wenn der Code startet

    daten = yf.download(TICKER_LISTE, period=ZEITRAUM, interval=INTERVALL)
    # Gibt die historischen Daten für alle Aktien für ein Jahr aus Yahoo Finance

    schlusskurse = daten["Close"].copy()
    # Filtern der Daten bis auf die Schlusskurse ("Close") und kopieren diese Spalte

    for ticker in TICKER_LISTE:  # Schleife die durch jede Aktie geht
        kuerzer = ticker.replace(".DE", "")
        schlusskurse[f"{kuerzer}_MA20"] = schlusskurse[ticker].rolling(window=20).mean()
        # Berechnet für die aktuelle Aktie den 20-Tage-Durchschnittslinien-Kurs und hängt diese als Spalte dran

    saubere_daten = schlusskurse.dropna()
    # Löscht die ersten 19 Zeilen der Tabelle da für diese kein 20-Tage-Durchschnitt berechnet werden da Daten fehlen
    return saubere_daten


def signale_analysieren(daten, TICKER_LISTE):
    df = daten.copy()
    # Macht eine Kopie der geladenen Daten zur Sicherheit

    for ticker in TICKER_LISTE:  # Geht Aktie für Aktie durch
        kuerzer = ticker.replace(".DE", "")
        df[f"{kuerzer}_RSI"] = berechne_rsi(df[ticker])
        # Es ruft die Funktion auf und berechnet den RSI Wert für die aktuelle Aktie
        df[f"{kuerzer}_Signal"] = df.apply(
            lambda row: signale_generieren(row, ticker), axis=1
        )
        # Das schickt jede Zeile der Tabelle durch die Funktion signal_generieren um somit für jeden Tag das Signal zu bestimmen

    df = df.dropna()
    # Löscht die ersten 14 Tage da diese durch die RSI Berechnung wieder leer waren
    return df


def main():
    rohdaten = marktdaten_laden(TICKER_LISTE, ZEITRAUM, INTERVALL)
    # Daten werden geladen hier

    fertige_daten = signale_analysieren(rohdaten, TICKER_LISTE)
    # Nimmt die rohdaten und berechnet RSI Werte und Signale

    ki_report = ki_analyse(fertige_daten, TICKER_LISTE)

    # Bilder generieren
    erstelle_diagramme(fertige_daten, TICKER_LISTE)

    # HTML Dashboard inkl. Bildern zusammenbauen
    dashboard_erstellen(ki_report, TICKER_LISTE)


if __name__ == "__main__":
    main()
