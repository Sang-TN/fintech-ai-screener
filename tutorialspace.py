import pandas as pd  # Tabellen
import yfinance as yf  # Börsendaten
import json  # Datenformate
import re  # Für die Textmuster
import ollama  # Die lokale KI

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
    letzter_tag = df.iloc[-1]
    ergebnisse = []

    for ticker in TICKER_LISTE:
        kuerzer = ticker.replace(".DE", "")
        kurs = letzter_tag[ticker]
        ma20 = letzter_tag[f"{kuerzer}_MA20"]
        rsi_val = letzter_tag[f"{kuerzer}_RSI"]
        signal = letzter_tag[f"{kuerzer}_Signal"]

        ki_out = ki_risikobewertung(ticker, kurs, ma20, rsi_val, signal)
        ergebnisse.append(
            {
                "Ticker": ticker,
                "Name": TICKER_NAMEN[ticker],
                "Kurs": round(kurs, 2),
                "MA20": round(ma20, 2),
                "RSI": round(rsi_val, 1),
                "Signal": signal,
                "KI-Risiko": ki_out.get("risiko", "N/A"),
                "KI-Begruendung": ki_out.get("begruendung", ""),
            }
        )

    df_report = pd.DataFrame(ergebnisse)
    df_report.to_csv("ki_Report.csv", index=False)
    return df_report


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

    print(ki_report.to_string(index=False))


if __name__ == "__main__":
    main()
