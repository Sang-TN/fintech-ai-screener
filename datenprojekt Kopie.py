import yfinance as yf
import pandas as pd
import os
import ollama
import json
import re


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

AUSGABE_DIR = "pipeline_output"
os.makedirs(AUSGABE_DIR, exist_ok=True)


def lade_marktdaten(ticker_liste, zeitraum, intervall):
    print("\n[1/3] Lade Marktdaten von Yahoo Finance...")

    rohdaten = yf.download(
        ticker_liste, period=zeitraum, interval=intervall, auto_adjust=True
    )
    schlusskurse = rohdaten["Close"].copy()

    # MA20 für jeden Ticker berechnen
    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        schlusskurse[f"{kurzer}_MA20"] = schlusskurse[ticker].rolling(window=20).mean()

    saubere_daten = schlusskurse.dropna()
    saubere_daten.to_csv(f"{AUSGABE_DIR}/ai_ready_data.csv")

    print(f"  → {len(saubere_daten)} Handelstage geladen.")
    print(saubere_daten.tail(3))
    return saubere_daten


def generiere_signal(kurs, ma20):
    """
    Einfache Entscheidungslogik auf Basis MA20:
      BUY  → Kurs liegt unter dem MA20  (Kurs günstig relativ zum Trend)
      SELL → Kurs liegt über  dem MA20  (Kurs teuer  relativ zum Trend)
      HOLD → Kurs liegt auf  dem MA20
    """
    if kurs < ma20:
        return "BUY"
    elif kurs > ma20:
        return "SELL"
    else:
        return "HOLD"


def analysiere_signale(daten, ticker_liste):
    print("\n[2/3] Berechne Handelssignale (MA20-Logik)...")
    letzter_tag = daten.iloc[-1]

    ergebnisse = []
    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        kurs = letzter_tag[ticker]
        ma20 = letzter_tag[f"{kurzer}_MA20"]
        signal = generiere_signal(kurs, ma20)

        ergebnisse.append(
            {
                "Ticker": ticker,
                "Name": TICKER_NAMEN[ticker],
                "Kurs": round(kurs, 2),
                "MA20": round(ma20, 2),
                "Signal": signal,
            }
        )

        print(
            f"  {TICKER_NAMEN[ticker]:20s} | Kurs: {kurs:8.2f} | MA20: {ma20:8.2f} | Signal: {signal}"
        )

    return pd.DataFrame(ergebnisse)


def ki_risikobewertung(name, kurs, ma20, signal):
    """
    Sendet Marktdaten an lokales Gemma-Modell.
    Gibt strukturierte Risikobewertung zurück: LOW / MEDIUM / HIGH
    """

    prompt = f"""Du bist ein Finanzanalyst. Bewerte das Risiko für folgende Aktie.

Aktie: {name}
Kurs:  {kurs:.2f}
MA20:  {ma20:.2f}
Signal: {signal}

Antworte nur in diesem JSON-Format:
{{"risiko": "LOW" oder "MEDIUM" oder "HIGH", "begruendung": "Ein Satz"}}"""

    try:
        antwort = ollama.chat(
            model=KI_MODELL, messages=[{"role": "user", "content": prompt}]
        )
        text = antwort["message"]["content"].strip()

        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"risiko": "MEDIUM", "begruendung": text[:120]}

    except Exception as e:
        return {"risiko": "N/A", "begruendung": f"Fehler: {e}"}


def ki_analyse_alle(signal_df):
    print("\n[3/3] KI-Risikobewertung (lokal, kein Cloud)...")

    risiko_liste = []
    for _, zeile in signal_df.iterrows():
        ki = ki_risikobewertung(
            zeile["Name"], zeile["Kurs"], zeile["MA20"], zeile["Signal"]
        )
        risiko_liste.append(ki.get("risiko", "N/A"))
        print(f"  {zeile['Name']:20s} | Risiko: {ki.get('risiko', 'N/A')}")

    signal_df["KI_Risiko"] = risiko_liste
    signal_df.to_csv(f"{AUSGABE_DIR}/ki_report.csv", index=False)
    return signal_df


def main():
    print("=" * 50)
    print("  FinTech Data Pipeline  – v1.0")
    print("=" * 50)

    daten = lade_marktdaten(TICKER_LISTE, ZEITRAUM, INTERVALL)
    signal_df = analysiere_signale(daten, TICKER_LISTE)
    ki_analyse_alle(signal_df)

    print("\n" + "=" * 50)
    print("  Fertig. Ausgaben in: ./pipeline_output/")
    print("  - ai_ready_data.csv")
    print("  - ki_report.csv")
    print("=" * 50)


if __name__ == "__main__":
    main()
