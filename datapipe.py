import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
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


def lade_marktdaten(ticker_liste: list, zeitraum: str, intervall: str) -> pd.DataFrame:
    """Lädt Schlusskurse via yfinance und berechnet MA20 für alle Ticker."""
    print("\n[1/4] Lade Marktdaten von Yahoo Finance...")
    rohdaten = yf.download(
        ticker_liste, period=zeitraum, interval=intervall, auto_adjust=True
    )
    schlusskurse = rohdaten["Close"].copy()

    # MA20 für jeden Ticker berechnen
    for ticker in ticker_liste:
        kurzer_name = ticker.replace(".DE", "")
        schlusskurse[f"{kurzer_name}_MA20"] = (
            schlusskurse[ticker].rolling(window=20).mean()
        )

    saubere_daten = schlusskurse.dropna()
    saubere_daten.to_csv(f"{AUSGABE_DIR}/ai_ready_data.csv")
    print(f"  → {len(saubere_daten)} Handelstage geladen, CSV gespeichert.")
    return saubere_daten


def berechne_rsi(series: pd.Series, periode: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI) – Momentum-Indikator.
    RSI < 30  → überverkauft (Kaufsignal)
    RSI > 70  → überkauft   (Verkaufssignal)
    """
    delta = series.diff()
    gewinn = delta.clip(lower=0)
    verlust = (-delta).clip(lower=0)

    avg_gewinn = gewinn.rolling(window=periode).mean()
    avg_verlust = verlust.rolling(window=periode).mean()

    rs = avg_gewinn / avg_verlust.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return rsi


def generiere_signal(row: pd.Series, ticker: str) -> str:
    """
    Kombinierte Entscheidungslogik aus zwei unabhängigen Indikatoren:
      BUY  → Kurs UNTER MA20  UND RSI unter 35  (überverkauft + Trend schwach)
      SELL → Kurs ÜBER  MA20  UND RSI über  65  (überkauft   + Trend stark)
      HOLD → alle anderen Fälle
    """
    kurzer = ticker.replace(".DE", "")
    kurs = row[ticker]
    ma20 = row[f"{kurzer}_MA20"]
    rsi = row[f"{kurzer}_RSI"]

    if kurs < ma20 and rsi < 35:
        return "BUY"
    elif kurs > ma20 and rsi > 65:
        return "SELL"
    else:
        return "HOLD"


def analysiere_signale(daten: pd.DataFrame, ticker_liste: list) -> pd.DataFrame:
    """Fügt RSI und Handelssignale für alle Ticker hinzu."""
    print("\n[2/4] Berechne RSI und Handelssignale...")
    df = daten.copy()

    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        df[f"{kurzer}_RSI"] = berechne_rsi(df[ticker])
        df[f"{kurzer}_Signal"] = df.apply(
            lambda row: generiere_signal(row, ticker), axis=1
        )

    df = df.dropna()

    # Letzten Tag als Zusammenfassung ausgeben
    letzter_tag = df.iloc[-1]
    print(f"\n  Signale für {df.index[-1].strftime('%d.%m.%Y')}:")
    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        signal = letzter_tag[f"{kurzer}_Signal"]
        kurs = letzter_tag[ticker]
        rsi_val = letzter_tag[f"{kurzer}_RSI"]
        print(
            f"  {TICKER_NAMEN[ticker]:20s} | Kurs: {kurs:8.2f} | RSI: {rsi_val:5.1f} | Signal: {signal}"
        )

    return df


def ki_risikobewertung(
    ticker: str, kurs: float, ma20: float, rsi: float, signal: str
) -> dict:
    """
    Sendet strukturierten Prompt an lokales Gemma-Modell.
    Die KI gibt eine Risikobewertung zurück (LOW / MEDIUM / HIGH),
    die direkt in den CSV-Report einfließt – kein reiner Kommentar.
    """

    prompt = f"""Du bist ein quantitativer Finanzanalyst. Bewerte das Risiko für folgende Aktie.

Aktie: {TICKER_NAMEN.get(ticker, ticker)}
Aktueller Kurs: {kurs:.2f}
MA20 (20-Tage-Durchschnitt): {ma20:.2f}
RSI (14 Tage): {rsi:.1f}
Algorithmisches Signal: {signal}

Antworte NUR in diesem JSON-Format, ohne weitere Erklärung:
{{"risiko": "LOW" oder "MEDIUM" oder "HIGH", "begruendung": "Ein Satz Begründung"}}"""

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
        return {"risiko": "N/A", "begruendung": f"KI-Fehler: {e}"}


def ki_analyse_alle(df: pd.DataFrame, ticker_liste: list) -> pd.DataFrame:
    """Führt KI-Risikobewertung für alle Ticker durch und ergänzt DataFrame."""
    print("\n[3/4] KI-Risikobewertung läuft (lokal, datenschutzkonform)...")
    letzter_tag = df.iloc[-1]
    ergebnisse = []

    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        kurs = letzter_tag[ticker]
        ma20 = letzter_tag[f"{kurzer}_MA20"]
        rsi_val = letzter_tag[f"{kurzer}_RSI"]
        signal = letzter_tag[f"{kurzer}_Signal"]

        ki_out = ki_risikobewertung(ticker, kurs, ma20, rsi_val, signal)
        ergebnisse.append(
            {
                "Ticker": ticker,
                "Name": TICKER_NAMEN[ticker],
                "Kurs": round(kurs, 2),
                "MA20": round(ma20, 2),
                "RSI": round(rsi_val, 1),
                "Signal": signal,
                "KI_Risiko": ki_out.get("risiko", "N/A"),
                "KI_Begruendung": ki_out.get("begruendung", ""),
            }
        )

        print(f"  {TICKER_NAMEN[ticker]:20s} | Risiko: {ki_out.get('risiko', 'N/A')}")

    # Als CSV speichern
    report_df = pd.DataFrame(ergebnisse)
    report_df.to_csv(f"{AUSGABE_DIR}/ki_report.csv", index=False)
    return report_df


def erstelle_diagramme(df: pd.DataFrame, ticker_liste: list):
    """Erstellt Kurs + MA20 + RSI Diagramme für alle Ticker als PNG."""
    print("\n[4/4] Erstelle Diagramme...")

    for ticker in ticker_liste:
        kurzer = ticker.replace(".DE", "")
        name = TICKER_NAMEN[ticker]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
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

        # BUY/SELL Marker
        buy_tage = df[df[f"{kurzer}_Signal"] == "BUY"]
        sell_tage = df[df[f"{kurzer}_Signal"] == "SELL"]
        ax1.scatter(
            buy_tage.index,
            buy_tage[ticker],
            marker="^",
            color="green",
            s=60,
            zorder=5,
            label="BUY-Signal",
        )
        ax1.scatter(
            sell_tage.index,
            sell_tage[ticker],
            marker="v",
            color="red",
            s=60,
            zorder=5,
            label="SELL-Signal",
        )

        ax1.set_ylabel("Kurs (USD/EUR)")
        ax1.legend(loc="upper left", fontsize=8)
        ax1.grid(alpha=0.3)

        # RSI
        ax2.plot(
            df.index,
            df[f"{kurzer}_RSI"],
            color="purple",
            linewidth=1.2,
            label="RSI (14)",
        )
        ax2.axhline(
            70,
            color="red",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label="Überkauft (70)",
        )
        ax2.axhline(
            30,
            color="green",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label="Überverkauft (30)",
        )
        ax2.fill_between(
            df.index,
            df[f"{kurzer}_RSI"],
            70,
            where=df[f"{kurzer}_RSI"] > 70,
            alpha=0.15,
            color="red",
        )
        ax2.fill_between(
            df.index,
            df[f"{kurzer}_RSI"],
            30,
            where=df[f"{kurzer}_RSI"] < 30,
            alpha=0.15,
            color="green",
        )
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI")
        ax2.legend(loc="upper left", fontsize=7)
        ax2.grid(alpha=0.3)

        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.xticks(rotation=30)

        plt.tight_layout()
        pfad = f"{AUSGABE_DIR}/{kurzer}_analyse.png"
        plt.savefig(pfad, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  → {pfad} gespeichert")


def schreibe_textreport(report_df: pd.DataFrame):
    """Schreibt einen lesbaren Abschlussbericht als .txt Datei."""
    zeitstempel = datetime.now().strftime("%d.%m.%Y %H:%M")
    pfad = f"{AUSGABE_DIR}/abschlussbericht.txt"

    with open(pfad, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  FINTECH PIPELINE – ABSCHLUSSBERICHT\n")
        f.write(f"  Erstellt: {zeitstempel}\n")
        f.write("=" * 60 + "\n\n")

        for _, zeile in report_df.iterrows():
            f.write(f"  {zeile['Name']} ({zeile['Ticker']})\n")
            f.write(f"  {'─' * 40}\n")
            f.write(f"  Kurs:         {zeile['Kurs']:>10.2f}\n")
            f.write(f"  MA20:         {zeile['MA20']:>10.2f}\n")
            f.write(f"  RSI:          {zeile['RSI']:>10.1f}\n")
            f.write(f"  Signal:       {zeile['Signal']:>10}\n")
            f.write(f"  KI-Risiko:    {zeile['KI_Risiko']:>10}\n")
            f.write(f"  KI-Analyse:   {zeile['KI_Begruendung']}\n\n")

        f.write("=" * 60 + "\n")
        f.write("  Ausgaben: pipeline_output/\n")
        f.write("  - ai_ready_data.csv   (Rohdaten + MA20)\n")
        f.write("  - ki_report.csv       (Signale + KI-Risiko)\n")
        f.write("  - abschlussbericht.txt\n")
        f.write("  - *_analyse.png       (Diagramme je Ticker)\n")

    print(f"  → {pfad} gespeichert")


def main():
    print("=" * 50)
    print("  FinTech Data Pipeline gestartet")
    print("=" * 50)

    daten = lade_marktdaten(TICKER_LISTE, ZEITRAUM, INTERVALL)

    daten = analysiere_signale(daten, TICKER_LISTE)

    report_df = ki_analyse_alle(daten, TICKER_LISTE)

    erstelle_diagramme(daten, TICKER_LISTE)
    schreibe_textreport(report_df)

    print("\n" + "=" * 50)
    print("  Pipeline abgeschlossen.")
    print(f"  Alle Dateien in: ./{AUSGABE_DIR}/")
    print("=" * 50)


if __name__ == "__main__":
    main()
