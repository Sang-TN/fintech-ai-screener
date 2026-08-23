import yfinance as yf

import pandas as pd

ticker_liste = ["SAP.DE", "DBK.DE", "AAPL", "NVDA"]

daten = yf.download(ticker_liste, period="1y", interval="1d")

nur_schlusskurse = daten["Close"].copy()

nur_schlusskurse["AAPL_MA20"] = nur_schlusskurse["AAPL"].rolling(window=20).mean()
nur_schlusskurse["DBK_MA20"] = nur_schlusskurse["DBK.DE"].rolling(window=20).mean()
nur_schlusskurse["NVDA_MA20"] = nur_schlusskurse["NVDA"].rolling(window=20).mean()
nur_schlusskurse["SAP_MA20"] = nur_schlusskurse["SAP.DE"].rolling(window=20).mean()

saubere_daten = nur_schlusskurse.dropna()
nur_schlusskurse.to_csv("ai_ready_data.csv")
print(saubere_daten.tail(5))
