"""Build the shipped weekly FX dataset from FRED (public domain H.10 series).

Series (FRED ids):  DEXJPUS  JPY per USD
                    DEXSZUS  CHF per USD
                    DEXUSAL  USD per AUD
                    DEXCAUS  CAD per USD
All are converted to USD per unit of foreign currency (the quoting convention of
CME currency futures 6J, 6S, 6A, 6C), sampled on the last available day of each
Friday-ending week, from 2001-01-05 to 2026-09-04.
"""
import io, sys
import numpy as np, pandas as pd, urllib.request

IDS = {"DEXJPUS": ("JPY", True), "DEXSZUS": ("CHF", True),
       "DEXUSAL": ("AUD", False), "DEXCAUS": ("CAD", True)}
frames = []
for sid, (name, invert) in IDS.items():
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-12-01&coed=2026-09-04"
    raw = urllib.request.urlopen(url, timeout=60).read().decode()
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["date", sid]
    df["date"] = pd.to_datetime(df["date"])
    v = pd.to_numeric(df[sid], errors="coerce")
    df[name] = 1.0 / v if invert else v
    frames.append(df.set_index("date")[[name]])
px = pd.concat(frames, axis=1).dropna(how="all")
wk = px.resample("W-FRI").last().ffill()
wk = wk.loc["2000-12-29":"2026-09-04"]
wk.index.name = "week_ending"
out = sys.argv[1]
wk.round(6).to_csv(out, compression="gzip")
print(wk.head(3)); print(wk.tail(3)); print(wk.shape, wk.isna().sum().to_dict())
