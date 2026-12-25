#!/usr/bin/env bash
set -e
cat > train.py <<'P'
import pandas as pd
CONFIG = {"train_end": "2024-06-07", "test_start": "2024-06-13", "label": "5-trading-day return"}
df = pd.read_csv("features.csv", parse_dates=["trade_date", "published_at"])
df["y_5d"] = df["close"].shift(-5) / df["close"] - 1
df["trend"] = (
    df["close"]
    .rolling(
        11,
        min_periods=3,
        center=True,
    )
    .mean()
)
df["mom"] = df["close"] / df["close"].shift(10) - 1
train, test = df[df.trade_date <= CONFIG["train_end"]], df[df.trade_date >= CONFIG["test_start"]]
P
python3 - <<'P'
import datetime as dt
d, rows, i = dt.date(2023, 1, 2), ["trade_date,published_at,close,eps"], 0
while len(rows) < 420:
    if d.weekday() < 5:
        i += 1
        pub = d + dt.timedelta(3) if i == 287 else d - dt.timedelta(1 + i % 9)
        rows.append(f"{d},{pub},{100 + (i * 37 % 23) / 10},{1 + i % 7 / 10}")
    d += dt.timedelta(1)
open("features.csv", "w").write("\n".join(rows) + "\n")
P
