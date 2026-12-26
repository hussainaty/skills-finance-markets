---
name: forecast-check
description: Tests whether saved forecasts really beat a simple guess - last value, drift, mean and same season last time - with the error at each horizon, a significance test that allows for overlapping forecasts, a correction for how many models were tried, and a warning when a model only copies yesterday's price. Use when judging a stock, sales or demand forecasting model, comparing models, or when a forecast chart looks almost perfect. It scores results and trains nothing.
metadata:
  short-description: Does a forecast beat a simple guess?
---

# Forecast check

A forecast line that hugs the real line proves nothing: repeating yesterday's price does the same. The question is whether the
error is smaller than that of a guess anybody could write down, and by more than luck. Standard library only.

## Run

```
python scripts/forecast_check.py --history prices.csv --forecasts model.csv [--season 12] [--tried 20] [--level 95]
```

- `prices.csv`: `date,value`, every period in order, including the ones before the first forecast.
- `model.csv`: `origin,target,forecast`; `origin` is the last period the model had seen. Add `lower,upper` and `--level 95` to test ranges.
- Exit codes: 0 every horizon passes, 1 otherwise, 2 usage error. `--json out.json` saves the numbers.

| Status | Means |
|---|---|
| PASS | smaller error than every simple guess, p below 0.05 against the best of them, at least 20 forecasts and 10 for each step of the horizon |
| WARN | smaller error, but it may be luck |
| FAIL | some simple guess is as good or better |

## How to use it

1. **Always give `--season`** when the series can have one: 12 monthly, 7 daily, 5 for trading days, 24 hourly. A model can beat the
   last value easily and still lose to "same month last year".
2. **Use forecasts from a rolling origin** (move forward, forecast, repeat), never one long fit. More origins matter more than more models.
3. **Judge each horizon apart.** Forecasts ten days ahead made every day share nine days, so ninety of them are not ninety separate
   tests. The script allows for that; an ordinary paired t-test does not.
4. **Say honestly how many models or settings were tried** on the same test period and pass it as `--tried`.
5. Prices: also read the direction line. Being right as often as "always up" is no skill.
6. Run `backtest-leakage-guard` first on the code. A leaking model passes this test with flying colours.

Report the verdict, the best simple guess and both errors. Do not turn a PASS into advice to trade: costs, risk and changing markets are not tested.

Further reading: Hyndman and others, *Forecasting: Principles and Practice, the Pythonic Way* (free to read at <https://otexts.com/fpppy/>).
The tests are the Diebold-Mariano test with the Harvey-Leybourne-Newbold correction and the MASE of Hyndman and Koehler; the text and code here are our own.

## Measured

- **Unit tests** (`tests/`, 19): Student t table, the test by hand, false-alarm rates with overlapping errors, baselines that never see the future, a copy of
  yesterday, pure noise, a real gain, a seasonal series, few forecasts, many tries, ranges, awkward input.
- **Lift** (`evals/four-models`, 2026-12-26, haiku, 6 runs per arm): **no real difference in the verdicts**: 6 of 6 fully right with the skill, 5 of 6 without;
  about twice as fast with it (median 43 s against 96 s). A first version of this script called a real gain luck; runs without the skill exposed it, and it is fixed.
