---
name: backtest-leakage-guard
description: Finds look-ahead bias and data leakage in a trading backtest or market-prediction model before its results are trusted - features built from future rows (negative shift, centred rolling windows, back-fill, whole-series z-scores), shuffled train/test splits on time series, scalers fitted on the whole dataset, a test period that starts before the label horizon has passed, features published after the decision time, and results too good to be real. Use when building or reviewing a backtest, a stock or crypto forecasting model, or when a model's accuracy or Sharpe looks surprisingly high.
metadata:
  short-description: Look-ahead and leakage checks for backtests
---

# Backtest leakage guard

Most backtests that look brilliant are leaking the future into the past. This skill checks
the four places that happens, with code, not judgement. Standard library only.

## Run

```
python scripts/leakage_guard.py code   <project-or-file> [--include-tests]
python scripts/leakage_guard.py split  --train-end 2024-06-30 --test-start 2024-07-08 --horizon 5 [--unit trading-days|days|rows]
python scripts/leakage_guard.py data   features.csv --decision trade_date --available published_at
python scripts/leakage_guard.py sanity --sharpe 3.4 --accuracy 0.71 --annual-return 1.8 --trades 25
```

Add `--json out.json` before the command to save results. Exit codes: 0 no FAIL, 1 a FAIL, 2 usage error.

| id | Status | Means |
|---|---|---|
| future-shift | FAIL | a column other than the label is built with `shift(-n)` |
| rolling-centered | FAIL | `rolling(..., center=True)` |
| backfill | FAIL | `bfill`, `backfill`, `fillna(method="bfill")` |
| shuffled-split | FAIL / WARN | `train_test_split` without `shuffle=False`; `KFold(shuffle=True)` |
| fit-on-full-data | WARN | a scaler, encoder, PCA or imputer fitted on `X`/`df` instead of the training rows |
| whole-series-stats | WARN | `(x - x.mean()) / x.std()` over the full series |
| future-diff, sort-after-split | WARN | `diff(-n)`, `pct_change(-n)`; `sample(frac=1)` |
| split-overlap, split-embargo | FAIL | test starts before training ends, or sooner than the label horizon after it |
| feature-after-decision | FAIL | a row's feature was published after the decision it feeds |
| dates-not-read | WARN, FAIL if every row | rows whose dates are blank or not ISO, so they were not compared |
| sharpe, direction-accuracy, annual-return, trade-count | WARN | Sharpe > 3, daily direction accuracy > 65 %, return > 100 %/yr, < 30 trades |

- **Labels may look forward.** Columns named like `target`, `label`, `y`, `y_next`, `future_*`, `fwd_*` are skipped by `future-shift`.
- **Skipped by default:** library folders (`site-packages`, `deps`, `.venv`, `node_modules`), tests, docstrings and comments.

## How to use the result

1. Run `code` on the project and `split` with the real split dates and the label horizon (5 for a 5-day return).
   `--horizon` counts trading days, Monday to Friday; add the exchange's holidays yourself. Use `--unit days` for crypto.
2. For fundamentals, news or anything with a publish date, run `data`: the date a value became public must be on or before the trade date. Restated data is a leak too.
3. If `sanity` warns, assume leakage until each FAIL above is fixed and the number is re-measured.
4. The scan reads code patterns. It cannot see leakage that happens inside a data vendor's file or in a SQL query. Say so when reporting a clean result.

## Measured

- **Unit tests** (`tests/`, 17): every planted leak found, the label shift not flagged, a clean pipeline gives no findings, notebooks scanned, calls wrapped over lines, libraries/tests/docstrings skipped, split, data and sanity checks, exit codes.
- **Real project:** a stock-volatility thesis project (about 230 Python files and notebooks outside tests and libraries): 1 FAIL, which is the leak the project plants on purpose to show its effect; no false alarms. The first version raised 225 findings, mostly from a bundled pandas copy and tests, which is why those are now skipped.
- **Lift** (`evals/quiet-leaks`, 2026-12-25): measured with `skill-eval` on Linux, haiku, 6 runs per arm: no difference (6 of 6 both ways), but faster with the skill (median 27 s against 63 s).
