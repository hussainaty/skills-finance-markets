#!/usr/bin/env python3
"""Does a forecast beat a simple guess? Scores saved forecasts; it never trains anything.

  forecast_check.py --history prices.csv --forecasts model.csv [--season 5] [--tried 1] [--alpha 0.05]

history:   date,value              every period in order (the real series, also before the first forecast)
forecasts: origin,target,forecast  origin = last date the model had seen; optional lower,upper with --level 95
Baselines use only rows up to the origin: last value, drift, mean, and same season (with --season).
Exit codes: 0 every horizon beats the best baseline and it is unlikely to be luck; 1 otherwise; 2 usage error.
Standard library only. Not investment advice.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def number(text, where: str) -> float:
    try:
        v = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {text!r} is not a number") from None
    if not math.isfinite(v):
        raise ValueError(f"{where}: {text!r} is not an ordinary number")
    return v


def rows(path: Path, need: tuple[str, ...]):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        missing = [c for c in need if c not in (r.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing column {', '.join(missing)}")
        return list(r)


def t_tail(t: float, df: int) -> float:
    """P(T > t) for Student's t, by Simpson's rule on the angle form."""
    if df < 1:
        return 1.0
    a, b, n = math.atan(t / math.sqrt(df)), math.pi / 2, 2000
    f = lambda x: max(math.cos(x), 0.0) ** (df - 1)
    h = (b - a) / n
    s = f(a) + f(b) + sum((4 if i % 2 else 2) * f(a + i * h) for i in range(1, n))
    return min(max(s * h / 3 * math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi), 0.0), 1.0)


def better_by_luck(model: list[float], base: list[float], h: int) -> float:
    """One-sided Diebold-Mariano p-value with the Harvey-Leybourne-Newbold small-sample correction.

    Errors of forecasts h steps ahead overlap, so h-1 autocovariances are counted (Bartlett weights if needed).
    """
    d = [b - m for m, b in zip(model, base)]
    n = len(d)
    if n < 3 or h >= n:
        return 1.0
    mean = sum(d) / n
    cov = [sum((d[i] - mean) * (d[i - k] - mean) for i in range(k, n)) / n for k in range(h)]
    var = cov[0] + 2 * sum(cov[1:])
    if var <= 0:
        var = cov[0] + 2 * sum((1 - k / h) * cov[k] for k in range(1, h))
    if var <= 1e-18 * max(1.0, mean * mean):
        return 0.0 if mean > 0 else 1.0
    fix = max((n + 1 - 2 * h + h * (h - 1) / n) / n, 0)
    return t_tail(mean / math.sqrt(var / n) * math.sqrt(fix), n - 1)


def baselines(y: list[float], o: int, h: int, season: int | None) -> dict[str, float]:
    out = {"last value": y[o], "mean": sum(y[:o + 1]) / (o + 1)}
    if o:
        out["drift"] = y[o] + h * (y[o] - y[0]) / o
    if season:
        i = o + h - season * math.ceil(h / season)
        if i >= 0:
            out["same season"] = y[i]
    return out


def evaluate(history, forecasts, season=None, tried=1, alpha=0.05, level=None):
    pos = {}
    for i, r in enumerate(history):
        if r["date"] in pos:
            raise ValueError(f"history: {r['date']} appears twice")
        pos[r["date"]] = i
    y = [number(r["value"], f"history {r['date']}") for r in history]
    by_h, seen = defaultdict(list), set()
    for r in forecasts:
        o, t = r["origin"], r["target"]
        if o not in pos or t not in pos:
            raise ValueError(f"forecast {o} -> {t}: a date is not in the history")
        h = pos[t] - pos[o]
        if h < 1:
            raise ValueError(f"forecast {o} -> {t}: the target must be after the origin")
        if (o, t) in seen:
            raise ValueError(f"forecast {o} -> {t} appears twice")
        seen.add((o, t))
        by_h[h].append((pos[o], number(r["forecast"], f"forecast {o} -> {t}"), r))
    if not by_h:
        raise ValueError("no forecasts")
    first = min(o for g in by_h.values() for o, _, _ in g)
    step = season or 1
    past = [abs(y[i] - y[i - step]) for i in range(step, first + 1)]
    scale = sum(past) / len(past) if past else 0
    result = []
    for h, g in sorted(by_h.items()):
        g.sort(key=lambda x: x[0])
        real = [y[o + h] for o, _, _ in g]
        err = [abs(a - f) for a, (_, f, _) in zip(real, g)]
        base = [baselines(y, o, h, season) for o, _, _ in g]
        names = [n for n in ("last value", "drift", "mean", "same season") if all(n in b for b in base)]
        if season and "same season" not in names:
            raise ValueError(f"horizon {h}: the history does not reach back one season of {season} before every origin; add older rows or leave out the first origins")
        berr = {n: [abs(a - b[n]) for a, b in zip(real, base)] for n in names}
        mae = lambda e: sum(e) / len(e)
        best = min(names, key=lambda n: mae(berr[n]))
        # tested against the strongest guess only: a far worse one can be too noisy to say anything
        p = min(better_by_luck(err, berr[best], h) * tried, 1.0)
        moved = [(a - y[o], f - y[o]) for a, (o, f, _) in zip(real, g) if a != y[o]]
        actual_move, model_move = mae([abs(a - y[o]) for a, (o, _, _) in zip(real, g)]), mae([abs(f - y[o]) for o, f, _ in g])
        ups = sum(a > 0 for a, _ in moved)
        row = {"horizon": h, "n": len(g), "mae": mae(err), "mase": mae(err) / scale if scale else None,
               "baselines": {n: mae(e) for n, e in berr.items()}, "best_baseline": best, "p": p,
               "direction": sum(a * f > 0 for a, f in moved) / len(moved) if moved else None,
               "direction_guess": max(ups, len(moved) - ups) / len(moved) if moved else None,
               "copies_last_value": bool(actual_move and model_move < 0.2 * actual_move)}
        wins = row["mae"] < row["baselines"][best]
        row["status"] = "FAIL" if not wins else "PASS" if p < alpha and len(g) >= max(20, 10 * h) else "WARN"
        if level is not None:
            inside = 0
            for a, (_, _, r) in zip(real, g):
                lo, hi = number(r.get("lower"), "lower"), number(r.get("upper"), "upper")
                if lo > hi:
                    raise ValueError(f"forecast {r['origin']} -> {r['target']}: lower is above upper")
                inside += lo <= a <= hi
            row["inside"] = inside / len(g)
            row["inside_off"] = abs(row["inside"] - level / 100) > max(2 * math.sqrt(level / 100 * (1 - level / 100) / len(g)), 0.02)
        result.append(row)
    return result


def show(res, tried, level) -> None:
    for r in res:
        b = r["best_baseline"]
        gain = 100 * (1 - r["mae"] / r["baselines"][b]) if r["baselines"][b] else 0
        word = {"PASS": "beats the simple guess", "WARN": "better, but it may be luck", "FAIL": "does NOT beat the simple guess"}[r["status"]]
        print(f"{r['status']:4} horizon {r['horizon']}: {word}. Model error {r['mae']:.4g}, {b} {r['baselines'][b]:.4g} ({abs(gain):.1f} % {'smaller' if gain > 0 else 'larger'}), p = {r['p']:.3f}, {r['n']} forecasts")
        print("     " + ", ".join(f"{n} {v:.4g}" for n, v in r["baselines"].items()) + (f"; MASE {r['mase']:.2f}" if r["mase"] is not None else ""))
        if r["direction"] is not None:
            print(f"     direction right {r['direction']:.0%}; always saying the usual direction gives {r['direction_guess']:.0%}")
        if r["copies_last_value"]:
            print("WARN the forecasts stay almost at the last known value: a chart will look perfect and still say nothing")
        need = max(20, 10 * r["horizon"])
        if r["n"] < need:
            print(f"WARN fewer than {need} forecasts at this horizon: they overlap or are too few, so no conclusion is safe")
        if level is not None:
            print(f"{'WARN' if r['inside_off'] else 'PASS'} {r['inside']:.0%} of the real values fell inside the {level:g} % range")
    if tried > 1:
        print(f"p was multiplied by {tried} because {tried} versions were tried on this same test period")
    print("Errors only: costs, risk and position size are not tested. Run backtest-leakage-guard on the code too.")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--season", type=int, help="periods in one season: 5 for trading days in a week, 12 for months")
    p.add_argument("--tried", type=int, default=1, help="how many models or settings were compared on this test period")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--level", type=float, help="percent the lower/upper columns claim to cover")
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    try:
        if a.json and a.json.resolve() in (a.history.resolve(), a.forecasts.resolve()):
            raise ValueError("--json would overwrite an input file")
        if (a.season is not None and a.season < 2) or a.tried < 1 or not 0 < a.alpha < 1 or (a.level is not None and not 0 < a.level < 100):
            raise ValueError("--season is 2 or more, --tried 1 or more, --alpha between 0 and 1, --level between 0 and 100")
        res = evaluate(rows(a.history, ("date", "value")), rows(a.forecasts, ("origin", "target", "forecast")), a.season, a.tried, a.alpha, a.level)
    except (ValueError, OSError) as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 2
    show(res, a.tried, a.level)
    if a.json:
        try:
            a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
        except OSError as e:
            print(f"usage error: {e}", file=sys.stderr)
            return 2
    return int(any(r["status"] != "PASS" for r in res))


if __name__ == "__main__":
    sys.exit(main())
