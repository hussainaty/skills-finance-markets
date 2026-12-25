#!/usr/bin/env python3
"""Look-ahead and leakage checks for a backtest or a market-prediction model.

  code   <path>                       scan .py and .ipynb files for leakage patterns
  split  --train-end D --test-start D --horizon N [--unit trading-days|days|rows]
  data   <csv> --decision COL --available COL     every feature known before the decision?
  sanity [--sharpe X] [--accuracy X] [--annual-return X] [--trades N]

Exit codes: 0 no FAIL, 1 at least one FAIL, 2 usage error. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "env", "__pycache__", "site-packages", "dist-packages", "deps",
             ".ipynb_checkpoints", ".agent-context", ".tox", "build", "dist", ".mypy_cache", ".pytest_cache"}
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$")
TRANSFORMER = re.compile(r"(scaler|encoder|pca|imputer|selector|vectori[sz]er|normali[sz]er|transformer|"
                         r"StandardScaler|MinMaxScaler|RobustScaler|OneHotEncoder|LabelEncoder|SimpleImputer|"
                         r"SelectKBest|TfidfVectorizer|PolynomialFeatures)\w*\s*(\([^)]*\))?\s*\.\s*(fit|fit_transform)\(", re.I)
LABEL_NAME = re.compile(r"(target|label|^y$|^y_|_y$|future|fwd|forward|next|outcome|ret_ahead)", re.I)
FULL_DATA = re.compile(r"^(x|df|data|dataset|features|feats|frame|prices|all_data|full)$", re.I)

# (id, status, regex, message)
CODE_RULES = [
    ("rolling-centered", "FAIL", re.compile(r"\.rolling\([^)]*center\s*=\s*True"),
     "centred rolling window averages future rows into today"),
    ("backfill", "FAIL", re.compile(r"\.bfill\(|\.backfill\(|method\s*=\s*['\"](?:bfill|backfill)['\"]"),
     "back-fill copies a later value into earlier rows"),
    ("shuffled-split", "WARN", re.compile(r"\b(?:KFold|ShuffleSplit|StratifiedKFold)\([^)]*shuffle\s*=\s*True"),
     "shuffled folds mix future rows into training; use TimeSeriesSplit or a walk-forward split"),
    ("future-diff", "WARN", re.compile(r"\.(?:diff|pct_change)\(\s*(?:periods\s*=\s*)?-\d"),
     "negative diff/pct_change looks forward; fine only for the label"),
    ("whole-series-stats", "WARN",
     re.compile(r"\(\s*(\w+)(?:\[[^\]]+\])?\s*-\s*\1(?:\[[^\]]+\])?\.mean\(\)\s*\)\s*/\s*\1(?:\[[^\]]+\])?\.std\(\)"),
     "z-score with whole-series mean/std uses future data; use an expanding or rolling window"),
    ("sort-after-split", "WARN", re.compile(r"\.sample\(\s*frac\s*=\s*1"),
     "rows shuffled; the time order is lost before splitting"),
]


def iter_code(root: Path, include_tests: bool = False):
    files = [root] if root.is_file() else [
        p for p in root.rglob("*") if p.suffix in {".py", ".ipynb"}
        and not (set(p.relative_to(root).parts[:-1]) & SKIP_DIRS)
        and (include_tests or not TEST_PATH.search(p.relative_to(root).as_posix()))]
    for p in sorted(files):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if p.suffix == ".ipynb":
            try:
                nb = json.loads(text)
            except ValueError:
                continue
            for ci, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code":
                    src = cell.get("source", "")
                    src = "".join(src) if isinstance(src, list) else src
                    for li, line in enumerate(src.splitlines(), 1):
                        yield p, f"cell {ci + 1} line {li}", line
        else:
            in_doc = None
            for li, line in enumerate(text.splitlines(), 1):
                s = line.strip()
                if in_doc:                                   # inside a docstring: prose, not code
                    if in_doc in s:
                        in_doc = None
                    continue
                for q in ('"""', "'''"):
                    if s.startswith(q) or re.match(r"^[rbuRBU]{0,2}" + q, s) or re.search(r"=\s*[rbuRBU]{0,2}" + q, s):
                        if s.count(q) == 1:
                            in_doc = q
                        break
                if in_doc or s.startswith(('"""', "'''", ">>>", "...")):
                    continue
                yield p, f"line {li}", line


COMMENT = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|#.*""")
STRINGS = re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""")


def statements(lines, max_lines: int = 60):
    """Yield (path, where, first_line, joined, extra_lines): joined adds the lines that close the brackets opened on the first one."""
    lines = [(p, w, COMMENT.sub(lambda m: m.group(1) or "", t)) for p, w, t in lines]
    depths = [STRINGS.sub("", t) for _, _, t in lines]
    for i, (path, where, first) in enumerate(lines):
        depth, parts, j = 0, [first.rstrip()], i
        while True:
            for ch in depths[j]:
                depth = depth + 1 if ch in "([{" else max(0, depth - 1) if ch in ")]}" else depth
            j += 1
            cell = where.rpartition("line")[0]
            if not depth or j == len(lines) or j - i >= max_lines or lines[j][0] != path or lines[j][1].rpartition("line")[0] != cell:
                break
            parts.append(lines[j][2].strip())
        yield path, where, parts[0], " ".join(parts), len(parts) - 1


SHIFT = re.compile(r"\.shift\(\s*(?:periods\s*=\s*)?-\s*\d")


def shift_owner(code: str, masked: str, at: int):
    """(name, position, is_dict_key) of what the value at `at` is stored in: the nearest dict key, keyword or assignment around it."""
    level = crossed = 0
    blocked, outer = False, None                      # blocked: behind a comma, so names in this bracket belong to a neighbour
    found = None
    for i in range(at - 1, -1, -1):
        ch = masked[i]
        if ch in ")]}":
            level += 1
        elif ch in "([{":
            if level:
                level -= 1
            else:
                crossed, blocked, outer = crossed + 1, False, None
        elif level:
            continue
        elif ch == ",":
            blocked = True
        elif ch == ":" and not blocked:
            m = re.search(r"['\"]([^'\"]+)['\"]\s*$", code[:i])
            if m:
                found = (m.group(1), m.start(), True); break
        elif ch == "=" and masked[i + 1:i + 2] != "=" and masked[i - 1:i] not in ("=", "!", "<", ">"):
            m = re.search(r"(?:['\"]([^'\"]+)['\"]\s*\]|\b(\w+))\s*[-+*/|&]?$", code[:i])
            if m and not blocked:
                found = (m.group(1) or m.group(2), m.start(), False); break
            outer = outer or (m and (m.group(1) or m.group(2), m.start(), False))       # a, b = x, y.shift(-1)
    found = found or outer
    if found and crossed:                             # inside a call: .rename("target") names the column
        end, level = at, 0
        while end < len(masked) and not (level == 0 and masked[end] in ",)]}"):
            level += (masked[end] in "([{") - (masked[end] in ")]}")
            end += 1
        m = re.search(r"\.rename\(\s*['\"]([^'\"]+)", code[at:end])
        found = (m.group(1), *found[1:]) if m else found
    return found


ASSIGNS = re.compile(r"\s*(?:\w+\s*\[\s*['\"]([^'\"]+)['\"]\s*\]|(\w+))\s*(?::[^=]+)?=(?!=)")


def scan_code(root: Path, include_tests: bool = False) -> list[dict]:
    out: list[dict] = []
    split_seen: dict[Path, bool] = {}
    base = root if root.is_dir() else root.parent
    label_lines = 0                                  # lines left inside a `targets = {...}` or `y = pd.DataFrame(...)`
    for path, where, first, code, extra in statements(iter_code(root, include_tests)):
        a = ASSIGNS.match(first)
        in_label = label_lines > 0 or bool(a and LABEL_NAME.search(a.group(1) or a.group(2)))
        label_lines = max(label_lines - 1, extra if in_label else 0)
        if not first.strip():
            continue
        here = len(first)                            # a hit that starts on a later line is reported on that line
        rel = path.relative_to(base).as_posix()

        def add(status, cid, msg):
            out.append({"status": status, "id": cid, "where": f"{rel} {where}", "message": msg, "code": code.strip()[:160]})

        def starts_here(m):
            return bool(m) and m.start() < here

        for cid, status, rx, msg in CODE_RULES:
            if starts_here(rx.search(code)):
                add(status, cid, msg)
        # negative shift: label is fine, a feature is leakage
        masked = STRINGS.sub(lambda m: m.group(0)[0] + "x" * (len(m.group(0)) - 2) + m.group(0)[-1], code)
        owners = {shift_owner(code, masked, m.start()) for m in SHIFT.finditer(masked)}
        for name, pos, is_key in sorted(o for o in owners if o and o[1] < here):
            if LABEL_NAME.search(name) or is_key and in_label:       # targets = {"1d": ...}: every column is a label
                continue
            add("FAIL", "future-shift", f"'{name}' is built with shift(-n), so it holds a future value; "
                                        "only the label may look forward")
        # train_test_split shuffles by default
        if starts_here(re.search(r"\btrain_test_split\(", code)):
            split_seen[path] = True
            if not re.search(r"shuffle\s*=\s*False", code):
                add("FAIL", "shuffled-split", "train_test_split shuffles by default; pass shuffle=False for time series")
        # scaler / encoder / selector fitted on full data
        m = TRANSFORMER.search(code)
        arg = re.search(r"\.(?:fit_transform|fit)\(\s*(\w+)", code[m.start():]) if starts_here(m) else None
        if arg and FULL_DATA.match(arg.group(1)):
            add("WARN", "fit-on-full-data", f"a scaler/encoder is fitted on {arg.group(1)} (the whole dataset); "
                                            "fit it on the training rows only")
    return out


def parse_day(text: str) -> date:
    return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).date() if "T" in text else date.fromisoformat(text.strip()[:10])


def check_split(train_end: str, test_start: str, horizon: int, unit: str = "trading-days", train_start: str | None = None) -> list[dict]:
    out = []
    if unit == "rows":
        gap = int(test_start) - int(train_end) - 1
    else:
        first, last = parse_day(train_end), parse_day(test_start)
        gap = (last - first).days - 1
        if unit == "trading-days" and gap > 0:                       # Monday to Friday; exchange holidays are not known here
            gap = sum((first + timedelta(d)).weekday() < 5 for d in range(1, gap + 1))
    note = " (holidays not counted: add one day for each)" if unit == "trading-days" else ""
    if gap < 0:
        out.append({"status": "FAIL", "id": "split-overlap", "where": "split",
                    "message": f"test starts {-gap} {unit} before training ends"})
    elif gap < horizon:
        out.append({"status": "FAIL", "id": "split-embargo", "where": "split",
                    "message": f"gap {gap} {unit} < label horizon {horizon}: the last training labels see test-period prices; "
                               f"leave at least {horizon} {unit} between train end and test start"})
    else:
        out.append({"status": "PASS", "id": "split-embargo", "where": "split", "message": f"gap {gap} {unit} >= horizon {horizon}{note}"})
    return out


def check_data(csv_path: Path, decision: str, available: str, limit: int = 20) -> list[dict]:
    out, bad, total, unread = [], 0, 0, []
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in (decision, available) if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"columns not found: {', '.join(missing)}")
        for i, row in enumerate(reader, 2):
            total += 1
            try:
                d, a = (row[decision] or "").strip(), (row[available] or "").strip()
                late = (datetime.fromisoformat(a) > datetime.fromisoformat(d))
            except (ValueError, TypeError):                  # blank, not ISO, or only one of the two has a time zone
                unread.append(i)
                continue
            if late:
                bad += 1
                if bad <= limit:
                    out.append({"status": "FAIL", "id": "feature-after-decision", "where": f"{csv_path.name} row {i}",
                                "message": f"{available}={a} is after {decision}={d}"})
    compared = total - len(unread)
    if unread:
        out.append({"status": "WARN" if compared else "FAIL", "id": "dates-not-read", "where": f"{csv_path.name} row {unread[0]}",
                    "message": f"{len(unread)} of {total} rows were NOT compared: blank or not YYYY-MM-DD[THH:MM] dates"})
    if not total:
        out.append({"status": "FAIL", "id": "dates-not-read", "where": csv_path.name, "message": "no rows to compare"})
    if compared and not bad:
        out.append({"status": "PASS", "id": "feature-after-decision", "where": csv_path.name,
                    "message": f"{compared} of {total} rows compared: features known by the decision time"})
    elif bad > limit:
        out.append({"status": "FAIL", "id": "feature-after-decision", "where": csv_path.name, "message": f"{bad} rows in total"})
    return out


def check_sanity(sharpe=None, accuracy=None, annual_return=None, trades=None) -> list[dict]:
    out = []

    def add(status, cid, msg):
        out.append({"status": status, "id": cid, "where": "metrics", "message": msg})

    if sharpe is not None:
        add("WARN" if sharpe > 3 else "PASS", "sharpe", f"Sharpe {sharpe:g}" + (" is above 3: real strategies rarely hold this after costs; look for leakage first" if sharpe > 3 else ""))
    if accuracy is not None:
        add("WARN" if accuracy > 0.65 else "PASS", "direction-accuracy", f"direction accuracy {accuracy:.0%}" + (" is far above the 50-55 % typical for daily moves" if accuracy > 0.65 else ""))
    if annual_return is not None:
        add("WARN" if annual_return > 1.0 else "PASS", "annual-return", f"annual return {annual_return:.0%}" + (" is above 100 %" if annual_return > 1.0 else ""))
    if trades is not None:
        add("WARN" if trades < 30 else "PASS", "trade-count", f"{trades} trades" + (": too few to tell skill from luck" if trades < 30 else ""))
    return out


def report(results: list[dict], json_path: Path | None) -> int:
    order = {"FAIL": 0, "WARN": 1, "PASS": 2}
    for r in sorted(results, key=lambda r: order[r["status"]]):
        print(f"{r['status']:<5} {r['id']:<23} {r['where']}: {r['message']}")
        if r.get("code"):
            print(f"      {r['code']}")
    n = {s: sum(r["status"] == s for r in results) for s in order}
    print(f"FAIL {n['FAIL']}  WARN {n['WARN']}  PASS {n['PASS']}")
    if json_path:
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if n["FAIL"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("code"); c.add_argument("path", type=Path)
    c.add_argument("--include-tests", action="store_true", help="also scan tests/ and test_*.py")
    s = sub.add_parser("split")
    s.add_argument("--train-end", required=True); s.add_argument("--test-start", required=True)
    s.add_argument("--horizon", type=int, required=True); s.add_argument("--unit", choices=["trading-days", "days", "rows"], default="trading-days",
                   help="what --horizon counts: trading days (Mon-Fri, default), calendar days (24/7 markets) or row numbers")
    d = sub.add_parser("data"); d.add_argument("csv", type=Path)
    d.add_argument("--decision", required=True); d.add_argument("--available", required=True)
    m = sub.add_parser("sanity")
    m.add_argument("--sharpe", type=float); m.add_argument("--accuracy", type=float)
    m.add_argument("--annual-return", type=float); m.add_argument("--trades", type=int)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "code":
            if not a.path.exists():
                raise ValueError(f"{a.path} not found")
            res = scan_code(a.path, a.include_tests)
            if not res:
                res = [{"status": "PASS", "id": "code", "where": str(a.path), "message": "no leakage patterns found"}]
        elif a.cmd == "split":
            res = check_split(a.train_end, a.test_start, a.horizon, a.unit)
        elif a.cmd == "data":
            res = check_data(a.csv, a.decision, a.available)
        else:
            res = check_sanity(a.sharpe, a.accuracy, a.annual_return, a.trades)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return report(res, a.json)


if __name__ == "__main__":
    sys.exit(main())
