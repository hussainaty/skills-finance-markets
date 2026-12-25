import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import leakage_guard as lg  # noqa: E402

LEAKY = '''import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("prices.csv")
df["target"] = df["close"].shift(-1) > df["close"]          # label: allowed
df["momentum"] = df["close"].shift(-5) / df["close"]         # feature from the future
df["ma"] = df["close"].rolling(20, center=True).mean()
df["vol"] = df["volume"].bfill()
df["z"] = (df["close"] - df["close"].mean()) / df["close"].std()
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
cv = KFold(n_splits=5, shuffle=True)
'''

CLEAN = '''import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("prices.csv")
df["y_next"] = df["close"].shift(-1) > df["close"]
df["momentum"] = df["close"] / df["close"].shift(5)
df["ma"] = df["close"].rolling(20).mean()
df["vol"] = df["volume"].ffill()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler().fit(X_train)
model.fit(X_train, y_train)
cv = TimeSeriesSplit(n_splits=5)
'''


def found(results, status=None):
    return {r["id"] for r in results if status is None or r["status"] == status}


class Code(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_planted_leaks_are_found(self):
        (self.root / "train.py").write_text(LEAKY, encoding="utf-8")
        r = lg.scan_code(self.root)
        self.assertTrue({"future-shift", "rolling-centered", "backfill", "shuffled-split"} <= found(r, "FAIL"), r)
        self.assertTrue({"whole-series-stats", "fit-on-full-data"} <= found(r, "WARN"), r)
        shifts = [x for x in r if x["id"] == "future-shift"]
        self.assertEqual(len(shifts), 1, "the label shift must not be flagged")
        self.assertIn("momentum", shifts[0]["message"])

    def test_clean_code_has_no_findings(self):
        (self.root / "train.py").write_text(CLEAN, encoding="utf-8")
        self.assertEqual(lg.scan_code(self.root), [])

    def test_notebook_cells_are_scanned(self):
        nb = {"cells": [{"cell_type": "markdown", "source": ["df.bfill()"]},
                        {"cell_type": "code", "source": ["x = 1\n", "df['f'] = df['c'].rolling(5, center=True).mean()\n"]}]}
        (self.root / "nb.ipynb").write_text(json.dumps(nb), encoding="utf-8")
        r = lg.scan_code(self.root)
        self.assertEqual([(x["id"], x["where"]) for x in r], [("rolling-centered", "nb.ipynb cell 2 line 2")])

    def test_library_tests_and_docstrings_are_skipped(self):
        for rel in ("deps/pandas/x.py", ".venv/lib/y.py", "tests/test_a.py", "pkg/test_b.py"):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text("df.bfill()\n", encoding="utf-8")
        (self.root / "m.py").write_text('def f():\n    """Example:\n    df.bfill()\n    """\n    >>> df.bfill()\n    model.fit(X, y)\n', encoding="utf-8")
        self.assertEqual(lg.scan_code(self.root), [])
        self.assertEqual(len(lg.scan_code(self.root, include_tests=True)), 2)

    def test_comments_are_ignored(self):
        (self.root / "a.py").write_text("# df.bfill()\nx = 1  # rolling(3, center=True)\n", encoding="utf-8")
        self.assertEqual(lg.scan_code(self.root), [])


    def test_calls_wrapped_over_lines(self):
        (self.root / "ok.py").write_text("a, b = train_test_split(\n    X,\n    y,  # note (\n    shuffle=False,\n)\n"
                                         "d = {\n    'target': c.shift(-1),\n    'colour': '#fff (',\n}\n", encoding="utf-8")
        self.assertEqual(lg.scan_code(self.root), [])
        (self.root / "ok.py").write_text("a, b = train_test_split(\n    X,\n    y,\n)\nm = df.rolling(\n    20,\n    center=True,\n).mean()\n"
                                         "df['mom'] = (\n    df['c'].shift(-5)\n    / df['c'])\nx = f(\n    a.bfill(),\n    b.bfill())\n", encoding="utf-8")
        self.assertEqual(sorted((r["id"], r["where"]) for r in lg.scan_code(self.root)),
                         [("backfill", "ok.py line 13"), ("backfill", "ok.py line 14"), ("future-shift", "ok.py line 9"),
                          ("rolling-centered", "ok.py line 5"), ("shuffled-split", "ok.py line 1")])


class Split(unittest.TestCase):
    def test_weekend_does_not_count_as_trading_days(self):
        args = ["split", "--train-end", "2024-06-07", "--test-start", "2024-06-13", "--horizon", "5"]
        self.assertEqual(lg.main(args), 1)                                # Fri to Thu: 3 trading days between
        self.assertEqual(lg.main(args + ["--unit", "days"]), 0)           # a 24/7 market
        self.assertEqual(found(lg.check_split("2024-06-07", "2024-06-17", 5), "PASS"), {"split-embargo"})

    def test_overlap_fails(self):
        self.assertEqual(found(lg.check_split("2024-06-30", "2024-06-01", 5), "FAIL"), {"split-overlap"})

    def test_no_embargo_fails(self):
        self.assertEqual(found(lg.check_split("2024-06-30", "2024-07-01", 5), "FAIL"), {"split-embargo"})

    def test_enough_gap_passes(self):
        self.assertEqual(found(lg.check_split("2024-06-30", "2024-07-08", 5), "PASS"), {"split-embargo"})

    def test_rows(self):
        self.assertEqual(found(lg.check_split("799", "800", 1, "rows"), "FAIL"), {"split-embargo"})
        self.assertEqual(found(lg.check_split("799", "802", 1, "rows"), "PASS"), {"split-embargo"})


class Data(unittest.TestCase):
    def test_late_feature_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "f.csv")
            p.write_text("decided,known,eps\n2024-01-02,2024-01-01,1\n2024-01-03,2024-01-05,2\n", encoding="utf-8")
            r = lg.check_data(p, "decided", "known")
            self.assertEqual([x["where"] for x in r], ["f.csv row 3"])
            p.write_text("decided,known\n2024-01-02,2024-01-02\n", encoding="utf-8")
            self.assertEqual(found(lg.check_data(p, "decided", "known"), "PASS"), {"feature-after-decision"})
            with self.assertRaises(ValueError):
                lg.check_data(p, "decided", "nope")


    def test_rows_that_cannot_be_read_are_never_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "f.csv")
            p.write_text("decided,known\n01/02/2024,05/02/2024\n,\n", encoding="utf-8")
            r = lg.check_data(p, "decided", "known")
            self.assertEqual((found(r, "FAIL"), found(r, "PASS")), ({"dates-not-read"}, set()))
            p.write_text("decided,known\n2024-01-02,2024-01-01\n2024-01-02,\n2024-01-02T09:00:00+00:00,2024-01-01\n", encoding="utf-8")
            r = lg.check_data(p, "decided", "known")
            self.assertEqual(found(r, "WARN"), {"dates-not-read"})
            self.assertIn("1 of 3 rows compared", [x["message"] for x in r if x["status"] == "PASS"][0])


class Sanity(unittest.TestCase):
    def test_too_good(self):
        r = lg.check_sanity(sharpe=4.1, accuracy=0.83, annual_return=2.5, trades=12)
        self.assertEqual(found(r, "WARN"), {"sharpe", "direction-accuracy", "annual-return", "trade-count"})

    def test_plausible(self):
        self.assertEqual(found(lg.check_sanity(sharpe=1.1, accuracy=0.54, trades=400), "WARN"), set())


class Cli(unittest.TestCase):
    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.py").write_text(LEAKY, encoding="utf-8")
            Path(d, "b").mkdir()
            Path(d, "b", "c.py").write_text(CLEAN, encoding="utf-8")
            self.assertEqual(lg.main(["code", str(Path(d, "a.py"))]), 1)
            self.assertEqual(lg.main(["code", str(Path(d, "b"))]), 0)
            self.assertEqual(lg.main(["code", str(Path(d, "missing"))]), 2)
            self.assertEqual(lg.main(["sanity", "--sharpe", "5"]), 0)


if __name__ == "__main__":
    unittest.main()
