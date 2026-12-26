import contextlib
import csv
import io
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import forecast_check as fc


def hist(y):
    return [{"date": f"d{i:04d}", "value": v} for i, v in enumerate(y)]


def fcs(pairs):
    return [{"origin": f"d{o:04d}", "target": f"d{t:04d}", "forecast": f} for o, t, f in pairs]


def walk(n=400, seed=1):
    r, y = random.Random(seed), [100.0]
    for _ in range(n - 1):
        y.append(y[-1] + r.gauss(0, 1))
    return y


class Numbers(unittest.TestCase):
    def test_student_t_table(self):
        for t, df, p in ((1.812, 10, 0.05), (2.228, 10, 0.025), (6.314, 1, 0.05), (1.660, 100, 0.05), (0, 7, 0.5), (-1.812, 10, 0.95)):
            self.assertAlmostEqual(fc.t_tail(t, df), p, delta=0.0002)

    def test_dm_by_hand_for_one_step(self):
        model, base = [1, 2, 1, 3, 1], [2, 2, 3, 3, 3]
        d = [1, 0, 2, 0, 2]                                 # mean 1, variance 0.8, n 5
        t = 1 / math.sqrt(0.8 / 5) * math.sqrt((5 - 1) / 5)
        self.assertEqual([b - m for m, b in zip(model, base)], d)
        self.assertAlmostEqual(fc.better_by_luck(model, base, 1), fc.t_tail(t, 4))

    def test_false_alarm_rate_with_overlapping_errors(self):
        """Two equally good forecasts, five steps ahead: 'better' should come up about 5 % of the time."""
        r, hits = random.Random(3), 0
        for _ in range(400):
            e = [r.gauss(0, 1) for _ in range(204)]
            d = [sum(e[i:i + 5]) for i in range(200)]
            hits += fc.better_by_luck([0.0] * 200, d, 5) < 0.05
        self.assertLess(hits / 400, 0.10)

    def test_false_alarm_rate_at_the_smallest_sample_that_can_pass(self):
        r = random.Random(9)
        for h in (10, 15):
            n, hits = 10 * h, 0
            for _ in range(400):
                e = [r.gauss(0, 1) for _ in range(n + h - 1)]
                hits += fc.better_by_luck([0.0] * n, [sum(e[i:i + h]) for i in range(n)], h) < 0.05
            self.assertLess(hits / 400, 0.10, h)

    def test_baselines(self):
        y = [1, 2, 3, 4, 5, 6, 7, 9]
        self.assertEqual(fc.baselines(y, 6, 1, 3), {"last value": 7, "mean": 4, "drift": 8, "same season": 5})
        self.assertEqual(fc.baselines(y, 6, 4, 3)["same season"], 5)      # two seasons back: only known rows

    def test_baselines_never_see_the_future(self):
        y = walk()
        for h in (1, 3, 7):
            before = fc.baselines(y, 200, h, 5)
            self.assertEqual(before, fc.baselines(y[:201] + [9e9] * 100, 200, h, 5))


class Verdicts(unittest.TestCase):
    def test_a_copy_of_yesterday_is_caught(self):
        y = walk()
        r = fc.evaluate(hist(y), fcs((o, o + 1, y[o] + 0.001) for o in range(300, 399)))[0]
        self.assertTrue(r["copies_last_value"])
        self.assertNotEqual(r["status"], "PASS")

    def test_a_real_signal_passes(self):
        y, r = walk(), random.Random(5)
        res = fc.evaluate(hist(y), fcs((o, o + 1, y[o + 1] + r.gauss(0, 0.5)) for o in range(300, 399)))[0]
        self.assertEqual(res["status"], "PASS")
        self.assertFalse(res["copies_last_value"])

    def test_noise_does_not_pass(self):
        r = random.Random(8)
        for seed in range(12):
            y = walk(seed=seed)
            res = fc.evaluate(hist(y), fcs((o, o + 1, y[o] + r.gauss(0, 0.3)) for o in range(300, 399)))[0]
            self.assertNotEqual(res["status"], "PASS")

    def test_seasonal_series_needs_the_seasonal_guess(self):
        r = random.Random(2)
        y = [100 + 10 * math.sin(2 * math.pi * i / 12) + r.gauss(0, 1) for i in range(240)]
        f = fcs((o, o + 1, 100 + 7 * math.sin(2 * math.pi * (o + 1) / 12)) for o in range(180, 239))
        self.assertEqual(fc.evaluate(hist(y), f)[0]["status"], "PASS")
        self.assertEqual(fc.evaluate(hist(y), f, season=12)[0]["best_baseline"], "same season")
        self.assertEqual(fc.evaluate(hist(y), f, season=12)[0]["status"], "FAIL")

    def test_a_noisy_bad_baseline_does_not_hide_a_real_gain(self):
        """The series drifts far from its mean, so errors against the mean are huge and unsteady."""
        for seed in range(6):
            y, r = walk(seed=seed), random.Random(seed)
            f = fcs((o, o + 1, y[o] + 0.5 * (y[o + 1] - y[o]) + r.gauss(0, 0.2)) for o in range(250, 390))
            self.assertEqual(fc.evaluate(hist(y), f)[0]["status"], "PASS", seed)

    def test_few_forecasts_and_many_tries(self):
        y = walk()
        few = fc.evaluate(hist(y), fcs((o, o + 1, y[o + 1]) for o in range(300, 310)))[0]
        self.assertEqual(few["status"], "WARN")
        r = random.Random(4)
        f = fcs((o, o + 1, y[o] + 0.25 * (y[o + 1] - y[o]) + r.gauss(0, 0.35)) for o in range(300, 360))
        one, many = fc.evaluate(hist(y), f)[0], fc.evaluate(hist(y), f, tried=50)[0]
        self.assertAlmostEqual(many["p"], min(one["p"] * 50, 1))

    def test_long_horizons_need_more_forecasts(self):
        y = walk()
        for n, status in ((60, "WARN"), (100, "PASS")):
            self.assertEqual(fc.evaluate(hist(y), fcs((o, o + 10, y[o + 10]) for o in range(250, 250 + n)))[0]["status"], status)

    def test_season_is_never_dropped_silently(self):
        y = walk()
        with self.assertRaisesRegex(ValueError, "one season"):
            fc.evaluate(hist(y), fcs((o, o + 1, y[o + 1]) for o in range(5, 60)), season=12)

    def test_mase_scale_uses_only_the_past(self):
        y = [0, 1, 0, 1, 0, 1, 50, 100]
        self.assertAlmostEqual(fc.evaluate(hist(y), fcs([(5, 6, 48)]))[0]["mase"], 2.0)

    def test_horizons_are_scored_apart(self):
        y = walk()
        res = fc.evaluate(hist(y), fcs((o, o + h, y[o]) for o in range(300, 390) for h in (1, 5)))
        self.assertEqual([r["horizon"] for r in res], [1, 5])


class Command(unittest.TestCase):
    def run_cli(self, y, f, *extra, cols=("origin", "target", "forecast")):
        with tempfile.TemporaryDirectory() as t:
            h, m = Path(t, "h.csv"), Path(t, "m.csv")
            for path, names, data in ((h, ("date", "value"), hist(y)), (m, cols, f)):
                with path.open("w", newline="", encoding="utf-8") as s:
                    w = csv.DictWriter(s, names, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(data)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = fc.main(["--history", str(h), "--forecasts", str(m), *map(str, extra)])
            return code, out.getvalue() + err.getvalue()

    def test_exit_codes(self):
        y = walk()
        self.assertEqual(self.run_cli(y, fcs((o, o + 1, y[o + 1]) for o in range(300, 399)))[0], 0)
        self.assertEqual(self.run_cli(y, fcs([(40, 41, 1.0)]), "--forecasts", "m.csv", "--json", "m.csv")[0], 2)
        code, out = self.run_cli(y, fcs((o, o + 1, y[o]) for o in range(300, 399)))
        self.assertEqual(code, 1)
        self.assertIn("does NOT beat", out)

    def test_ranges(self):
        y = walk()
        f = [dict(r, lower=y[300 + i] - 0.1, upper=y[300 + i] + 0.1) for i, r in enumerate(fcs((o, o + 1, y[o]) for o in range(300, 399)))]
        cols = ("origin", "target", "forecast", "lower", "upper")
        self.assertRegex(self.run_cli(y, f, "--level", 95, cols=cols)[1], r"WARN \d+% of the real values")

    def test_usage_errors(self):
        y = walk(50)
        ok = [(40, 41, 1.0)]
        for bad in ([(41, 40, 1.0)], [(40, 60, 1.0)], ok * 2, [(40, 41, "nan")], [(40, 41, "x")], []):
            self.assertEqual(self.run_cli(y, fcs(bad))[0], 2, bad)
        self.assertEqual(self.run_cli(y, fcs(ok), "--level", 95)[0], 2)
        self.assertEqual(self.run_cli(y, fcs(ok), "--tried", 0)[0], 2)
        self.assertEqual(self.run_cli(y, fcs(ok), "--json", Path("no", "such", "folder.json"))[0], 2)
        self.assertEqual(self.run_cli(y, fcs(ok), cols=("origin", "target"))[0], 2)


if __name__ == "__main__":
    unittest.main()
