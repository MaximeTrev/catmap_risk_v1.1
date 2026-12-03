import unittest
from datetime import date

import numpy as np

from catmap import scendrought as sd


def series(seed=0):
    rng = np.random.default_rng(seed)
    yrs = np.repeat(np.arange(1951, 2026), 12)
    mon = np.tile(np.arange(1, 13), 75)
    th = 0.3 + 0.05 * np.sin(2 * np.pi * (mon - 1) / 12) + rng.normal(0, 0.01, len(yrs))
    return th, yrs, mon


class T(unittest.TestCase):
    def test_period_mask(self):
        th, y, m = series()
        mk = sd.period_mask(y, m, date(2003, 6, 15), date(2003, 8, 2))
        self.assertEqual(int(mk.sum()), 3)
        self.assertEqual(sd.months_in(date(2003, 6, 1), date(2004, 5, 1)), 12)

    def test_rp_monotone(self):
        a = np.random.default_rng(1).normal(0, 1, 75)
        r = [sd.rp_of_value(a, "intensite", x) for x in (0.0, 1.0, 2.0, 3.0)]
        self.assertTrue(all(r[i] <= r[i + 1] for i in range(3)))
        n = [sd.rp_of_value(a, "niveau", x) for x in (0.0, -1.0, -2.0)]
        self.assertTrue(n[0] < n[1] < n[2])
        self.assertIsNone(sd.rp_of_value(a[:10], "niveau", 0.0))

    def test_severe_dry_year_has_high_rp(self):
        th, y, m = series()
        th[(y == 1990) & (m >= 4) & (m <= 9)] -= 0.08
        for idx in ("swi", "sswi"):
            for ind in ("niveau", "intensite", "variation"):
                dry = sd.observed(th, y, m, idx, ind, date(1990, 4, 1), date(1990, 9, 30))
                norm = sd.observed(th, y, m, idx, ind, date(1995, 4, 1), date(1995, 9, 30))
                self.assertGreater(dry["T"], 20, (idx, ind))
                self.assertGreater(dry["T"], norm["T"], (idx, ind))

    def test_constant_series(self):
        y = np.repeat(np.arange(1951, 2026), 12)
        m = np.tile(np.arange(1, 13), 75)
        self.assertIsNone(sd.observed(np.full(900, 0.2), y, m, "sswi", "niveau", date(2000, 1, 1), date(2000, 12, 1)))

    def test_grid(self):
        g = sd.grid_cells((43.0, 4.0, 45.0, 6.0), 100000)
        self.assertEqual(len(g), 400)
        g2 = sd.grid_cells((-60, -180, 80, 180), 3000)
        self.assertLessEqual(len(g2), 3000)
        self.assertTrue((g2["lon"].abs() <= 180).all())
        self.assertGreater(len(sd.grid_cells((10, 170, 12, -170), 5000)), 0)

    def test_data_period(self):
        import datetime as dt
        ms = int(dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        sd.check_data_period(date(2026, 7, 1), date(2026, 8, 1), ms)
        with self.assertRaises(ValueError):
            sd.check_data_period(date(2026, 10, 1), date(2026, 11, 1), ms)


if __name__ == "__main__":
    unittest.main()


class TRga(unittest.TestCase):
    def test_nearest_model(self):
        import pandas as pd
        from catmap import drought as dg, rga
        rng = np.random.default_rng(3)
        n = 600
        clay = rng.uniform(5, 50, n)
        sev = rng.uniform(0, 2, n)
        y = np.clip(np.round((clay - 5) / 15 + sev * 0.6 + rng.normal(0, .4, n)), 0, 3).astype(int)
        df = pd.DataFrame({"lat": rng.uniform(43, 48, n), "lon": rng.uniform(-1, 5, n), "clay_ol": clay, "clay_sg": clay, "tree": 0.0, "slope": 0.0,
                           "classe": y, dg.col("niveau", "sswi", 10): -sev})
        rep = rga.fit_report(df, "ol", dg.col("niveau", "sswi", 10), "niveau", "add", "parts", 5.0, 0.1)
        res = pd.DataFrame({sd.col("niveau", "sswi"): [-0.2, -1.8, -1.0], sd.col("niveau", "sswi", "rp"): [2.0, 40.0, 9.0], dg.COLS["clay_ol"]: [10, 45, 30], dg.COLS["clay_sg"]: [10, 45, 30],
                            dg.COLS["tree"]: [0, 0, 0], dg.COLS["slope"]: [0, 0, 0]})
        out, msg = sd.rga_by_nearest(res, {10: rep, 50: rep}, ("ol", "niveau", "sswi", True, "add", "parts", 5.0, 0.1), "niveau", "sswi", "add")
        self.assertEqual(msg, "")
        c = out["scenario_rga_classe"].to_numpy(float)
        self.assertTrue(np.isfinite(c).all())
        self.assertGreaterEqual(c[1], c[0])
        _, msg2 = sd.rga_by_nearest(res, {10: rep}, ("ol", "intensite", "sswi", True, "add", "parts", 5.0, 0.1), "niveau", "sswi", "add")
        self.assertIn("même indicateur", msg2)
