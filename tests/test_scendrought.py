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

    def test_matched_window(self):
        th, y, m = series()
        th[(y == 1990) & (m >= 5) & (m <= 8)] -= 0.08
        from catmap import drought as dg
        s = dg.sswi(th, m, (y >= 1951) & (y <= 2025), 3)
        a = sd.annual_intensity_window(s, y, (y >= 1951), list(range(1951, 2026)), 20.0, 4)
        self.assertEqual(len(a), 75)
        self.assertEqual(int(np.nanargmax(a)), 1990 - 1951)
        r = sd.observed(th, y, m, "sswi", "intensite", date(1990, 5, 1), date(1990, 8, 31))
        self.assertGreater(r["T"], 30)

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


class TEstimate(unittest.TestCase):
    def test_estimate_portfolio_cell_and_point(self):
        from unittest import mock
        import pandas as pd
        from catmap import drought as dg
        th, y, m = series()
        th[(y == 1990) & (m >= 4) & (m <= 9)] -= 0.08
        times = [int(pd.Timestamp(year=int(a), month=int(b), day=1, tz="UTC").timestamp() * 1000) for a, b in zip(y, m)]
        n = 120
        rng = np.random.default_rng(1)
        d = pd.DataFrame({"lat": 43.0 + rng.uniform(0, 0.08, n), "lon": 1.0 + rng.uniform(0, 0.08, n)})
        calls = {"s": 0, "t": 0}

        def fs(ee, pts, layers, y0, y1):
            calls["s"] += len(pts)
            return times, {k: th.copy() for k, _, _ in pts}

        def ft(ee, pts, layers, ok, r, *a, **k):
            calls["t"] += len(pts)
            return {k: {"clay_ol": 30.0 + la, "clay_sg": 30.0, "slope": 1.0, "tree": 0.0} for k, lo, la in pts}
        with mock.patch.object(dg.ch, "init_ee"), mock.patch.object(dg.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(dg, "_static_layers", return_value=(None, {})), mock.patch.object(dg, "_fetch_series", side_effect=fs), \
                mock.patch.object(dg, "_fetch_static", side_effect=ft), mock.patch.object(dg, "era5_cells", return_value=(["a"] * n, "t")):
            out, s = sd.estimate(d, "lat", "lon", "p", {"x": 1}, date(1990, 4, 1), date(1990, 9, 30), ["sswi"], ["niveau", "intensite"])
        self.assertEqual(calls, {"s": 1, "t": n})
        self.assertTrue((out[sd.STATUS] == "ok").all())
        self.assertGreater(out[sd.col("niveau", "sswi", "rp")].iloc[0], 20)
        self.assertGreater(out[dg.COLS["clay_ol"]].nunique(), 100)


if __name__ == "__main__":
    unittest.main()


class TRga(unittest.TestCase):
    def test_observed_risk(self):
        import pandas as pd
        from catmap import drought as dg
        res = pd.DataFrame({sd.col("niveau", "sswi"): [-0.2, -1.8, -2.4], dg.COLS["clay_ol"]: [10, 45, 45], dg.COLS["clay_sg"]: [10, 45, 45],
                            dg.COLS["tree"]: [0, 1, 0], dg.COLS["slope"]: [0, 9, 0]})
        out, msg = sd.rga_observed(res, "nofit", None, "ol", "add", 5.0, 0.1, "niveau", "sswi")
        self.assertEqual(msg, "")
        self.assertEqual(list(out["scenario_rga_alea"]), [0, 2, 3])
        c = list(out["scenario_rga_classe"])
        self.assertEqual(c[0], 0)
        self.assertGreaterEqual(c[2], c[1])
        self.assertAlmostEqual(out["scenario_rga_classe*"][1] - c[1], 0.5)
        _, m2 = sd.rga_observed(res, "nofit", None, "ol", "add", 5.0, 0.1, "intensite", "sswi")
        self.assertIn("SSWI de niveau", m2)
        _, m3 = sd.rga_observed(res, "fit", None, "ol", "add", 5.0, 0.1, "niveau", "sswi")
        self.assertIn("Ajuster", m3)


if __name__ == "__main__":
    unittest.main()
