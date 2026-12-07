import unittest
from datetime import date
from unittest import mock

import numpy as np
import pandas as pd

from catmap import eventgust as eg


def daily(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1940-01-01", "2024-12-31", freq="D")
    v = 12 + rng.gumbel(0, 1.5, len(idx)).clip(-5, 20)
    s = pd.Series(v.astype("float32"), index=idx)
    s[pd.Timestamp("1999-12-26")] = 40.0
    return s


class T(unittest.TestCase):
    def test_event_rp(self):
        d = daily()
        x, t = eg.event_rp(d, date(1999, 12, 24), date(1999, 12, 28))
        self.assertEqual(x, 40.0)
        self.assertGreater(t, 100)
        x2, t2 = eg.event_rp(d, date(2001, 1, 1), date(2001, 1, 5))
        self.assertLess(t2, 5)
        self.assertEqual(eg.event_rp(d, date(2025, 3, 1), date(2025, 3, 5)), (None, None))

    def test_estimate_miss_then_hit(self):
        from catmap import gustcache as gc, wind
        df = pd.DataFrame({"lat": [48.1, 48.05, 43.2], "lon": [2.0, 2.02, 1.0]})
        pc = wind.cells_of_points(df["lat"], df["lon"])
        first = pc[0]
        store = MemStore()
        cache = gc.Cache(store)
        with mock.patch.object(wind, "ensure_cells", side_effect=[{"done": [first], "pending": [], "errors": {}, "queue_full": False},
                                                                   {"done": [], "pending": [pc[2]], "errors": {}, "queue_full": True}]), \
                mock.patch.object(wind, "load_daily", return_value=daily()):
            out, info = eg.estimate(df, "lat", "lon", date(1999, 12, 24), date(1999, 12, 28), None, cache=cache, checkpoint_pct=50)
        self.assertEqual(out["scenario_rafale_statut"].iloc[0], "ok")
        self.assertEqual(out["scenario_rafale_source"].iloc[0], "calculé")
        self.assertEqual(out["scenario_rafale_statut"].iloc[0], out["scenario_rafale_statut"].iloc[1])      # deux points, même maille
        self.assertIn("en attente", out["scenario_rafale_statut"].iloc[2])
        self.assertTrue(info["file_pleine"])
        self.assertEqual(info["calculees"], 1)
        self.assertGreaterEqual(info["enregistrees"], 1)
        self.assertTrue(store.data)                                   # tuile écrite
        rp_first = out["scenario_rafale_T"].iloc[0]
        # deuxième passage avec un cache neuf relu depuis le stockage : une courte requête suffit, même résultat
        cache2 = gc.Cache(store)
        with mock.patch.object(eg, "fetch_event", return_value=daily()["1999-12-24":"1999-12-28"]) as fe, \
                mock.patch.object(wind, "ensure_cells", side_effect=AssertionError("historique complet inutile")):
            out2, info2 = eg.estimate(df.iloc[:2], "lat", "lon", date(1999, 12, 24), date(1999, 12, 28), None, cache=cache2)
        self.assertEqual(fe.call_count, 1)
        self.assertEqual(info2["en_cache"], 1)
        self.assertEqual(out2["scenario_rafale_source"].iloc[0], "cache")
        self.assertAlmostEqual(out2["scenario_rafale_T"].iloc[0], rp_first, delta=0.2 * rp_first)

    def test_levels_match_wind_fit(self):
        from catmap import wind
        d = daily()
        ann = wind.annual_maxima(d)
        par = eg.fit_cell(d)
        ref = wind.return_levels_annual(ann, [10, 100])
        got = eg.levels(par, [10, 100])
        for r in (10, 100):
            self.assertAlmostEqual(got[r], ref[r], delta=0.05 * ref[r])

    def test_severity_and_p98(self):
        self.assertEqual(eg.severity(20.0, 25.0), 0.0)
        self.assertAlmostEqual(eg.severity(30.0, 25.0), 0.2 ** 3)
        self.assertIsNone(eg.severity(None, 25.0))
        self.assertIsNone(eg.severity(30.0, float("nan")))
        par = eg.fit_cell(daily())
        self.assertEqual(len(par), 7)
        self.assertGreater(par[6], 0)

    def test_fit_cell_short(self):
        s = daily()["2000-01-01":"2010-12-31"]
        self.assertIsNone(eg.fit_cell(s))


class MemStore:
    persistent = True
    kind = "mémoire"

    def __init__(self):
        self.data = {}

    def get(self, path):
        return self.data.get(path)

    def put(self, path, data, message=""):
        self.data[path] = data


if __name__ == "__main__":
    unittest.main()
