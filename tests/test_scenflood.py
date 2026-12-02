import unittest
from datetime import date, datetime, timezone
import numpy as np
import pandas as pd
from catmap import scenflood as sf, stagnation as sg, depth as dp


class T(unittest.TestCase):
    def test_runoff_increments(self):
        p = np.array([5, 10, 30, 40, 0, 0.0])
        dq = sf.runoff_increments(p, 80.0)
        self.assertAlmostEqual(dq.sum(), sf.scs_q(85.0, 80.0), places=6)       # somme = ruissellement de la pluie totale
        self.assertEqual(dq[0], 0.0)                                           # abstraction initiale (12,7 mm)
        self.assertTrue((dq >= 0).all())

    def test_unit_hydrograph(self):
        w = sf.unit_hydrograph(3.0)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue((w >= 0).all() and w.argmax() <= len(w) // 2 + 1)

    def test_stagnation_event_monotone(self):
        base = dict(cn=80.0, upa=1.0, slope_deg=1.0, geom=1, lc=40, amc="II")
        small = sf.stagnation_event(np.array([0, 5, 5, 0.0]), **base)
        big = sf.stagnation_event(np.array([0, 20, 40, 30, 10.0]), **base)
        self.assertLess(small["hauteur"], big["hauteur"])
        self.assertGreater(big["ruiss"], small["ruiss"])
        wet = sf.stagnation_event(np.array([0, 20, 40, 30, 10.0]), **{**base, "amc": "III"})
        dry = sf.stagnation_event(np.array([0, 20, 40, 30, 10.0]), **{**base, "amc": "I"})
        self.assertGreater(wet["hauteur"], dry["hauteur"])
        drained = sf.stagnation_event(np.array([0, 20, 40, 30, 10.0]), **base, drain_mm_h=30.0)
        self.assertLess(drained["hauteur"], big["hauteur"])
        self.assertIsNone(sf.stagnation_event(np.array([1.0]), None, 1, 1, 1, 1, "II")["hauteur"])

    def test_debordement_event(self):
        p = np.array([0, 10, 30, 50, 40, 10, 0.0])
        r = sf.debordement_event(p, 80.0, 50.0, 1.0, 0.5, "II", 24)
        self.assertIsNotNone(r["chenal"]); self.assertGreaterEqual(r["eau"], 0.0)
        self.assertEqual(sf.max_window(p, 3), 120.0)
        w = sf.debordement_event(p, 80.0, 50.0, 1.0, 0.5, "III", 24)
        self.assertGreaterEqual(w["debit"], r["debit"])

    def test_saturation_and_amc(self):
        self.assertEqual([sf.amc_from_percentile(v) for v in (0.1, 0.5, 0.9)], ["I", "II", "III"])
        clim = np.linspace(0.2, 0.4, 75)
        self.assertAlmostEqual(sf.saturation(0.3, clim), 0.5, delta=0.02)
        self.assertIsNone(sf.saturation(0.3, [0.3] * 5))
        self.assertTrue(sf.growing_season(48, 7) and not sf.growing_season(48, 1) and sf.growing_season(-30, 1) and sf.growing_season(5, 1))

    def test_event_inputs(self):
        t0 = datetime(2024, 10, 29, tzinfo=timezone.utc)
        t1 = datetime(2024, 10, 31, tzinfo=timezone.utc)
        times = pd.date_range("2024-10-24", "2024-10-30 23:00", freq="h", tz="UTC")
        pr = np.zeros(len(times)); pr[10:20] = 0.001            # 10 mm avant
        pr[(times >= t0)] = 0.002                               # 2 mm/h pendant l'événement
        h = pd.DataFrame({"time": times, sf.rf.BAND: pr, sf.SM_BANDS[0]: 0.3, sf.SM_BANDS[1]: 0.3})
        clim = pd.DataFrame({"time": pd.date_range("1951-10-01", periods=75, freq="YS-OCT", tz="UTC"), sf.SM_BANDS[0]: np.linspace(0.2, 0.4, 75), sf.SM_BANDS[1]: np.linspace(0.2, 0.4, 75)})
        r = sf.event_inputs({"hourly": h, "t0": t0, "t1": t1, "clim": clim}, 48.0, "era5")
        self.assertEqual(len(r["p"]), 48); self.assertAlmostEqual(r["p5"], 10.0, places=3)
        self.assertEqual(r["amc"], "II")
        r5 = sf.event_inputs({"hourly": h, "t0": t0, "t1": t1}, 48.0, "p5")
        self.assertEqual(r5["amc"], "I")                         # 10 mm < 13 mm : octobre = repos de végétation au nord

    def test_parse_region(self):
        rows = [["id", "longitude", "latitude", "time", "a"], ["x", 1, 2, 1700003600000, 5], ["x", 1, 2, 1700000000000, 4]]
        d = sf.parse_region(rows, ["a"])
        self.assertEqual(list(d["a"]), [4, 5]); self.assertTrue(sf.parse_region([], ["a"]).empty)


if __name__ == "__main__":
    unittest.main()
