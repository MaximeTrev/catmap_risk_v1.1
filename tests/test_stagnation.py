import unittest
from unittest import mock

import pandas as pd

from catmap import rainfall as rf
from catmap import stagnation as sg


class TestModel(unittest.TestCase):
    def test_amc_order(self):
        self.assertLess(sg.cn_amc(80, "I"), 80)
        self.assertGreater(sg.cn_amc(80, "III"), 80)
        self.assertEqual(sg.cn_amc(80, "II"), 80)
        with self.assertRaises(ValueError):
            sg.cn_amc(80, "x")

    def test_f_and_n(self):
        self.assertEqual(sg.f_from_geom(9), 1.0)
        self.assertEqual(sg.f_from_geom(7), 0.75)
        self.assertEqual(sg.f_from_geom(1), 0.5)
        self.assertEqual(sg.f_from_geom(6), 0.25)
        self.assertEqual(sg.f_from_geom(None), 1.0)
        self.assertEqual(sg.manning_n(40), 0.17)
        self.assertEqual(sg.manning_n(None), sg.N_DEFAULT)

    def test_mask(self):
        self.assertTrue(sg.in_water(30, None))
        self.assertTrue(sg.in_water(0, 80))
        self.assertFalse(sg.in_water(0, 10))
        self.assertFalse(sg.in_water(None, None))

    def test_routing_monotone_and_mass(self):
        small = sg.route_depth(1e4, 24, 1.0, 0.1, 0.02)
        big = sg.route_depth(1e5, 24, 1.0, 0.1, 0.02)
        self.assertGreater(big, small)
        self.assertGreater(sg.route_depth(1e5, 24, 1.0, 0.3, 0.02), sg.route_depth(1e5, 24, 1.0, 0.05, 0.02))     # plus rugueux : plus d'eau
        self.assertLess(sg.route_depth(1e5, 24, 1.0, 0.1, 0.1), big)                                               # plus pentu : moins d'eau
        self.assertEqual(sg.route_depth(0, 24, 1.0, 0.1, 0.02), 0.0)
        self.assertLessEqual(sg.route_depth(1e5, 24, 1.0, 0.1, 0.02, drain_mm_h=50), big)

    def test_point_model(self):
        a = sg.point_model(100, 80, 1.0, 2, 9, 40, 24)
        self.assertGreater(a["hauteur"], 0)
        self.assertGreater(sg.point_model(100, 80, 1.0, 2, 9, 40, 24, "III")["hauteur"], a["hauteur"])
        self.assertLess(sg.point_model(100, 80, 1.0, 2, 6, 40, 24)["volume"], a["volume"])
        self.assertEqual(sg.point_model(30, 60, 1.0, 2, 9, 40, 24)["hauteur"], 0.0)
        self.assertIsNone(sg.point_model(None, 80, 1, 2, 9, 40, 24)["hauteur"])


class TestEstimate(unittest.TestCase):
    def _run(self, **kw):
        d = pd.DataFrame({"lat": [43.0, 44.0, -10.0, "x"], "lon": [7.0, 7.0, 7.0, 1]})
        for T in rf.RETURN_PERIODS:
            d[rf.col_rp(24, T)] = [60.0 + T] * 3 + [None]

        def fake(ee, layers, pts, names):
            out = {}
            for k, lo, la in pts:
                if la < 0:
                    out[k] = {}
                elif la > 43.5:
                    out[k] = {"slope": 1.0, "upa": 50.0, "cn": 80.0, "geom": 9, "lc": 40, "wth": 120.0, "gsw": 90}
                else:
                    out[k] = {"slope": 2.0, "upa": 1.0, "cn": 80.0, "geom": 9, "lc": 40, "wth": 0, "gsw": 0}
            return out
        with mock.patch.object(sg.ch, "init_ee"), mock.patch.object(sg.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(sg, "_layers", return_value=(object(), {"geom": True, "lc": True, "wth": True, "gsw": True})), \
                mock.patch.object(sg.rs, "_point_values", side_effect=fake):
            return sg.estimate(d, "lat", "lon", "p", {"x": 1}, 24, **kw)

    def test_status_and_mask(self):
        out, s = self._run(periods=[10, 100])
        self.assertEqual(out[sg.STATUS].iloc[0], "ok")
        self.assertTrue(out[sg.STATUS].iloc[1].startswith("dans un cours d'eau"))
        self.assertTrue(pd.isna(out[sg.col("hauteur", 24, 10)].iloc[1]))
        self.assertTrue(out[sg.STATUS].iloc[2].startswith("hors terre"))
        self.assertEqual(out[sg.STATUS].iloc[3], "coordonnées invalides")
        self.assertGreaterEqual(out[sg.col("hauteur", 24, 100)].iloc[0], out[sg.col("hauteur", 24, 10)].iloc[0])
        self.assertEqual((s["en_eau"], s["hors_terre"]), (1, 1))

    def test_errors(self):
        with self.assertRaises(ValueError):
            sg.estimate(pd.DataFrame({"lat": [1.0], "lon": [1.0]}), "lat", "lon", "p", None, 24)
        with self.assertRaises(ValueError):
            self._run(amc="x")
        with self.assertRaises(ValueError):
            self._run(width_m=1)


if __name__ == "__main__":
    unittest.main()
