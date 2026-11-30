import math
import unittest
from unittest import mock

import pandas as pd

from catmap import depth as dp
from catmap import rainfall as rf


class TestModel(unittest.TestCase):
    def test_scs(self):
        self.assertEqual(dp.scs_runoff_mm(10, 80), 0.0)               # Ia = 12,7 mm
        self.assertAlmostEqual(dp.scs_runoff_mm(100, 80), (100 - 12.7) ** 2 / (100 - 12.7 + 63.5), places=2)
        self.assertEqual(dp.scs_runoff_mm(50, 0), 0.0)
        self.assertGreater(dp.scs_runoff_mm(100, 90), dp.scs_runoff_mm(100, 70))

    def test_monotone(self):
        a = dp.point_model(80, 80, 10, 2, 0.5, 24)
        b = dp.point_model(120, 80, 10, 2, 0.5, 24)
        self.assertGreater(b["debit"], a["debit"])
        self.assertGreaterEqual(b["chenal"], a["chenal"])
        self.assertGreater(dp.point_model(100, 80, 100, 1, 0, 24)["debit"], dp.point_model(100, 80, 10, 1, 0, 24)["debit"])

    def test_tc_and_hand(self):
        self.assertGreater(dp.concentration_time_h(100, 0.001), dp.concentration_time_h(1, 0.001))
        self.assertGreater(dp.concentration_time_h(10, 0.001), dp.concentration_time_h(10, 0.05))
        r = dp.point_model(100, 85, 50, 1, 100.0, 24)
        self.assertEqual(r["eau"], 0.0)
        self.assertIsNone(dp.point_model(100, 85, 50, 1, None, 24)["eau"])
        self.assertGreater(dp.point_model(100, 85, 50, 1, None, 24)["chenal"], 0)

    def test_missing_data(self):
        self.assertIsNone(dp.point_model(None, 80, 1, 1, 0, 24)["debit"])
        self.assertIsNone(dp.point_model(50, 80, float("nan"), 1, 0, 24)["debit"])


class TestEstimate(unittest.TestCase):
    def _df(self):
        d = pd.DataFrame({"lat": [43.0, -10.0, "x"], "lon": [7.0, 7.0, 1]})
        for T in rf.RETURN_PERIODS:
            d[rf.col_rp(24, T)] = [60.0 + T, 60.0, None]
        return d

    def _run(self, df, **kw):
        def fake(ee, layers, pts, names):
            return {k: ({} if la < 0 else {"slope": 2.0, "upr": 20.0, "cn": 80.0, "hand": 0.3}) for k, lo, la in pts}
        with mock.patch.object(dp.ch, "init_ee"), mock.patch.object(dp.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(dp, "_layers", return_value=(object(), True)), mock.patch.object(dp.rs, "_point_values", side_effect=fake):
            return dp.estimate(df, "lat", "lon", "p", {"x": 1}, 24, **kw)

    def test_columns_and_status(self):
        out, s = self._run(self._df(), periods=[10, 100])
        self.assertEqual(out[dp.STATUS].iloc[0], "ok")
        self.assertTrue(out[dp.STATUS].iloc[1].startswith("hors terre"))
        self.assertEqual(out[dp.STATUS].iloc[2], "coordonnées invalides")
        self.assertGreater(out[dp.col("debit", 100)].iloc[0], out[dp.col("debit", 10)].iloc[0])
        self.assertIn(dp.col("eau", 10), out.columns)
        self.assertTrue(s["hand"])

    def test_errors(self):
        with self.assertRaises(ValueError):
            dp.estimate(pd.DataFrame({"lat": [1.0], "lon": [1.0]}), "lat", "lon", "p", None, 24)
        with self.assertRaises(ValueError):
            self._run(self._df(), manning=1.0)

    def test_cross(self):
        d = pd.DataFrame({"debordement_RP10_raw": [1.0, 0.0, 2.0, 0.0, None], "debordement_RP10_hydro": [3.0, 0.5, 0.0, 0.0, None]})
        for mode, exp in (("max", [3.0, 0.5, 2.0, 0.0, None]), ("mean", [2.0, 0.5, 2.0, 0.0, None]), ("jrc", [1.0, 0.5, 2.0, 0.0, None])):
            o = dp.cross(d, [10], mode)
            got = [None if pd.isna(x) else x for x in o["debordement_RP10_croise"]]
            self.assertEqual(got, exp, mode)
        self.assertEqual(list(dp.cross(d, [10], "max")["debordement_RP10_source"]), ["JRC et CatMap (max)", "CatMap", "JRC", "aucune inondation", "sans donnée"])
        self.assertNotIn("debordement_RP10_croise", dp.cross(d, [10], "both").columns)
        self.assertNotIn("debordement_RP100_croise", dp.cross(d, [100], "max").columns)
        with self.assertRaises(ValueError):
            dp.cross(d, [10], "x")

    def test_diagnose_auth_failure_no_secret(self):
        with mock.patch.object(dp.ch, "init_ee", side_effect=dp.TileError("initialisation impossible")):
            rows = dp.diagnose("p", {"private_key": "-----BEGIN PRIVATE KEY-----"})
        self.assertEqual(rows[0]["résultat"], "ÉCHEC")
        self.assertNotIn("PRIVATE KEY", str(rows))


if __name__ == "__main__":
    unittest.main()
