import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from catmap import gustdiag as gd


class FakeClient:
    def __init__(self, bad=()):
        self.bad, self.calls = bad, []

    def retrieve(self, ds, req, target):
        self.calls.append(req.get("daily_statistic"))
        if req.get("daily_statistic") in self.bad:
            raise RuntimeError("invalid value")
        Path(target).write_bytes(b"x")
        return None


def fake_nc(*a, **k):
    lat, lon = np.array([48.5, 48.25]), np.array([-4.5, -4.25])
    return {"latitude": (("latitude",), lat), "longitude": (("longitude",), lon), "time": (("time",), np.array([0.0])),
            "fg10": (("time", "latitude", "longitude"), np.array([[[30.0, 20.0], [10.0, 5.0]]]))}


class T(unittest.TestCase):
    def test_request(self):
        r = gd.build_request("daily_maximum", "2023", "11", ["02"], [50, -6, 47, -1])
        self.assertEqual(r["area"], [50, -6, 47, -1])
        self.assertEqual(r["frequency"], "1_hourly")
        self.assertNotIn("area", gd.build_request("x", "2023", "11", ["02"]))

    def test_nearest_and_var(self):
        c = fake_nc()
        self.assertEqual(gd.main_var(c), "fg10")
        self.assertEqual(gd.nearest_value(c, "fg10", 48.5, -4.5), 30.0)

    def test_run_option_fallback_and_comparison(self):
        cl = FakeClient(bad=("daily_maximum",))
        s = pd.Series([31.0], index=pd.to_datetime(["2023-11-02"]))
        lines = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(gd, "read_nc", fake_nc), mock.patch.object(gd.wind, "fetch_daily", return_value=s):
            res = gd.run(cl, lines.append, Path(d), month_test=True)
        self.assertEqual(res["option"], "maximum")
        self.assertTrue(res["zone_ok"])
        self.assertAlmostEqual(res["ecart_ms"], -1.0)
        self.assertTrue(any("écart > 0.2" in l or "écart > 0,2" in l for l in lines))
        self.assertIsNotNone(res["secondes_mois"])

    def test_all_refused(self):
        lines = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(gd.wind, "fetch_daily", side_effect=RuntimeError("no")):
            res = gd.run(FakeClient(bad=gd.MAX_OPTIONS), lines.append, Path(d))
        self.assertIsNone(res["option"])


class TestBackground(unittest.TestCase):
    def test_start_and_state(self):
        import time
        s = pd.Series([31.0], index=pd.to_datetime(["2023-11-02"]))
        with mock.patch.object(gd, "read_nc", fake_nc), mock.patch.object(gd.wind, "fetch_daily", return_value=s):
            self.assertTrue(gd.start(FakeClient()))
            for _ in range(100):
                lines, running, res = gd.state()
                if not running:
                    break
                time.sleep(0.05)
        self.assertFalse(running)
        self.assertTrue(any("Terminé" in l for l in lines))
        self.assertEqual(res["option"], "daily_maximum")
        self.assertTrue(any("non demandé" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
