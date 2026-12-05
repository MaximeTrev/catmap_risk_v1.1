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

    def test_estimate(self):
        df = pd.DataFrame({"lat": [48.1, 48.05, 43.2], "lon": [2.0, 2.02, 1.0]})
        from catmap import wind
        pc = wind.cells_of_points(df["lat"], df["lon"])
        first = pc[0]
        with mock.patch.object(wind, "ensure_cells", return_value={"done": [first], "pending": [pc[2]], "errors": {}, "queue_full": True}), \
                mock.patch.object(wind, "load_daily", return_value=daily()):
            out, info = eg.estimate(df, "lat", "lon", date(1999, 12, 24), date(1999, 12, 28), None)
        self.assertEqual(out["scenario_rafale_statut"].iloc[0], "ok")
        self.assertEqual(out["scenario_rafale_statut"].iloc[0], out["scenario_rafale_statut"].iloc[1])      # deux points, même maille
        self.assertIn("en attente", out["scenario_rafale_statut"].iloc[2])
        self.assertEqual(info["en_attente"], 1)
        self.assertTrue(info["file_pleine"])


if __name__ == "__main__":
    unittest.main()
