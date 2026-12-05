import time
import unittest
from datetime import date

import pandas as pd

from catmap import gustjob as gj


def fake_estimate_factory(queue_rounds):
    """Chaque appel traite au plus 2 points ; les autres restent « en attente » tant que ``queue_rounds`` n'est pas épuisé."""
    calls = []

    def est(sub, lat, lon, sd, ed, client, mx, bud, on_progress=None, cache=None, checkpoint_pct=10):
        calls.append(len(sub))
        out = sub.copy().reset_index(drop=True)
        n = len(out)
        out["scenario_rafale_statut"] = ["ok" if i < 2 else "en attente (file CDS) : relancez" for i in range(n)]
        out["scenario_rafale_max_ms"] = [float(30 + i) if i < 2 else float("nan") for i in range(n)]
        out["scenario_rafale_T"] = out["scenario_rafale_max_ms"]
        out["scenario_rafale_source"] = ["calculé" if i < 2 else "" for i in range(n)]
        return out, {"terminees": min(2, n), "en_attente": max(0, n - 2), "echecs": 0, "ignorees": 0, "file_pleine": n > 2}
    return est, calls


class T(unittest.TestCase):
    def test_loop_until_all_done_keeps_results(self):
        df = pd.DataFrame({"nom": list("abcdefg"), "lat": range(7), "lon": range(7)})
        est, calls = fake_estimate_factory(0)
        waits = []
        res = gj.run(df, "lat", "lon", date(2023, 11, 1), date(2023, 11, 3), None, None, 30, 60, 10, retry_wait_s=5, estimate=est, sleep=waits.append)
        self.assertEqual(calls, [7, 5, 3, 1])                         # seuls les points restants sont relancés
        self.assertTrue((res["scenario_rafale_statut"] == "ok").all())
        self.assertEqual(len(waits), 3)
        self.assertEqual(list(res["nom"]), list("abcdefg"))           # ordre conservé

    def test_stop_and_time_limit(self):
        df = pd.DataFrame({"nom": list("abcd"), "lat": range(4), "lon": range(4)})
        est, calls = fake_estimate_factory(0)
        res = gj.run(df, "lat", "lon", date(2023, 11, 1), date(2023, 11, 3), None, None, 30, 60, 10, retry_wait_s=0, max_total_s=-1, estimate=est, sleep=lambda s: None)
        self.assertEqual(calls, [4])                                  # délai dépassé après la 1re tentative
        self.assertEqual(int((res["scenario_rafale_statut"] == "ok").sum()), 2)

    def test_background_start(self):
        df = pd.DataFrame({"nom": list("abc"), "lat": range(3), "lon": range(3)})
        est, _ = fake_estimate_factory(0)
        orig = gj.eg.estimate
        gj.eg.estimate = est
        try:
            self.assertTrue(gj.start(df, "lat", "lon", date(2023, 11, 1), date(2023, 11, 3), None, None, retry_wait_s=0.01))
            for _ in range(200):
                if not gj.state()["running"]:
                    break
                time.sleep(0.02)
        finally:
            gj.eg.estimate = orig
        st = gj.state()
        self.assertFalse(st["running"])
        self.assertTrue(any("Terminé" in l for l in st["lines"]))
        self.assertTrue((st["out"]["scenario_rafale_statut"] == "ok").all())


if __name__ == "__main__":
    unittest.main()
