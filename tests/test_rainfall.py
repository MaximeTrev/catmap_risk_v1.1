import unittest
from datetime import datetime, timedelta
from unittest import mock

from catmap import rainfall as rf


class TestPlan(unittest.TestCase):
    def test_blocks_cover_each_hour_once(self):
        for y in (2019, 2020):
            plan = rf.block_plan(y)
            self.assertEqual(sum(s for _, s in plan), rf.hours_in_year(y))
            self.assertEqual(plan[0][0], datetime(y, 1, 1))
            for (t0, s), (t1, _) in zip(plan, plan[1:]):
                self.assertEqual(t0 + timedelta(hours=s), t1)
            self.assertLessEqual(max(s for _, s in plan), rf.BLOCK_H)

    def test_hours_leap_year(self):
        self.assertEqual(rf.hours_in_year(2020), 8784)
        self.assertEqual(rf.hours_in_year(2021), 8760)

    def test_paths_and_storage(self):
        self.assertEqual(rf.asset_path("p", 1999), "projects/p/assets/catmap/era5land_pmax_1999")
        self.assertEqual(rf.from_store(1234), 123.4)
        self.assertIsNone(rf.from_store(None))
        self.assertEqual(rf.BANDS, ["d1h", "d3h", "d6h", "d24h", "d168h"])
        self.assertGreaterEqual(rf.START_YEAR, 1951)


class FakeTask:
    def __init__(self, d, state, ts=1, err="", tid="T1"):
        self._s = {"description": d, "state": state, "creation_timestamp_ms": ts, "error_message": err, "id": tid}

    def status(self):
        return self._s


class TestTasks(unittest.TestCase):
    def _ee(self, existing=(), tasks=()):
        ee = mock.MagicMock()

        def get_asset(p):
            if p not in existing:
                raise RuntimeError("not found")
        ee.data.getAsset.side_effect = get_asset
        ee.batch.Task.list.return_value = list(tasks)
        return ee

    def test_submit_skips_existing_and_active(self):
        ee = self._ee(existing={rf.asset_path("p", 2001)}, tasks=[FakeTask("catmap_pmax_2002_b120", "RUNNING")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), \
                mock.patch.object(rf, "annual_max_mm", return_value=mock.MagicMock()), mock.patch.object(rf, "prepare_folder", return_value="x"):
            rows = rf.submit_years("p", {"x": 1}, [2001, 2002, 2003], 120)
        self.assertEqual([r["résultat"] for r in rows], ["déjà exporté", "déjà en cours", "soumis"])
        self.assertEqual(ee.batch.Export.image.toAsset.call_count, 1)
        self.assertIn("catmap_pmax_2003_b120", ee.batch.Export.image.toAsset.call_args.kwargs["description"])

    def test_active_task_of_other_block_is_replaced(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_b480", "READY", tid="OLD"), FakeTask("catmap_pmax_2003", "RUNNING", tid="OLD2")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), \
                mock.patch.object(rf, "annual_max_mm", return_value=mock.MagicMock()), mock.patch.object(rf, "prepare_folder", return_value="x"):
            rows = rf.submit_years("p", {"x": 1}, [2002, 2003], 120)
        self.assertEqual([r["résultat"] for r in rows], ["soumis", "soumis"])
        self.assertEqual([c.args[0] for c in ee.data.cancelTask.call_args_list], ["OLD", "OLD2"])
        self.assertIn("remplace", rows[0]["détail"])

    def test_cancel_active_only_cancels_active_catmap_tasks(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_b120", "RUNNING", tid="A"), FakeTask("catmap_pmax_2003_b120", "FAILED", tid="B"),
                             FakeTask("autre", "RUNNING", tid="C")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            n = rf.cancel_active("p", {"x": 1})
        self.assertEqual(n, 1)
        ee.data.cancelTask.assert_called_once_with("A")

    def test_status_and_failed(self):
        ee = self._ee(existing={rf.asset_path("p", 2001)},
                      tasks=[FakeTask("catmap_pmax_2002_b480", "FAILED", err="mémoire"), FakeTask("catmap_pmax_2003_b120", "READY"),
                             FakeTask("autre", "RUNNING")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            rows, count = rf.status_table("p", {"x": 1}, [2001, 2002, 2003, 2004])
        self.assertEqual([r["état"] for r in rows], ["terminé", "ÉCHEC", "en attente", "non lancé"])
        self.assertEqual(rf.failed_years(rows), [2002])
        self.assertEqual(rows[1]["bloc"], "bloc 480 h")
        self.assertEqual(rows[2]["bloc"], "bloc 120 h")
        self.assertEqual(count["terminé"], 1)

    def test_latest_task_wins(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_b480", "FAILED", ts=1), FakeTask("catmap_pmax_2002_b120", "RUNNING", ts=2)])
        self.assertEqual(rf._tasks_by_desc(ee)["catmap_pmax_2002"][0], "RUNNING")

    def test_prepare_folder_error_has_hint(self):
        ee = self._ee()
        ee.data.createFolder.side_effect = RuntimeError("permission")
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            with self.assertRaises(rf.TileError) as cm:
                rf.prepare_folder("p", {"x": 1})
        self.assertIn("éditeur de code Earth Engine", str(cm.exception))

    def test_diagnose_auth_failure_without_secret(self):
        with mock.patch.object(rf.ch, "init_ee", side_effect=rf.TileError("initialisation Earth Engine impossible")):
            rows = rf.diagnose("p", {"private_key": "-----BEGIN PRIVATE KEY-----"})
        self.assertEqual(rows[0]["résultat"], "ÉCHEC")
        self.assertNotIn("PRIVATE KEY", str(rows))


import numpy as np
import pandas as pd


class TestGev(unittest.TestCase):
    def _sample(self, loc, scale, k, n, seed=0):
        u = np.random.default_rng(seed).uniform(size=(1, n))
        return loc + scale / k * (1 - (-np.log(u)) ** k) if abs(k) > 1e-9 else loc - scale * np.log(-np.log(u))

    def test_recovers_parameters_on_long_sample(self):
        for loc, sc, k in ((50.0, 12.0, -0.1), (30.0, 5.0, 0.1), (20.0, 4.0, 0.0)):
            x = self._sample(loc, sc, k, 20000)
            l, s, kk = rf.gev_fit(x)
            self.assertAlmostEqual(float(l[0]), loc, delta=0.05 * loc)
            self.assertAlmostEqual(float(s[0]), sc, delta=0.08 * sc)
            self.assertAlmostEqual(float(kk[0]), k, delta=0.04)

    def test_return_level_matches_formula_and_increases(self):
        l, s, k = np.array([50.0]), np.array([10.0]), np.array([-0.1])
        r = [float(rf.return_level(l, s, k, T)[0]) for T in (2, 10, 100)]
        self.assertTrue(r[0] < r[1] < r[2])
        y = -np.log(1 - 1 / 100)
        self.assertAlmostEqual(r[2], 50 + 10 / -0.1 * (1 - y ** -0.1))
        g = float(rf.return_level(np.array([20.0]), np.array([4.0]), np.array([0.0]), 10)[0])
        self.assertAlmostEqual(g, 20 - 4 * np.log(-np.log(0.9)))

    def test_constant_series_gives_constant_level(self):
        l, s, k = rf.gev_fit(np.zeros((1, 40)))
        self.assertEqual(float(rf.return_level(l, s, k, 100)[0]), 0.0)
        l, s, k = rf.gev_fit(np.full((1, 40), 7.0))
        self.assertAlmostEqual(float(rf.return_level(l, s, k, 100)[0]), 7.0)

    def test_fit_table_monotone_in_duration_and_columns(self):
        rng = np.random.default_rng(3)
        base = rng.gamma(4.0, 8.0, size=(2, 1, 60))
        maxima = np.concatenate([base * f for f in (1, 2, 2.5, 4, 8)], axis=1)
        tab = rf.fit_table(maxima, (2, 100))
        self.assertIn("pluie_d24h_RP100_mm", tab)
        self.assertIn("pluie_d1h_gev_forme", tab)
        for T in (2, 100):
            v = [tab[rf.col_rp(n, T)] for n in rf.DURATIONS_H]
            for a, b in zip(v, v[1:]):
                self.assertTrue((b >= a - 1e-9).all())

    def test_shape_is_bounded(self):
        x = np.sort(np.random.default_rng(1).uniform(size=(1, 40)) ** 8 * 100)
        _, _, k = rf.gev_fit(x)
        self.assertTrue(rf.K_BOUNDS[0] <= float(k[0]) <= rf.K_BOUNDS[1])


class TestEstimateRain(unittest.TestCase):
    def _run(self, df, zone=None, years=None, **kw):
        rng = np.random.default_rng(5)

        def fake_batch(ee, img, basins, z, pts, yrs):
            return {k: (None, -1, 0.0) if la < 0 else (rng.gamma(4.0, 8.0, size=(5, len(yrs))).cumsum(axis=0), 321, 40.0) for k, lo, la in pts}
        yrs = years if years is not None else list(range(1951, 2026))
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(rf, "available_years", return_value=yrs), mock.patch.object(rf, "maxima_image", return_value=object()), \
                mock.patch.object(rf, "_process_batch", side_effect=fake_batch):
            return rf.estimate(df, "lat", "lon", zone, "p", {"x": 1}, **kw)

    def test_columns_status_and_dedup(self):
        df = pd.DataFrame({"lat": [43.0, 43.00001, -10.0, "x"], "lon": [7.0, 7.00001, 7.0, 1]})
        out, s = self._run(df, {"kind": "basin", "level": 11}, chunk=1, workers=2)
        self.assertEqual(s["pixels_uniques"], 2)
        self.assertEqual(s["annees"], 75)
        self.assertEqual(out[rf.COL_STATUS].iloc[0], "ok")
        self.assertGreater(out["pluie_d24h_RP100_mm"].iloc[0], out["pluie_d24h_RP10_mm"].iloc[0])
        self.assertEqual(out["pluie_d24h_RP100_mm"].iloc[0], out["pluie_d24h_RP100_mm"].iloc[1])
        self.assertTrue(out[rf.COL_STATUS].iloc[2].startswith("hors terre"))
        self.assertTrue(pd.isna(out["pluie_d24h_RP100_mm"].iloc[2]))
        self.assertEqual(out[rf.COL_STATUS].iloc[3], "coordonnées invalides")
        self.assertEqual(out[rf.COL_ZONE].iloc[0], 321)
        self.assertEqual(out[rf.COL_YEARS].iloc[0], 75)

    def test_too_few_years_is_an_error(self):
        with self.assertRaises(rf.TileError):
            self._run(pd.DataFrame({"lat": [43.0], "lon": [7.0]}), years=list(range(1951, 1960)))

    def test_invalid_arguments(self):
        df = pd.DataFrame({"lat": [1.0], "lon": [1.0]})
        with self.assertRaises(ValueError):
            rf.estimate(df, "lat", "lon", {"kind": "window", "radius_km": 99})
        with self.assertRaises(ValueError):
            rf.estimate(df, "lat", "lon", {"kind": "basin", "level": 13})
        with self.assertRaises(ValueError):
            rf.estimate(df, "lat", "lon", None, periods=(1,))

    def test_matrix_conversion(self):
        props = {f"{b}_{y}": 123 for b in rf.BANDS for y in (2000, 2001)}
        m = rf._to_matrix(props, [2000, 2001])
        self.assertEqual(m.shape, (5, 2))
        self.assertAlmostEqual(float(m[0, 0]), 12.3)
        self.assertIsNone(rf._to_matrix({}, [2000]))


if __name__ == "__main__":
    unittest.main()
