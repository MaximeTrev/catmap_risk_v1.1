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


def names_for(year, block, ks, final=False):
    out = {rf.part_name(year, k, block) for k in ks}
    if final:
        out.add(f"era5land_pmax_{year}")
    return out


class TestTasks(unittest.TestCase):
    def _ee(self, tasks=()):
        ee = mock.MagicMock()
        ee.data.getTaskList.return_value = [t.status() for t in tasks]
        ee.batch.Task.list.side_effect = AssertionError("Task.list ne doit pas être utilisé : une requête par tâche")
        return ee

    def _patch(self, ee, names):
        return mock.patch.multiple(rf, _asset_names=mock.MagicMock(return_value=names), part_max_mm=mock.MagicMock(return_value=mock.MagicMock()),
                                   prepare_folder=mock.MagicMock(return_value="x"), _export_kwargs=mock.MagicMock(return_value={}))

    def test_submit_one_task_per_missing_part(self):
        n = len(rf.block_plan(2001, 480))
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_p001_b480", "RUNNING")])
        names = names_for(2001, 480, range(n), final=True) | names_for(2002, 480, [0])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), self._patch(ee, names):
            rows = rf.submit_years("p", {"x": 1}, [2001, 2002], 480, workers=1)
        self.assertEqual(rows[0]["résultat"], "déjà exporté")
        n2 = len(rf.block_plan(2002, 480))
        self.assertEqual(rows[1]["n"], n2 - 2)                      # partie 0 exportée, partie 1 déjà active
        self.assertEqual(ee.batch.Export.image.toAsset.call_count, n2 - 2)
        descs = [c.kwargs["description"] for c in ee.batch.Export.image.toAsset.call_args_list]
        self.assertIn("catmap_pmax_2002_p002_b480", descs)
        self.assertNotIn("catmap_pmax_2002_p001_b480", descs)

    def test_submission_is_capped_by_queue_limit(self):
        busy = [FakeTask(f"catmap_pmax_1999_p{k:03d}_b120", "READY", tid=str(k)) for k in range(rf.QUEUE_LIMIT - rf.QUEUE_MARGIN - 3)]
        ee = self._ee(tasks=busy)
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), self._patch(ee, set()):
            rows = rf.submit_years("p", {"x": 1}, [2001], 120, workers=1)
        self.assertEqual(rows[0]["n"], 3)
        self.assertEqual(rows[0]["reste"], len(rf.block_plan(2001, 120)) - 3)
        self.assertIn("restent à soumettre", rows[0]["détail"])

    def test_started_year_keeps_its_block_size(self):
        n120 = len(rf.block_plan(2002, 120))
        names = names_for(2002, 120, range((n120 + 1) // 2))
        ee = self._ee(tasks=[FakeTask(f"catmap_pmax_2002_p{(n120 + 1) // 2:03d}_b120", "READY")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), self._patch(ee, names):
            rows = rf.submit_years("p", {"x": 1}, [2002, 2003], 480, workers=1)
        descs = [c.kwargs["description"] for c in ee.batch.Export.image.toAsset.call_args_list]
        self.assertEqual(sum(d.startswith("catmap_pmax_2002_") and d.endswith("_b120") for d in descs), n120 - (n120 + 1) // 2 - 1)   # moitié exportée, 1 en file
        self.assertTrue(all(d.endswith("_b480") for d in descs if d.startswith("catmap_pmax_2003_")))
        self.assertEqual(rows[1]["n"], len(rf.block_plan(2003, 480)))
        self.assertEqual(rf.effective_block(2002, 480, rf._progress(names, {})), 120)
        self.assertEqual(rf.effective_block(2004, 480, rf._progress(names, {})), 480)
        few = names_for(2005, 120, range(5))                          # quelques parties seulement : on repart à la taille choisie
        self.assertEqual(rf.effective_block(2005, 744, rf._progress(few, {})), 744)

    def test_force_block_ignores_started_sizes(self):
        n120 = len(rf.block_plan(2002, 120))
        names = names_for(2002, 120, range(n120 - 1))
        ee = self._ee()
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), self._patch(ee, names):
            rf.submit_years("p", {"x": 1}, [2002], 744, workers=1, force_block=True)
        descs = [c.kwargs["description"] for c in ee.batch.Export.image.toAsset.call_args_list]
        self.assertEqual(len(descs), len(rf.block_plan(2002, 744)))
        self.assertTrue(all(d.endswith("_b744") for d in descs))

    def test_other_block_size_does_not_collide(self):
        names = names_for(2002, 120, range(len(rf.block_plan(2002, 120))))
        self.assertIsNone(rf.complete_block(names_for(2002, 480, [0, 1]), 2002))
        self.assertEqual(rf.complete_block(names, 2002), 120)
        self.assertEqual(rf.complete_block(names | names_for(2002, 480, range(len(rf.block_plan(2002, 480)))), 2002), 480)

    def test_merge_only_when_all_parts_exist(self):
        ee = self._ee()
        names = names_for(2002, 480, range(len(rf.block_plan(2002, 480)))) | names_for(2003, 480, [0])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), self._patch(ee, names):
            rows = rf.submit_merges("p", {"x": 1}, [2002, 2003])
        self.assertEqual([r["résultat"] for r in rows], ["soumis", "parties incomplètes"])
        self.assertEqual(ee.batch.Export.image.toAsset.call_args.kwargs["description"], "catmap_pmax_2002_merge")

    def test_status_states(self):
        n = len(rf.block_plan(2001, 480))
        names = names_for(2001, 480, range(n), final=True) | names_for(2002, 480, range(n)) | names_for(2005, 480, [0])
        tasks = [FakeTask("catmap_pmax_2003_p000_b480", "FAILED", err="mémoire"), FakeTask("catmap_pmax_2004_p000_b480", "READY"),
                 FakeTask("catmap_pmax_2006_p000_b480", "RUNNING")]
        ee = self._ee(tasks)
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), mock.patch.object(rf, "_asset_names", return_value=names):
            rows, count = rf.status_table("p", {"x": 1}, [2001, 2002, 2003, 2004, 2005, 2006, 2007], 480)
        self.assertEqual([r["état"] for r in rows], ["terminé", "assemblage à lancer", "ÉCHEC (1 partie(s))", "en attente", "partiel", "en cours", "non lancé"])
        self.assertEqual(rf.failed_years(rows), [2003, 2005, 2007])
        self.assertEqual(rf.merge_years(rows), [2002])
        self.assertEqual(rows[2]["détail"], "mémoire")
        self.assertEqual(rows[2]["parties"], f"0/{n}")

    def test_status_limited_to_selected_block_and_cancelled_label(self):
        n = len(rf.block_plan(2001, 744))
        names = names_for(2001, 744, range(n), final=True) | names_for(2002, 120, range(40))
        tasks = [FakeTask("catmap_pmax_2003_p000_b744", "READY"), FakeTask("catmap_pmax_2004_p000_b120", "CANCELLED"),
                 FakeTask("catmap_pmax_2002_p040_b120", "READY"), FakeTask("catmap_pmax_2005_p000_b744", "CANCELLED")]
        ee = self._ee(tasks)
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), mock.patch.object(rf, "_asset_names", return_value=names):
            allr, _ = rf.status_table("p", {"x": 1}, [2001, 2002, 2003, 2004, 2005], 744)
            rows, count = rf.status_table("p", {"x": 1}, [2001, 2002, 2003, 2004, 2005], 744, only_selected=True)
        self.assertEqual([r["état"] for r in allr], ["terminé", "en attente", "en attente", "non lancé", "annulé (1 partie(s))"])
        self.assertEqual(allr[1]["bloc"], "120 h")
        self.assertEqual([r["année"] for r in rows], [2001, 2003, 2004, 2005])           # 2002 suivie à 120 h : masquée
        self.assertEqual(count["années suivies avec une autre taille de bloc (masquées)"], 1)
        self.assertEqual(count["tâches READY"], 1)
        self.assertEqual(count["assets (parties + années)"], n + 1)
        self.assertEqual(rf.failed_years(allr), [2004, 2005])

    def test_latest_task_wins_and_legacy_names_parse(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_p000_b480", "FAILED", ts=1), FakeTask("catmap_pmax_2002_p000_b480", "RUNNING", ts=2),
                             FakeTask("catmap_pmax_2003", "RUNNING"), FakeTask("catmap_pmax_2003_b480", "READY"), FakeTask("catmap_pmax_2004_merge", "FAILED"),
                             FakeTask("autre", "RUNNING")])
        k = rf._tasks_by_desc(ee)
        self.assertEqual(k[(2002, 0, 480)][0], "RUNNING")
        self.assertIn((2003, None, None), k)
        self.assertIn((2003, None, 480), k)
        self.assertIn((2004, "merge", None), k)
        self.assertEqual(len(k), 4)

    def test_cancel_active_only_cancels_active_catmap_tasks(self):
        tasks = [FakeTask("catmap_pmax_2002_p000_b120", "RUNNING", tid="A"), FakeTask("catmap_pmax_2003_p000_b120", "FAILED", tid="B"),
                 FakeTask("catmap_pmax_2004", "READY", tid="L"), FakeTask("autre", "RUNNING", tid="C")]
        ee = self._ee(tasks=tasks)
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            n, err = rf.cancel_active("p", {"x": 1}, workers=1)
        self.assertEqual((n, err), (2, ""))
        self.assertEqual(sorted(c.args[0] for c in ee.data.cancelTask.call_args_list), ["A", "L"])

    def test_cancel_falls_back_to_operation_and_reports_error(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002_p000_b120", "READY", tid="A")])
        ee.data.cancelTask.side_effect = RuntimeError("obsolète")
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            n, err = rf.cancel_active("p", {"x": 1}, workers=1)
        self.assertEqual((n, err), (1, ""))
        ee.data.cancelOperation.assert_called_once_with("projects/p/operations/A")
        ee.data.cancelOperation.side_effect = RuntimeError("refusé")
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            n, err = rf.cancel_active("p", {"x": 1}, workers=1)
        self.assertEqual(n, 0)
        self.assertIn("refusé", err)

    def test_task_list_falls_back_to_task_objects(self):
        ee = mock.MagicMock()
        ee.data.getTaskList.side_effect = RuntimeError("absent")
        ee.batch.Task.list.return_value = [FakeTask("catmap_pmax_2002_p000_b120", "READY")]
        self.assertEqual(rf._task_list(ee)[0]["state"], "READY")

    def test_prepare_folder_error_has_hint(self):
        ee = mock.MagicMock()
        ee.data.getAsset.side_effect = RuntimeError("nf")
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


class TestTaskStates(unittest.TestCase):
    def test_active_task_wins_on_equal_or_missing_timestamp(self):
        tl = [{"description": "catmap_pmax_2001_p3_b24", "state": "READY", "id": "a"},
              {"description": "catmap_pmax_2001_p3_b24", "state": "COMPLETED", "id": "b"},
              {"description": "catmap_pmax_2001_p4_b24", "state": "COMPLETED", "id": "c"},
              {"description": "catmap_pmax_2001_p4_b24", "state": "READY", "id": "d"}]
        out = rf._tasks_by_desc(None, tl)
        self.assertEqual(out[(2001, 3, 24)][0], "READY")
        self.assertEqual(out[(2001, 4, 24)][0], "READY")

    def test_newer_task_wins_over_older_active(self):
        tl = [{"description": "catmap_pmax_2001_p3_b24", "state": "READY", "creation_timestamp_ms": 1000},
              {"description": "catmap_pmax_2001_p3_b24", "state": "FAILED", "creation_timestamp_ms": 2000}]
        self.assertEqual(rf._tasks_by_desc(None, tl)[(2001, 3, 24)][0], "FAILED")
