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
    def __init__(self, d, state, ts=1, err=""):
        self._s = {"description": d, "state": state, "creation_timestamp_ms": ts, "error_message": err}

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
        ee = self._ee(existing={rf.asset_path("p", 2001)}, tasks=[FakeTask("catmap_pmax_2002", "RUNNING")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee), \
                mock.patch.object(rf, "annual_max_mm", return_value=mock.MagicMock()), mock.patch.object(rf, "prepare_folder", return_value="x"):
            rows = rf.submit_years("p", {"x": 1}, [2001, 2002, 2003])
        self.assertEqual([r["résultat"] for r in rows], ["déjà exporté", "déjà en cours", "soumis"])
        self.assertEqual(ee.batch.Export.image.toAsset.call_count, 1)

    def test_status_and_failed(self):
        ee = self._ee(existing={rf.asset_path("p", 2001)},
                      tasks=[FakeTask("catmap_pmax_2002", "FAILED", err="mémoire"), FakeTask("catmap_pmax_2003", "READY"),
                             FakeTask("autre", "RUNNING")])
        with mock.patch.object(rf.ch, "init_ee"), mock.patch.object(rf.ch, "_ee", return_value=ee):
            rows, count = rf.status_table("p", {"x": 1}, [2001, 2002, 2003, 2004])
        self.assertEqual([r["état"] for r in rows], ["terminé", "ÉCHEC", "en attente", "non lancé"])
        self.assertEqual(rf.failed_years(rows), [2002])
        self.assertEqual(count["terminé"], 1)

    def test_latest_task_wins(self):
        ee = self._ee(tasks=[FakeTask("catmap_pmax_2002", "FAILED", ts=1), FakeTask("catmap_pmax_2002", "RUNNING", ts=2)])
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


if __name__ == "__main__":
    unittest.main()
