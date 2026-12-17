import json
import pickle
import tempfile
import threading
import unittest

import numpy as np

from catmap import climfactors_cds as cc
from catmap import climfactors_cordex as cx
from catmap import jobs


class FakeStore:
    def __init__(self):
        self.d = {}

    def get(self, n):
        return self.d.get(n)

    def put(self, n, data, msg=""):
        self.d[n] = data


def fake_field(y0, y1, base):
    ys = np.arange(y0, y1 + 1)
    la, lo = np.meshgrid(np.linspace(40, 52, 30), np.linspace(-6, 10, 40), indexing="ij")
    return {"lat2d": la, "lon2d": lo, "years": ys, "maxima": np.full((len(ys),) + la.shape, base)}


def fake_reader(path, scale=1.0, workdir=None):
    d = pickle.loads(open(path, "rb").read())
    for i, y in enumerate(d["years"]):
        yield int(y), d["maxima"][i].astype(np.float32), d["lat2d"], d["lon2d"]


class FakeClient:
    def __init__(self, fail=None):
        self.reqs, self.lock, self.fail = [], threading.Lock(), fail

    def retrieve(self, dataset, req, target):
        with self.lock:
            self.reqs.append((dataset, req))
        if self.fail and self.fail(req):
            raise RuntimeError("boom")
        y0, y1 = int(req["year"][0]), int(req["year"][-1])
        base = 10.0 if req["experiment"] == "historical" else 12.0
        open(target, "wb").write(pickle.dumps(fake_field(y0, y1, base)))
        return target


class TestPieces(unittest.TestCase):
    def test_pairs_table(self):
        pr, wd = cx.pairs("rain"), cx.pairs("wind")
        self.assertEqual((len(pr), len(wd)), (63, 62))
        for g, r, m, ex in pr:
            self.assertIn("historical", ex)
            self.assertNotEqual(g, "era_interim")

    def test_blocks_clip(self):
        self.assertEqual(cx.blocks(2021, 2040, 5), [(2021, 2025), (2026, 2030), (2031, 2035), (2036, 2040)])
        self.assertEqual(cx.clip((2006, 2099), 2081, 2100), (2081, 2099))
        self.assertIsNone(cx.clip((2006, 2099), 2100, 2110))

    def test_tasks(self):
        t = cx.make_tasks("rain", {"mpi_m_mpi_esm_lr~smhi_rca4"}, 5)
        exps = {x[4] for x in t}
        self.assertEqual(exps, {"historical", "rcp_2_6", "rcp_4_5", "rcp_8_5"})
        hist = [x for x in t if x[4] == "historical"]
        self.assertEqual([(x[5], x[6]) for x in hist], cx.blocks(1986, 2005, 5))
        self.assertEqual(len(t), 4 + 3 * 12)
        far = [x for x in cx.make_tasks("rain", {"mohc_hadgem2_es~dmi_hirham5"}, 5) if x[4] == "rcp_8_5" and x[5] >= 2081]
        self.assertEqual(far[-1][6], 2099)                    # fin de série tronquée

    def test_request(self):
        r = cx.build_request("mean_precipitation_flux", "rcp_4_5", "ichec_ec_earth", "knmi_racmo22e", "r12i1p1", 2041, 2045, (42, -5, 51.5, 8.5))
        self.assertEqual((r["domain"], r["horizontal_resolution"], r["temporal_resolution"], r["gcm_model"], r["rcm_model"], r["ensemble_member"]),
                         ("europe", "0_11_degree_x_0_11_degree", "daily_mean", "ichec_ec_earth", "knmi_racmo22e", "r12i1p1"))
        self.assertEqual((r["area"], len(r["year"])), ([51.5, -5.0, 42.0, 8.5], 5))

    def test_bin_regrid(self):
        la, lo = np.meshgrid(np.arange(40.0, 44.0, 0.25), np.arange(0.0, 4.0, 0.25), indexing="ij")
        f = np.stack([np.where(lo < 1.5, 1.0, 3.0), np.full(la.shape, 5.0)])
        g = cx.bin_regrid(la, lo, f, np.array([40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0]), np.array([0.0, 1.0, 2.0, 3.0]))
        self.assertTrue(np.allclose(g[0][0, :2], 1.0) and np.allclose(g[0][0, 2:], 3.0))
        self.assertTrue(np.isnan(g[0][6]).all())
        self.assertTrue(np.allclose(g[1][:4], 5.0))

    def test_blocks_codec_and_mean(self):
        parts = {"A__p__historical__1986": cx.encode_block([1986, 1987], np.array([[1.0, 2.0], [3.0, 4.0]]))}
        ys, f = cx.decode_block(parts["A__p__historical__1986"])
        self.assertEqual(list(ys), [1986, 1987])
        self.assertIsNone(cx.mean_over(parts, "p", "historical", 1986, 2005))            # moins de 15 années


class TestJob(unittest.TestCase):
    def go(self, client, selection, store=None, area=(42, -5, 51.5, 8.5)):
        jobs.REGISTRY.clear()
        job = jobs.get_job("cordex_rain")
        store = store or FakeStore()
        with tempfile.TemporaryDirectory() as t:
            cx.run_job(job, store, client, "rain", area=area, selection=selection, workers=2, save_every_s=0, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        return job, store

    def test_full_run_outputs_and_resume(self):
        sel = {"mpi_m_mpi_esm_lr~smhi_rca4", "mpi_m_mpi_esm_lr~knmi_racmo22e", "ichec_ec_earth~knmi_racmo22e", "ichec_ec_earth~smhi_rca4", "ncc_noresm1_m~smhi_rca4",
               "ncc_noresm1_m~gerics_remo2015", "mohc_hadgem2_es~smhi_rca4"}
        c = FakeClient()
        job, store = self.go(c, sel)
        self.assertTrue(all(d == cx.DATASET for d, _ in c.reqs))
        self.assertEqual(job.state()["errors"], 0)
        self.assertIn("rain_cordex/cordex_fort_2080.npz", store.d)
        d = cc.sv.decode(store.d["rain_cordex/cordex_fort_2080.npz"])
        self.assertTrue(np.allclose(d["median"][np.isfinite(d["median"])], 1.2))
        n_before = len(c.reqs)
        c2 = FakeClient()
        self.go(c2, sel, store=store)
        self.assertEqual(c2.reqs, [])
        self.assertGreater(n_before, 0)

    def test_broken_pair_excluded_after_three_failures(self):
        sel = {"mpi_m_mpi_esm_lr~smhi_rca4", "mpi_m_mpi_esm_lr~knmi_racmo22e", "ichec_ec_earth~knmi_racmo22e", "ichec_ec_earth~smhi_rca4", "ncc_noresm1_m~smhi_rca4",
               "ncc_noresm1_m~gerics_remo2015", "mohc_hadgem2_es~smhi_rca4"}
        bad = "ncc_noresm1_m~gerics_remo2015"
        g, r = bad.split("~")
        c = FakeClient(fail=lambda req: req["gcm_model"] == g and req["rcm_model"] == r)
        jobs.REGISTRY.clear()
        job = jobs.get_job("cordex_rain")
        store = FakeStore()
        with tempfile.TemporaryDirectory() as t:
            cx.run_job(job, store, c, "rain", area=(42, -5, 51.5, 8.5), selection=sel, workers=1, save_every_s=0, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        self.assertLessEqual(sum(1 for _, q in c.reqs if q["gcm_model"] == g and q["rcm_model"] == r), 4)
        man = json.loads(store.d["rain_cordex/manifest.json"])
        self.assertEqual(man["excluded_pairs"], [bad])
        self.assertTrue(man["progress"]["complete"])

    SEL = {"mpi_m_mpi_esm_lr~smhi_rca4", "mpi_m_mpi_esm_lr~knmi_racmo22e", "ichec_ec_earth~knmi_racmo22e", "ichec_ec_earth~smhi_rca4", "ncc_noresm1_m~smhi_rca4",
           "ncc_noresm1_m~gerics_remo2015", "mohc_hadgem2_es~smhi_rca4"}

    def test_one_parts_file_per_pair_and_no_single_file(self):
        job, store = self.go(FakeClient(), self.SEL)
        names = [n for n in store.d if "/parts" in n]
        self.assertNotIn("rain_cordex/parts.npz", names)
        self.assertEqual(len(names), len(self.SEL))
        self.assertIn(cx.pair_parts_name("rain", "ncc_noresm1_m~gerics_remo2015"), names)

    def test_failing_write_of_big_pair_does_not_block_factor_files(self):
        class Strict(FakeStore):
            def put(self, n, data, msg=""):
                if "/parts_" in n:
                    raise RuntimeError("GitHub écriture : HTTP 422 Sorry, the file is too large to be processed.")
                super().put(n, data, msg)
        job, store = self.go(FakeClient(), self.SEL, store=Strict())
        self.assertIn("rain_cordex/cordex_fort_2080.npz", store.d)                  # les facteurs sont écrits malgré l'échec des fichiers de reprise
        self.assertTrue(any("Enregistrement impossible" in l for l in job.state()["lines"]))

    def test_legacy_single_file_is_migrated(self):
        job, store = self.go(FakeClient(), self.SEL)
        legacy = {}
        for n in [n for n in store.d if "/parts_" in n]:
            legacy.update(cc.decode_parts(store.d.pop(n)))
        store.d["rain_cordex/parts.npz"] = cc.encode_parts(legacy)
        c2 = FakeClient()
        job2, store = self.go(c2, self.SEL, store=store)
        self.assertEqual(c2.reqs, [])                                                # rien à retélécharger : l'ancien fichier est lu
        rep = cx.progress_report(store, "rain", (42, -5, 51.5, 8.5), self.SEL)
        self.assertEqual(rep["done"], rep["total"])

    def test_licence_and_box(self):
        c = FakeClient()

        def retr(dataset, req, target):
            with c.lock:
                c.reqs.append(req)
            raise RuntimeError("403 required licences not accepted")
        c.retrieve = retr
        job, _ = self.go(c, {"mpi_m_mpi_esm_lr~smhi_rca4"})
        self.assertLessEqual(len(c.reqs), 2)
        self.assertTrue(any("Licence" in l for l in job.state()["lines"]))
        c3 = FakeClient()
        job3, _ = self.go(c3, {"mpi_m_mpi_esm_lr~smhi_rca4"}, area=(40.2, 0.2, 40.8, 0.8))
        self.assertEqual(c3.reqs, [])


if __name__ == "__main__":
    unittest.main()
