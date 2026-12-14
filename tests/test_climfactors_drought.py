import json
import pickle
import tempfile
import threading
import unittest

import numpy as np

from catmap import climfactors_cds as cc
from catmap import climfactors_drought as cd
from catmap import jobs

FORM = [{"name": "variable", "details": {"values": ["precipitation", "near_surface_air_temperature"]}},
        {"name": "model", "details": {"values": list(cc.DEFAULT_MODELS)}}]
LAT = np.array([-45.0, 45.0])
LON = np.array([0.0, 10.0])


def synth(var, exp):
    """Climatologie synthétique : hémisphère nord sec en été (mois 5-7), sud sec en hiver austral (mois 5-7 aussi) ; futur : +2 °C et -20 % de pluie en saison sèche."""
    fut = exp != "historical"
    mo = np.arange(12)
    tcycle = 12 + 10 * np.sin((mo - 3) / 12 * 2 * np.pi)                      # maximum en juillet (nord)
    arr = np.zeros((12, 2, 2))
    for i, la in enumerate(LAT):
        tc = tcycle if la > 0 else 12 + 10 * np.sin((mo - 9) / 12 * 2 * np.pi)      # sud : maximum en janvier
        dry = (mo >= 5) & (mo <= 7) if la > 0 else (mo >= 11) | (mo <= 1)
        p = np.where(dry, 20.0, 80.0)
        if fut:
            tc = tc + 2.0
            p = np.where(dry, p * 0.8, p)
        arr[:, i, :] = (p if var == "pr" else tc)[:, None]
    return arr


class FakeClient:
    def __init__(self, fail=None):
        self.reqs, self.fail, self.lock = [], fail, threading.Lock()

    def retrieve(self, dataset, req, target):
        with self.lock:
            self.reqs.append(req)
        if self.fail and self.fail(req):
            raise RuntimeError("boom")
        open(target, "wb").write(pickle.dumps({"var": req["variable"], "exp": req["experiment"], "years": [int(y) for y in req["year"]]}))
        return target


def fake_reader(path, var, workdir=None):
    d = pickle.loads(open(path, "rb").read())
    v = "pr" if d["var"] == "precipitation" else "tas"
    for y in d["years"]:
        yield y, synth(v, d["exp"]).astype(np.float32), LAT, LON


class TestPhysics(unittest.TestCase):
    def test_thornthwaite_zero_below_freezing_and_increasing(self):
        t = np.array([[-5.0], [5.0], [15.0], [25.0]] + [[10.0]] * 8)
        pet = cd.thornthwaite_pet(t, np.array([45.0]))
        self.assertEqual(pet[0, 0], 0.0)
        self.assertTrue(pet[1, 0] < pet[2, 0] < pet[3, 0])

    def test_dry_window_is_hemisphere_dependent(self):
        p, t = synth("pr", "historical").reshape(12, -1), synth("tas", "historical").reshape(12, -1)
        pet = cd.thornthwaite_pet(t, np.repeat(LAT, 2))
        start, ok = cd.dry_window_index(p, pet)
        self.assertTrue(ok.all())
        self.assertTrue(4 <= start[2] <= 6)                                      # nord : été boréal
        self.assertIn(int(start[0]), (10, 11, 0))                                # sud : été austral

    def test_factor_above_one_when_drier_and_warmer(self):
        ph, th = synth("pr", "historical").reshape(12, -1), synth("tas", "historical").reshape(12, -1)
        pf, tf = synth("pr", "ssp").reshape(12, -1), synth("tas", "ssp").reshape(12, -1)
        f = cd.model_factor(ph, th, pf, tf, np.repeat(LAT, 2))
        self.assertTrue(np.all(f > 1.2))
        self.assertTrue(np.allclose(cd.model_factor(ph, th, ph, th, np.repeat(LAT, 2)), 1.0))


class TestJob(unittest.TestCase):
    def run_it(self, client, models, store=None, workers=2):
        jobs.REGISTRY.clear()
        job = jobs.get_job("cmip6_drought")
        store = store or FakeStore()
        with tempfile.TemporaryDirectory() as t:
            cd.run_job(job, store, client, area=(-60.0, -10.0, 60.0, 20.0), models=models, workers=workers, save_every_s=0, form=FORM, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        return job, store

    def test_full_run_resume_and_outputs(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient()
        job, store = self.run_it(c, models)
        self.assertEqual(len(c.reqs), 5 * 10 * 2)                              # modèles × périodes × variables
        for m in models:
            self.assertIn(f"drought_cmip6/parts_{m}.npz", store.d)
        fac = cc.sv.decode(store.d["drought_cmip6/cmip6_fort_2080.npz"])
        med = fac["median"][np.isfinite(fac["median"])]
        self.assertTrue(len(med) > 0 and np.all(med > 1.0))
        man = json.loads(store.d["drought_cmip6/manifest.json"])
        self.assertTrue(man["progress"]["complete"])
        self.assertEqual(len(man["files"]), 9)
        c2 = FakeClient()
        self.run_it(c2, models, store=store)
        self.assertEqual(c2.reqs, [])
        rep = cd.progress_report(store, models, (-60.0, -10.0, 60.0, 20.0))
        self.assertEqual((rep["done"], rep["missing_by_model"], rep["box_ok"]), (100, {}, True))

    def test_broken_model_excluded_and_partial_resume(self):
        models = list(cc.DEFAULT_MODELS[:6])
        c = FakeClient(fail=lambda r: r["model"] == models[0])
        job, store = self.run_it(c, models, workers=1)
        self.assertLessEqual(sum(1 for r in c.reqs if r["model"] == models[0]), 4)
        man = json.loads(store.d["drought_cmip6/manifest.json"])
        self.assertEqual(man["excluded_models"], [models[0]])
        self.assertEqual(len(man["files"]), 9)                                   # 5 modèles valides suffisent

    def test_other_box_refused(self):
        models = list(cc.DEFAULT_MODELS[:5])
        job, store = self.run_it(FakeClient(), models)
        jobs.REGISTRY.clear()
        j2 = jobs.get_job("cmip6_drought")
        c = FakeClient()
        with tempfile.TemporaryDirectory() as t:
            cd.run_job(j2, store, c, area=(0.0, 0.0, 30.0, 30.0), models=models, form=FORM, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        self.assertEqual(c.reqs, [])


class FakeStore:
    def __init__(self):
        self.d = {}

    def get(self, n):
        return self.d.get(n)

    def put(self, n, data, msg=""):
        self.d[n] = data


if __name__ == "__main__":
    unittest.main()
