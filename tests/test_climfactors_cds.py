import io
import json
import unittest
import zipfile
from unittest import mock

import numpy as np

from catmap import climfactors_cds as cc
from catmap import jobs


try:
    import h5py  # noqa: F401
    HAVE_H5 = True
except ImportError:
    HAVE_H5 = False


def make_dict(years, lat, lon, base, ylen=365, scale=86400.0):
    ys = list(years)
    v = np.full((len(ys) * ylen, len(lat), len(lon)), 1.0)
    for i in range(len(ys)):
        v[i * ylen + 10] = base * scale
    return {"lat": np.asarray(lat, float), "lon": np.asarray(lon, float), "years": np.repeat(ys, ylen), "values": v}


def fake_reader(data, scale=1.0):
    return {k: (np.asarray(v) if k != "values" else np.asarray(v)) for k, v in __import__("pickle").loads(data).items()}


def make_nc(years, lat, lon, base, calendar="noleap", ylen=365, tname="time"):
    import h5py
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        ys = list(years)
        t = np.arange(len(ys) * ylen, dtype=float)
        ds = f.create_dataset("time", data=t)
        ds.attrs["units"] = f"days since {ys[0]}-01-01"
        ds.attrs["calendar"] = calendar
        f.create_dataset("lat", data=np.asarray(lat, float))
        f.create_dataset("lon", data=np.asarray(lon, float))
        v = np.full((len(t), len(lat), len(lon)), 1.0)
        for i, _ in enumerate(ys):
            v[i * ylen + 10] = base          # un maximum par année
        f.create_dataset("pr", data=v)
    return buf.getvalue()


FORM = [{"name": "variable", "details": {"values": ["precipitation", "near_surface_wind_speed", "air_temperature"]}},
        {"name": "model", "details": {"values": list(cc.DEFAULT_MODELS)}}]


class TestPieces(unittest.TestCase):
    def test_years_calendars(self):
        t = np.array([0, 364, 365, 730])
        self.assertEqual(list(cc.years_of(t, "days since 2000-01-01", "noleap")), [2000, 2000, 2001, 2002])
        self.assertEqual(list(cc.years_of([0, 359, 360], "days since 2000-01-01", "360_day")), [2000, 2000, 2001])
        self.assertEqual(list(cc.years_of([0, 365, 366], "days since 2000-01-01", "standard")), [2000, 2000, 2001])

    def test_form(self):
        self.assertEqual(cc.resolve_variable(FORM, "rain"), "precipitation")
        with self.assertRaises(ValueError):
            cc.resolve_variable([{"name": "variable", "details": {"values": ["x"]}}], "wind")
        ok, bad = cc.check_models(FORM, ["canesm5", "inconnu"])
        self.assertEqual((ok, bad), (["canesm5"], ["inconnu"]))

    def test_request(self):
        r = cc.build_request("precipitation", "ssp2_4_5", "canesm5", 2041, 2060, (30, -30, 75, 45))
        self.assertEqual((r["experiment"], r["model"], len(r["year"]), r["area"]), ("ssp2_4_5", "canesm5", 20, [75.0, -30.0, 30.0, 45.0]))
        self.assertEqual(r["data_format"], "netcdf")
        self.assertNotIn("data_format", cc.build_request("x", "e", "m", 2000, 2001, (0, 0, 1, 1), variant=2))

    @unittest.skipUnless(HAVE_H5, "h5py absent de cet environnement : lecture NetCDF non testée ici")
    def test_read_annual_max_and_regrid(self):
        raw = make_nc(range(1995, 2015), [40.0, 41.0, 42.0], [0.0, 1.0, 2.0], base=2.0 / 86400)
        d = cc.read_netcdf(raw, 86400.0)
        am = cc.annual_max_mean(d, 1995, 2014)
        self.assertTrue(np.allclose(am, 2.0))
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("a.nc", raw)
        self.assertEqual(cc.read_netcdf(z.getvalue())["values"].shape[0], 20 * 365)
        g = cc.regrid(d["lat"], d["lon"], am, np.array([40.0, 41.5, 60.0]), np.array([0.5, 5.0]))
        self.assertAlmostEqual(g[1, 0], 2.0)
        self.assertTrue(np.isnan(g[2, 0]) and np.isnan(g[0, 1]))
        short = make_nc(range(2000, 2005), [40.0, 41.0], [0.0, 1.0], base=1.0)
        self.assertTrue(np.isnan(cc.annual_max_mean(cc.read_netcdf(short), 2000, 2004)).all())

    def test_build_outputs_needs_min_models(self):
        glat, glon = np.array([40.0, 41.0]), np.array([0.0])
        parts = {}
        for i in range(6):
            parts[f"H__m{i}"] = np.array([10.0, 10.0])
            for scn in cc.SCENARIO_EXP:
                for h in cc.HORIZON_YEARS:
                    parts[f"F__m{i}__{scn}__{h}"] = np.array([11.0, 12.0 + i])
        outs, man = cc.build_outputs(parts, "rain", glat, glon)
        self.assertEqual(len(outs), 9)
        d = cc.sv.decode(outs["rain_cmip6/cmip6_fort_2080.npz"])
        self.assertAlmostEqual(float(d["median"][0]), 1.1)
        self.assertEqual(man["files"]["fort_2080"]["n_models"], 6)
        few = {k: v for k, v in parts.items() if k.endswith(("m0", "m1")) or "__m0__" in k or "__m1__" in k}
        self.assertEqual(cc.build_outputs(few, "rain", glat, glon)[0], {})


class FakeStore:
    def __init__(self):
        self.d = {}

    def get(self, n):
        return self.d.get(n)

    def put(self, n, data, msg=""):
        self.d[n] = data


class FakeClient:
    def __init__(self, fail=None):
        self.reqs, self.fail = [], fail
        self.lock = __import__("threading").Lock()

    def retrieve(self, dataset, req, target):
        with self.lock:
            self.reqs.append(req)
        if self.fail and self.fail(req):
            raise RuntimeError("boom")
        y0 = int(req["year"][0])
        amp = 1.0 if req["experiment"] == "historical" else 1.2
        raw = __import__("pickle").dumps(make_dict(range(y0, y0 + 20), [30.0, 50.0, 75.0], [-30.0, 0.0, 45.0], base=amp * 10 / 86400))
        open(target, "wb").write(raw)
        return target


class TestJob(unittest.TestCase):
    def run_it(self, client, models, workers=2, tmp=None, store=None):
        jobs.REGISTRY.clear()
        job = jobs.get_job("cmip6_rain")
        store = store or FakeStore()
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            cc.run_job(job, store, client, "rain", area=(30, -30, 75, 45), models=models, workers=workers, save_every_s=0, form=FORM, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        return job, store

    def test_full_run_and_resume(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient()
        job, store = self.run_it(c, models)
        self.assertEqual(len(c.reqs), 5 * 10)
        self.assertIn("rain_cmip6/cmip6_fort_2080.npz", store.d)
        self.assertIn("rain_cmip6/manifest.json", store.d)
        d = cc.sv.decode(store.d["rain_cmip6/cmip6_median_2050.npz"])
        self.assertTrue(np.allclose(d["median"][np.isfinite(d["median"])], 1.2))
        self.assertEqual(json.loads(store.d["rain_cmip6/manifest.json"])["files"]["fort_2080"]["n_models"], 5)
        c2 = FakeClient()
        self.run_it(c2, models, store=store)
        self.assertEqual(c2.reqs, [])                                   # tout est déjà en cache

    def test_failures_counted_and_variant_fallback(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient(fail=lambda r: r["model"] == models[0])
        job, store = self.run_it(c, models)
        self.assertEqual(job.state()["errors"], 10)
        self.assertEqual(cc.build_outputs(cc.decode_parts(store.d["rain_cmip6/parts.npz"]), "rain", np.array([40.0]), np.array([0.0]))[0], {})   # 4 modèles < 5

    def test_licence_error_stops_immediately(self):
        c = FakeClient()

        def retr(dataset, req, target):
            with c.lock:
                c.reqs.append(req)
            raise RuntimeError("403 Forbidden required licences not accepted")
        c.retrieve = retr
        job, store = self.run_it(c, list(cc.DEFAULT_MODELS[:3]), workers=1)
        self.assertLessEqual(len(c.reqs), 1)
        self.assertTrue(any("Licence" in l for l in job.state()["lines"]))

    def test_other_box_refused_when_parts_exist(self):
        models = list(cc.DEFAULT_MODELS[:1])
        job, store = self.run_it(FakeClient(), models)
        c2 = FakeClient()
        jobs.REGISTRY.clear()
        job2 = jobs.get_job("cmip6_rain")
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            cc.run_job(job2, store, c2, "rain", area=(-90, -180, 90, 180), models=models, workers=1, save_every_s=0, form=FORM, sleep=lambda s: None, tmp_dir=t, reader=fake_reader)
        self.assertEqual(c2.reqs, [])
        self.assertTrue(any("boîte" in l for l in job2.state()["lines"]))

    def test_empty_grid_refused(self):
        jobs.REGISTRY.clear()
        job = jobs.get_job("cmip6_rain")
        c = FakeClient()
        cc.run_job(job, FakeStore(), c, "rain", area=(40.2, 0.2, 40.8, 0.8), models=list(cc.DEFAULT_MODELS[:1]), workers=1, save_every_s=0, form=FORM, reader=fake_reader)
        self.assertEqual(c.reqs, [])
        self.assertTrue(any("invalide" in l for l in job.state()["lines"]))

    def test_bad_request_tries_variants(self):
        c = FakeClient(fail=lambda r: "data_format" in r)
        c.retrieve_orig = c.retrieve

        def retr(dataset, req, target):
            if "data_format" in req:
                with c.lock:
                    c.reqs.append(req)
                raise RuntimeError("invalid request: no valid combination")
            return FakeClient.retrieve(c, dataset, req, target)
        c.retrieve = retr
        job, store = self.run_it(c, [cc.DEFAULT_MODELS[0]], workers=1)
        self.assertTrue(any("format" in r and "data_format" not in r for r in c.reqs))
        self.assertEqual(job.state()["errors"], 0)


if __name__ == "__main__":
    unittest.main()
