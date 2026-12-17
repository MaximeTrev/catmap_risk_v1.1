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


def fake_reader(path, scale=1.0, workdir=None):
    d = __import__("pickle").loads(open(path, "rb").read())
    for yr in sorted(set(d["years"].tolist())):
        yield int(yr), d["values"][d["years"] == yr].max(axis=0).astype(np.float32), d["lat"], d["lon"]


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
    def test_iter_year_maxima_streaming(self):
        import tempfile
        from pathlib import Path
        raw = make_nc(range(1995, 2015), [40.0, 41.0, 42.0], [0.0, 1.0, 2.0], base=2.0 / 86400)
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "a.nc"
            f.write_bytes(raw)
            out = list(cc.iter_year_maxima([f], 86400.0, chunk_days=50))
            self.assertEqual([o[0] for o in out], list(range(1995, 2015)))
            self.assertTrue(np.allclose(out[0][1], 2.0))
            z = Path(t) / "a.zip"
            with zipfile.ZipFile(z, "w") as zf:
                zf.writestr("x.nc", raw)
            files = cc.netcdf_files(z, Path(t) / "w")
            self.assertEqual(len(files), 1)

    def test_regrid(self):
        la, lo = np.array([40.0, 41.0, 42.0]), np.array([0.0, 1.0, 2.0])
        g = cc.regrid(la, lo, np.full((3, 3), 2.0), np.array([40.0, 41.5, 60.0]), np.array([0.5, 5.0]))
        self.assertAlmostEqual(g[1, 0], 2.0)
        self.assertTrue(np.isnan(g[2, 0]) and np.isnan(g[0, 1]))

    def test_bands_blocks_tasks(self):
        self.assertEqual(cc.bands((-90, -180, 90, 180), 60.0), [(-90.0, -30.0, False), (-30.0, 30.0, False), (30.0, 90.0, True)])
        self.assertEqual(len(cc.bands((30, -30, 75, 45), 60.0)), 1)
        self.assertEqual(cc.blocks(2021, 2040, 5)[-1], (2036, 2040))
        t = cc.make_tasks(["m"], (30, -30, 75, 45), 5, 60.0)
        self.assertEqual(len(t), 4 + 3 * 3 * 4)
        self.assertEqual(len({cc.task_id(x) for x in t}), len(t))

    def test_build_outputs_needs_min_models(self):
        glat, glon = np.array([40.0, 41.0]), np.array([0.0])
        parts = {}
        for i in range(6):
            parts[f"P__m{i}__hist__0"] = np.array([[200.0, 200.0], [20.0, 20.0]])           # moyenne 10
            for scn in cc.SCENARIO_EXP:
                for h in cc.HORIZON_YEARS:
                    parts[f"P__m{i}__{scn}__{h}"] = np.array([[20 * 11.0, 20 * (12.0 + i)], [20.0, 20.0]])
        outs, man = cc.build_outputs(parts, "rain", glat, glon)
        self.assertEqual(len(outs), 9)
        d = cc.sv.decode(outs["rain_cmip6/cmip6_fort_2080.npz"])
        self.assertAlmostEqual(float(d["median"][0]), 1.1)
        self.assertEqual(man["files"]["fort_2080"]["n_models"], 6)
        few = {k: v for k, v in parts.items() if "__m0__" in k or "__m1__" in k}
        self.assertEqual(cc.build_outputs(few, "rain", glat, glon)[0], {})
        short = {k: (np.array([[1.0, 1.0], [5.0, 5.0]]) if k.startswith("P__m0__hist") else v) for k, v in parts.items()}
        self.assertEqual(len(cc.build_outputs(short, "rain", glat, glon, min_models=6)[0]), 0)    # moins de 15 années pour un modèle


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
        n = int(req["year"][-1]) - y0 + 1
        la = list(np.arange(req["area"][2], req["area"][0] + 1e-9, 5.0))
        raw = __import__("pickle").dumps(make_dict(range(y0, y0 + n), la, [-30.0, 0.0, 45.0], base=amp * 10 / 86400, ylen=300))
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
        self.assertEqual(len(c.reqs), 5 * 40)
        self.assertIn("rain_cmip6/cmip6_fort_2080.npz", store.d)
        self.assertIn("rain_cmip6/manifest.json", store.d)
        d = cc.sv.decode(store.d["rain_cmip6/cmip6_median_2050.npz"])
        self.assertTrue(np.allclose(d["median"][np.isfinite(d["median"])], 1.2))
        self.assertEqual(json.loads(store.d["rain_cmip6/manifest.json"])["files"]["fort_2080"]["n_models"], 5)
        c2 = FakeClient()
        self.run_it(c2, models, store=store)
        self.assertEqual(c2.reqs, [])                                   # tout est déjà en cache

    def test_progress_in_manifest_and_report(self):
        models = list(cc.DEFAULT_MODELS[:5])
        job, store = self.run_it(FakeClient(), models)
        prog = json.loads(store.d["rain_cmip6/manifest.json"])["progress"]
        self.assertTrue(prog["complete"])
        self.assertEqual(prog["done"], prog["total"])
        rep = cc.progress_report(store, "rain", (30, -30, 75, 45), models)
        self.assertEqual((rep["done"], rep["missing_by_model"], rep["box_ok"]), (200, {}, True))

    def test_partial_run_is_reported_partial_and_resumable(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient(fail=lambda r: r["model"] == models[0] and r["experiment"] == "ssp5_8_5")
        job, store = self.run_it(c, models)
        prog = json.loads(store.d["rain_cmip6/manifest.json"])["progress"]
        self.assertFalse(prog["complete"])
        rep = cc.progress_report(store, "rain", (30, -30, 75, 45), models)
        self.assertEqual(list(rep["missing_by_model"]), [models[0]])
        c2 = FakeClient()
        self.run_it(c2, models, store=store)                          # la relance ne refait que le manque
        self.assertEqual(len(c2.reqs), len(rep["missing_by_model"][models[0]]))
        self.assertTrue(json.loads(store.d["rain_cmip6/manifest.json"])["progress"]["complete"])

    def test_broken_model_is_excluded_after_three_failures(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient(fail=lambda r: r["model"] == models[0])
        job, store = self.run_it(c, models, workers=1)
        n_bad = sum(1 for r in c.reqs if r["model"] == models[0])
        self.assertLessEqual(n_bad, 4)                                # écarté après 3 échecs, pas 40 requêtes inutiles
        man = json.loads(store.d["rain_cmip6/manifest.json"])
        self.assertEqual(man["excluded_models"], [models[0]])
        self.assertTrue(man["progress"]["complete"])

    def test_old_manifest_gets_progress_when_nothing_to_do(self):
        models = list(cc.DEFAULT_MODELS[:5])
        job, store = self.run_it(FakeClient(), models)
        man = json.loads(store.d["rain_cmip6/manifest.json"])
        man.pop("progress")
        store.d["rain_cmip6/manifest.json"] = json.dumps(man).encode()
        self.run_it(FakeClient(), models, store=store)
        self.assertTrue(json.loads(store.d["rain_cmip6/manifest.json"])["progress"]["complete"])

    def test_failures_counted_and_variant_fallback(self):
        models = list(cc.DEFAULT_MODELS[:5])
        c = FakeClient(fail=lambda r: r["model"] == models[0])
        job, store = self.run_it(c, models)
        self.assertTrue(3 <= job.state()["errors"] <= 5)                  # écarté après 3 échecs sans succès
        self.assertEqual(cc.build_outputs(cc.decode_parts(store.d["rain_cmip6/parts.npz"]), "rain", np.array([40.0]), np.array([0.0]))[0], {})   # 4 modèles < 5

    def test_bands_do_not_double_count(self):
        jobs.REGISTRY.clear()
        job = jobs.get_job("cmip6_rain")
        store = FakeStore()
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            cc.run_job(job, store, FakeClient(), "rain", area=(-60, -30, 60, 45), models=list(cc.DEFAULT_MODELS[:5]), workers=2, save_every_s=0, form=FORM,
                       sleep=lambda s: None, tmp_dir=t, reader=fake_reader, band_deg=60.0)
        d = cc.sv.decode(store.d["rain_cmip6/cmip6_fort_2080.npz"])
        ok = np.isfinite(d["median"])
        self.assertGreater(ok.sum(), 100)
        self.assertTrue(np.allclose(d["median"][ok], 1.2))                # un double comptage ou une bande manquante fausserait la moyenne ou le nombre d'années
        parts = cc.decode_parts(store.d["rain_cmip6/parts.npz"])
        cnt = parts["P__access_cm2__hist__0"][1]
        self.assertTrue(set(np.unique(cnt[cnt > 0]).tolist()) <= {20.0})

    def test_old_parts_format_refused(self):
        store = FakeStore()
        store.d["rain_cmip6/parts.npz"] = cc.encode_parts({"H__m": np.zeros(3)})
        c = FakeClient()
        job, _ = self.run_it(c, list(cc.DEFAULT_MODELS[:1]), store=store)
        self.assertEqual(c.reqs, [])
        self.assertTrue(any("Ancien format" in l for l in job.state()["lines"]))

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


class FakeNode:
    def __init__(self, shape, data=None, attrs=None):
        self.shape, self.ndim, self.attrs = tuple(shape), len(shape), attrs or {}
        self._d = data if data is not None else np.zeros(shape)

    def __getitem__(self, k):
        return self._d


class TestFindCoords(unittest.TestCase):
    def test_picks_time_variable_and_matching_coords(self):
        f = {"time": FakeNode((10,)), "lat": FakeNode((4, 6)), "lon": FakeNode((4, 6)), "rlat": FakeNode((4,)), "lat_bnds": FakeNode((4, 6, 4)),
             "other": FakeNode((3, 4, 6)), "pr": FakeNode((10, 4, 6), attrs={"coordinates": "lat lon"})}
        name, ds = cc.pick_variable(f, 10)
        self.assertEqual(name, "pr")
        la, lo = cc.find_coords(f, ds)
        self.assertEqual((la.shape, lo.shape), ((4, 6), (4, 6)))

    def test_uses_other_names_and_refuses_mismatch_with_shapes(self):
        f = {"xlat": FakeNode((4, 6)), "xlon": FakeNode((4, 6)), "lat": FakeNode((50, 60)), "lon": FakeNode((50, 60)), "pr": FakeNode((10, 4, 6))}
        la, lo = cc.find_coords(f, f["pr"])
        self.assertEqual(la.shape, (4, 6))
        g = {"lat": FakeNode((50, 60)), "lon": FakeNode((50, 60)), "pr": FakeNode((10, 4, 6))}
        with self.assertRaises(ValueError) as e:
            cc.find_coords(g, g["pr"])
        self.assertIn("(10, 4, 6)", str(e.exception))
        self.assertIn("lat(50, 60)", str(e.exception))


class TestTransientRetry:
    def _job(self):
        class J:
            stopping = False
            stop_event = None
            logs = []
            def log(self, t): self.logs.append(t)
        return J()

    def test_size_mismatch_retried_then_ok(self, tmp_path):
        class C:
            n = 0
            def retrieve(self, ds, req, target):
                C.n += 1
                if C.n < 3:
                    raise AssertionError("File size mismatch 5242880 bytes instead of 24411060")
                open(target, "wb").write(b"x")
                return target
        j = self._job()
        p = cc._retrieve_task(C(), lambda v: {}, tmp_path / "a.nc", j, None, lambda s: None)
        assert p is not None and C.n == 3 and len(j.logs) == 2

    def test_filenotfound_gives_up_after_limit(self, tmp_path):
        class C:
            def retrieve(self, ds, req, target):
                raise FileNotFoundError(2, "No such file or directory: 'x.nc'")
        import pytest
        with pytest.raises(cc.wind.WindError):
            cc._retrieve_task(C(), lambda v: {}, tmp_path / "a.nc", self._job(), None, lambda s: None)
