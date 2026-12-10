import datetime as dt
import io
import unittest
import zipfile

import numpy as np

from catmap import climfactors_severino as sv


def ordinal(y, m=1, d=15):
    return dt.date(y, m, d).toordinal()


def make_hazard(levels_by_year: dict, n_cent=4, member="mem0", lat=None, lon=None):
    """Un événement par année (janvier), rafale = levels_by_year[année] (par centroïde : scalaire ou liste)."""
    lat = np.linspace(40, 50, n_cent) if lat is None else lat
    lon = np.linspace(0, 9, n_cent) if lon is None else lon
    data, ind, ptr, dates, names = [], [], [0], [], []
    for y, v in levels_by_year.items():
        vals = np.broadcast_to(np.asarray(v, float), (n_cent,))
        for c in range(n_cent):
            data.append(vals[c]); ind.append(c)
        ptr.append(len(data)); dates.append(ordinal(y)); names.append(f"M_hist_{member}")
    return sv.Hazard(lat, lon, data, ind, ptr, dates, names)


class TestSeverino(unittest.TestCase):
    def test_parse_member(self):
        self.assertEqual(sv.parse_member("CNRM-CM6-1_ssp245_EU_cmip6_winter_windstorm_hazard.h5"), ("CNRM-CM6-1", "ssp245"))
        self.assertEqual(sv.parse_member("ACCESS-ESM1-5_historical_EU_cmip6_winter_windstorm_hazard.h5"), ("ACCESS-ESM1-5", "historical"))
        self.assertIsNone(sv.parse_member("era5_historical_EU_winter_windstorm_hazard.h5"))

    def test_season_boundary(self):
        self.assertEqual(sv.season_of(ordinal(2000, 12, 31)), 2000)
        self.assertEqual(sv.season_of(ordinal(2001, 1, 1)), 2000)
        self.assertEqual(sv.season_of(ordinal(2001, 7, 1)), 2001)

    def test_annual_maxima_takes_max_per_season_and_zero_for_empty(self):
        hz = make_hazard({2000: 20.0, 2002: 30.0}, n_cent=2)
        hz.dates = np.append(hz.dates, ordinal(2002, 2, 1))                       # 2e événement la même saison, plus faible
        hz.data = np.append(hz.data, [25.0, 25.0]); hz.indices = np.append(hz.indices, [0, 1]); hz.indptr = np.append(hz.indptr, len(hz.data))
        hz.names.append("M_hist_mem0"); hz.n_events += 1
        am = sv.annual_maxima(hz)
        self.assertEqual(am.shape[0], 3)                                           # saisons 1999 (janvier 2000), 2001 (janv. 2002), soit 1999..2001
        self.assertEqual(am[0, 0], 20.0)
        self.assertEqual(am[1, 0], 0.0)                                            # saison sans événement
        self.assertEqual(am[2, 0], 30.0)                                           # le plus fort de la saison

    def test_gumbel_recovers_parameters(self):
        rng = np.random.default_rng(0)
        loc, scale = 25.0, 3.0
        x = loc - scale * np.log(-np.log(rng.uniform(size=(4000, 1))))
        rl = sv.gumbel_return_level(x, 50)[0]
        truth = loc - scale * np.log(-np.log(1 - 1 / 50))
        self.assertAlmostEqual(rl, truth, delta=0.4)
        self.assertTrue(np.isnan(sv.gumbel_return_level(np.ones((5, 2)))).all())   # trop peu d'années
        self.assertTrue(np.isnan(sv.gumbel_return_level(np.full((30, 1), 10.0)))[0])  # dispersion nulle

    def test_model_factor_scales(self):
        rng = np.random.default_rng(1)
        base = {y: 20 + 5 * rng.random() for y in range(1980, 2010)}
        fut = {y + 90: v * 1.10 for y, v in base.items()}                          # +10 % partout
        f = sv.model_factor(make_hazard(base), make_hazard(fut))
        self.assertTrue(np.allclose(f, 1.10, atol=1e-6))
        with self.assertRaises(ValueError):
            sv.model_factor(make_hazard(base), make_hazard(fut, n_cent=3))

    def test_aggregate_requires_min_models(self):
        fs = [np.array([1.0, 1.1]) + 0.01 * k for k in range(6)]
        fs[0][1] = np.nan
        fs[1][1] = np.nan
        a = sv.aggregate(fs, [40, 41], [0, 1])
        self.assertTrue(np.isfinite(a["median"][0]) and np.isnan(a["median"][1]))   # 4 modèles valides < 5
        self.assertLessEqual(a["q25"][0], a["median"][0]); self.assertLessEqual(a["median"][0], a["q75"][0])

    def test_encode_decode_and_points(self):
        fac = {"lat": np.array([40.0, 50.0]), "lon": np.array([0.0, 5.0]), "q25": np.array([0.9, 1.0]), "median": np.array([1.1, np.nan]), "q75": np.array([1.2, 1.3]),
               "n_models": np.array([20, 3])}
        back = sv.decode(sv.encode(fac, {"scenario": "ssp585"}))
        self.assertEqual(back["meta"]["scenario"], "ssp585")
        f = sv.factor_at_points(back, [40.1, 50.0, 60.0, np.nan], [0.1, 5.0, 0.0, 1.0])
        self.assertAlmostEqual(f[0], 1.1)
        self.assertEqual(list(f[1:]), [1.0, 1.0, 1.0])                              # centroïde sans valeur, hors couverture, point invalide : inchangé

    def test_build_from_zip_with_fake_reader(self):
        store = {}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for m in ("A", "B", "C", "D", "E", "F"):
                for scn in ("historical", "ssp585"):
                    z.writestr(f"{m}_{scn}_EU_cmip6_winter_windstorm_hazard.h5", f"{m}|{scn}")
            z.writestr("era5_historical_EU_winter_windstorm_hazard.h5", "x")
            z.writestr("G_historical_EU_cmip6_winter_windstorm_hazard.h5", "G|historical")      # sans scénario : ignoré
        rng = np.random.default_rng(2)
        base = {y: 20 + 5 * rng.random() for y in range(1980, 2010)}

        def read(fobj):
            tag = fobj.read().decode()
            m, scn = tag.split("|")
            k = 1.0 if scn == "historical" else 1.0 + 0.05 * (ord(m) - ord("A"))
            ys = base if scn == "historical" else {y + 90: v for y, v in base.items()}
            return make_hazard({y: v * k for y, v in ys.items()})
        seen = []
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
            fac, used, errors = sv.build(zf, "ssp585", on_model=lambda m, i, n: seen.append((m, i, n)), read=read)
        self.assertEqual(used, list("ABCDEF"))
        self.assertEqual(seen[-1], ("F", 6, 6))
        self.assertAlmostEqual(float(fac["median"][0]), 1.0 + 0.05 * 2.5, places=3)        # médiane de 1,00 … 1,25
        self.assertEqual(errors, {})

    def test_job_writes_cache_with_fakes(self):
        from unittest import mock
        from catmap import jobs
        jobs.REGISTRY.clear()
        puts = {}

        class Store:
            def put(self, name, data, msg): puts[name] = data
        fac = {"lat": np.array([40.0]), "lon": np.array([0.0]), "q25": np.array([1.0]), "median": np.array([1.1]), "q75": np.array([1.2]), "n_models": np.array([9])}
        with mock.patch.object(sv, "_open_zip") as zf, \
                mock.patch.object(sv, "build", return_value=(fac, ["A", "B"], {})):
            zf.return_value.infolist.return_value = []
            job = jobs.get_job("sev")
            sv.run_job(job, Store())
        self.assertIn(sv.CACHE_NAME, puts)
        self.assertEqual(sv.decode(puts[sv.CACHE_NAME])["meta"]["n_models"], "2")


    def test_zipfile_imported_at_module_level(self):
        self.assertTrue(hasattr(sv, "zipfile") and hasattr(sv.zipfile, "ZipFile"))      # NameError rencontré en production


if __name__ == "__main__":
    unittest.main()
