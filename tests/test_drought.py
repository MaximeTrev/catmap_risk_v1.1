import unittest
from unittest import mock

import numpy as np
import pandas as pd

from catmap import drought as dr

YRS = np.repeat(np.arange(1951, 2026), 12)
MON = np.tile(np.arange(1, 13), 75)


def series(dry_year=2003, seed=0):
    rng = np.random.default_rng(seed)
    th = 0.3 + 0.05 * np.cos((MON - 1) / 12 * 2 * np.pi) + rng.normal(0, 0.02, len(YRS))
    th[(YRS == dry_year) & (MON >= 6) & (MON <= 9)] -= 0.12
    return th


class TestIndices(unittest.TestCase):
    def test_trailing_mean(self):
        m = dr.trailing_mean(np.array([1.0, 2, 3, 4]), 2)
        self.assertTrue(np.isnan(m[0]))
        self.assertEqual(list(m[1:]), [1.5, 2.5, 3.5])

    def test_swi_range_and_constant(self):
        ref = YRS >= 1976
        s = dr.swi_relative(series(), ref, 1)
        self.assertGreaterEqual(np.nanmin(s[ref]), -1e-9)
        self.assertLessEqual(np.nanmax(s[ref]), 1 + 1e-9)
        self.assertTrue(np.all(np.isnan(dr.swi_relative(np.full(len(YRS), 0.3), ref, 3))))

    def test_sswi_standardised(self):
        ref = YRS >= 1976
        s = dr.sswi(series(), MON, ref, 3)
        self.assertLess(abs(np.nanmean(s[ref])), 0.1)
        self.assertAlmostEqual(np.nanstd(s[ref]), 1.0, delta=0.15)
        self.assertLess(np.nanmin(s[(YRS == 2003)]), -2.0)

    def test_levels_order(self):
        for idx in ("swi", "sswi"):
            lv = dr.indicators(series(), YRS, MON, idx, "niveau", (1976, 2025), 3, 20, 12, [2, 10, 50])
            self.assertGreaterEqual(lv[2], lv[10])       # niveau plus bas pour une période de retour plus longue
            self.assertGreaterEqual(lv[10], lv[50])
            for ind in ("intensite", "variation"):
                v = dr.indicators(series(), YRS, MON, idx, ind, (1976, 2025), 3, 20, 12, [2, 10, 50])
                self.assertLessEqual(v[2], v[10])
                self.assertLessEqual(v[10], v[50])

    def test_variation_is_drop_after_peak(self):
        s = np.full(24, 0.5)
        s[3], s[9] = 0.9, 0.1
        y = np.repeat([2000, 2001], 12)
        self.assertAlmostEqual(dr.annual_variation(s, y, [2000], 12)[0], 0.8)
        s2 = s.copy()
        s2[3], s2[9] = 0.1, 0.9        # le bas vient avant le haut : pas de chute de 0,8
        self.assertLess(dr.annual_variation(s2, y, [2000], 12)[0], 0.5)

    def test_too_short(self):
        self.assertEqual(dr.return_levels(np.arange(10.0), "niveau", [10]), {10: None})


class TestSusceptibility(unittest.TestCase):
    def test_clay_classes(self):
        self.assertEqual([dr.clay_class(c) for c in (10, 20, 30, 45)], [0, 1, 2, 3])
        self.assertIsNone(dr.clay_class(None))

    def test_weights(self):
        w = dr.depth_weights(dr.OL_DEPTHS)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertNotIn("b200", w)
        sg = dr.sg_weights(["clay_0-5cm_mean", "clay_60-100cm_mean", "clay_100-200cm_mean"])
        self.assertAlmostEqual(sum(sg.values()), 1.0)
        self.assertNotIn("clay_100-200cm_mean", sg)

    def test_ref_years_choice(self):
        self.assertEqual(dr.REF_YEARS, 75)
        self.assertIn(250, dr.rf.RETURN_PERIODS)

    def test_brgm_text(self):
        self.assertEqual([dr.brgm_class(t) for t in ("Exposition forte", "exposition moyenne", "Exposition faible", "a priori nulle", "", None)],
                         [3, 2, 1, 0, None, None])

    def test_calibrate(self):
        rng = np.random.default_rng(1)
        b = rng.integers(0, 4, 400).astype(float)
        c = 10 + 12 * b + rng.normal(0, 4, 400)
        r = dr.calibrate(c, b)
        self.assertGreater(r["spearman"], 0.7)
        self.assertGreater(r["auc"], 0.85)
        self.assertEqual(len(r["seuils_apparies"]), 3)
        self.assertLess(r["seuils_apparies"][0], r["seuils_apparies"][2])
        self.assertIn("erreur", dr.calibrate(np.array([1.0, 2.0]), np.array([0.0, 1.0])))


class TestEstimate(unittest.TestCase):
    def _run(self, **kw):
        d = pd.DataFrame({"lat": [43.0, -10.0, 44.0, "x"], "lon": [1.0, 1.0, 1.0, 1]})
        times = [int(pd.Timestamp(year=int(y), month=int(m), day=1, tz="UTC").timestamp() * 1000) for y, m in zip(YRS, MON)]

        def fake_series(ee, pts, layers, y0, y1):
            out = {}
            for k, lo, la in pts:
                out[k] = np.full(len(YRS), np.nan) if la < 0 else (np.full(len(YRS), 0.3) if la > 43.5 else series())
            return times, out

        def fake_static(ee, pts, layers, ok, r, *a, **k):
            return {k: {"clay_ol": 45.0, "clay_sg": 35.0, "slope": 8.0, "tree": 0.3} for k, _, _ in pts}
        with mock.patch.object(dr.ch, "init_ee"), mock.patch.object(dr.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(dr, "_static_layers", return_value=(None, {"clay_ol": True, "clay_sg": True, "slope": True})), \
                mock.patch.object(dr, "_fetch_series", side_effect=fake_series), mock.patch.object(dr, "_fetch_static", side_effect=fake_static):
            return dr.estimate(d, "lat", "lon", "p", {"x": 1}, kw.pop("indexes", ["swi", "sswi"]), kw.pop("inds", ["niveau", "variation"]), [10, 50], **kw)

    def test_columns_and_status(self):
        out, s = self._run()
        self.assertEqual(out[dr.STATUS].iloc[0], "ok")
        self.assertTrue(out[dr.STATUS].iloc[1].startswith("hors terre"))
        self.assertTrue(out[dr.STATUS].iloc[2].startswith("série constante"))
        self.assertEqual(out[dr.STATUS].iloc[3], "coordonnées invalides")
        for c in (dr.col("niveau", "swi", 10), dr.col("variation", "sswi", 50), dr.COLS["aggr"]):
            self.assertIn(c, out.columns)
        self.assertEqual(out[dr.COLS["clay_cls"]].iloc[0], 3)
        self.assertEqual(out[dr.COLS["aggr"]].iloc[0], out[dr.COLS["tree_f"]].iloc[0] + out[dr.COLS["slope_f"]].iloc[0])
        self.assertIn(out[dr.COLS["tree_f"]].iloc[0], (0, 1))
        self.assertEqual(s["hors_terre"], 1)

    def test_clay_source_mean(self):
        out, _ = self._run(clay_source="mean")
        self.assertEqual(out[dr.COLS["clay"]].iloc[0], 40.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            self._run(depth="x")
        with self.assertRaises(ValueError):
            self._run(k=5)
        with self.assertRaises(ValueError):
            self._run(indexes=[])


class TestScale(unittest.TestCase):
    def test_series_once_per_cell_static_per_point(self):
        n = 300
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"lat": 43.0 + rng.uniform(0, 0.08, n), "lon": 1.0 + rng.uniform(0, 0.08, n)})     # 300 bâtiments dans une même maille de 0,1°
        times = [int(pd.Timestamp(year=int(y), month=int(m), day=1, tz="UTC").timestamp() * 1000) for y, m in zip(YRS, MON)]
        calls = {"series": 0, "static": 0}

        def fake_series(ee, pts, layers, y0, y1):
            calls["series"] += len(pts)
            return times, {k: series() for k, _, _ in pts}

        def fake_static(ee, pts, layers, ok, r, *a, **k):
            calls["static"] += len(pts)
            return {k: {"clay_ol": 10.0 + la, "clay_sg": 30.0, "slope": 1.0, "tree": 0.0} for k, lo, la in pts}
        with mock.patch.object(dr.ch, "init_ee"), mock.patch.object(dr.ch, "_ee", return_value=mock.MagicMock()), \
                mock.patch.object(dr, "_static_layers", return_value=(None, {"clay_ol": True, "clay_sg": True, "slope": True})), \
                mock.patch.object(dr, "_fetch_series", side_effect=fake_series), mock.patch.object(dr, "_fetch_static", side_effect=fake_static), \
                mock.patch.object(dr, "era5_cells", return_value=(["1_1"] * n, "test")):
            out, s = dr.estimate(d, "lat", "lon", "p", {"x": 1}, ["sswi"], ["niveau"], [10])
        self.assertEqual(calls["series"], 1)                      # une seule série lue pour la maille
        self.assertEqual(calls["static"], n)                      # terrain lu pour chaque bâtiment
        self.assertEqual(s["pixels_uniques"], 1)
        self.assertGreater(out[dr.COLS["clay_ol"]].nunique(), 250)    # argile propre à chaque point
        self.assertEqual(out[dr.col("niveau", "sswi", 10)].nunique(), 1)
        self.assertTrue((out[dr.STATUS] == "ok").all())


class TestNationalCalibration(unittest.TestCase):
    def test_sample_bounds(self):
        d = dr.france_sample(200)
        self.assertTrue(d["lat"].between(41.3, 51.1).all() and d["lon"].between(-5.2, 9.6).all())

    def test_build_and_thresholds(self):
        rng = np.random.default_rng(3)
        b = rng.integers(0, 4, 600).astype(float)
        ol = 10 + 12 * b + rng.normal(0, 4, 600)
        sg_ = 12 + 10 * b + rng.normal(0, 5, 600)
        cal = dr.build_calibration(ol, sg_, b, "2026-12-01")
        self.assertEqual(cal["n"], 600)
        thr, origin = dr.thresholds_for("ol", cal)
        self.assertTrue(thr[0] < thr[1] < thr[2])
        self.assertIn("BRGM", origin)
        self.assertEqual(dr.thresholds_for("ol", {})[0], dr.CLAY_THRESHOLDS)
        self.assertEqual(dr.thresholds_for("sg", {"sources": {"sg": {"seuils": [30, 20, 10]}}})[0], dr.CLAY_THRESHOLDS)
        self.assertIn("erreur", dr.build_calibration(ol[:5], sg_[:5], b[:5])["sources"]["ol"])

    def test_france_random_fallback(self):
        with mock.patch.object(dr.ch, "init_ee"), mock.patch.object(dr.ch, "_ee", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                dr.france_random("p", {"x": 1}, 10)
        ee = mock.MagicMock()
        ee.FeatureCollection.randomPoints.return_value.getInfo.side_effect = RuntimeError("asset absent")
        with mock.patch.object(dr.ch, "init_ee"), mock.patch.object(dr.ch, "_ee", return_value=ee):
            d, origin = dr.france_random("p", {"x": 1}, 100)
        self.assertIn("repli", origin)
        self.assertEqual(len(d), 250)

    def test_france_random_polygon(self):
        ee = mock.MagicMock()
        ee.FeatureCollection.randomPoints.return_value.getInfo.return_value = {"features": [{"geometry": {"coordinates": [2.0 + i / 100, 47.0]}} for i in range(100)]}
        with mock.patch.object(dr.ch, "init_ee"), mock.patch.object(dr.ch, "_ee", return_value=ee):
            d, origin = dr.france_random("p", {"x": 1}, 100)
        self.assertIn("LSIB", origin)
        self.assertEqual(list(d.columns), ["lat", "lon"])

    def test_brgm_codes_and_summary(self):
        self.assertEqual(dr.brgm_class("2"), 2)
        self.assertEqual(dr.brgm_class("Exposition moyenne"), 2)
        self.assertIsNone(dr.brgm_class("Zone inconnue"))
        enr = pd.DataFrame({"gr_argiles": ["Exposition forte", None], "gr_statut": ["ok", "échec"]})
        rows = dr.georisques_summary(enr, {"interroges": 2, "erreurs": {"argiles: HTTP 429": 1}, "chemins": {}})
        self.assertTrue(any("429" in r["valeur"] for r in rows))
        self.assertTrue(any("classe 3" in r["valeur"] for r in rows))

    def test_rga_arcgis(self):
        from catmap import georisques as gr
        self.assertEqual(gr.rga_text({"features": [{"attributes": {"ALEA": "Moyen", "NIVEAU": 2}}, {"attributes": {"ALEA": "Faible", "NIVEAU": 1}}]})[0], "Exposition moyenne")
        self.assertEqual(gr.rga_text({"features": [{"attributes": {"ALEA": "Fort"}}]})[0], "Exposition forte")
        self.assertIn("nulle", gr.rga_text({"features": []})[0])
        self.assertIn("erreur", gr.rga_text({"error": {"message": "boom"}})[1])
        with mock.patch.object(gr, "_get", return_value=({"features": [{"attributes": {"ALEA": "Fort"}}]}, "", 200)):
            v, e, _ = gr.query_dataset(gr.BY_KEY["argiles"], 43.4, 1.3, 1000)
        self.assertEqual(v, {"gr_argiles": "Exposition forte"})
        self.assertEqual(dr.brgm_class(v["gr_argiles"]), 3)
        self.assertEqual(dr.brgm_class("Exposition nulle (hors zones cartographiées)"), 0)

    def test_rga_fallback_2020(self):
        from catmap import georisques as gr
        gr.RGA_STATE.update(fails=0, fallback=False, stats={})
        def fake(url, params, session, limiter):
            if "_2026" in url:
                return None, "chemin introuvable (HTTP 404)", 404
            return {"features": [{"attributes": {"ALEA": "Faible"}}]}, "", 200
        ds = gr.BY_KEY["argiles"]
        with mock.patch.object(gr, "_get", side_effect=fake):
            for _ in range(gr.RGA_MAX_FAIL):
                v, e, _p = gr.query_dataset(ds, 43.4, 1.3, 1000)
                self.assertEqual(v, {})
                self.assertIn("2026", e)
            v, e, _p = gr.query_dataset(ds, 43.4, 1.3, 1000)
        self.assertEqual(v["gr_argiles"], "Exposition faible")
        self.assertEqual(gr.RGA_STATE["stats"], {"2020": 1})

    def test_rga_2026_empty_is_not_failure(self):
        from catmap import georisques as gr
        gr.RGA_STATE.update(fails=0, fallback=False, stats={})
        with mock.patch.object(gr, "_get", return_value=({"features": []}, "", 200)):
            for _ in range(5):
                v, e, _p = gr.query_dataset(gr.BY_KEY["argiles"], 48.0, 2.0, 1000)
                self.assertIn("nulle", v["gr_argiles"])
        self.assertFalse(gr.RGA_STATE["fallback"])
        self.assertEqual(gr.RGA_STATE["stats"], {"2026": 5})

    def test_drought_by_cell(self):
        pts = pd.DataFrame({"lat": [48.0, 48.01, 48.5], "lon": [2.0, 2.01, 2.5], "classe": [1, 2, 3]})
        calls = []
        def fake_est(reps, *a, **k):
            calls.append(len(reps))
            r = reps.copy()
            for ind in dr.INDICATORS:
                for idx in dr.INDEXES:
                    for T in dr.rf.RETURN_PERIODS:
                        r[dr.col(ind, idx, T)] = float(len(calls)) + T
            r[dr.STATUS] = "ok"
            return r, {"echecs": 0}
        with mock.patch.object(dr, "estimate", side_effect=fake_est), mock.patch.object(dr, "era5_cells", return_value=(["a", "a", "b"], "test")):
            out, s = dr.drought_by_cell(pts, None, None)
            self.assertEqual(calls, [2])                         # 2 mailles pour 3 points
            self.assertEqual(s["points_avec_secheresse"], 3)
            self.assertEqual(out[dr.col("niveau", "sswi", 10)].nunique(), 1)
            out2, s2 = dr.drought_by_cell(out, None, None)       # déjà calculé : aucun nouvel appel
            self.assertEqual(calls, [2]); self.assertEqual(s2["cellules_calculees"], 0)

    def test_calibration_paths(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            new, old = Path(t) / "drought" / "c.json", Path(t) / "c.json"
            new.parent.mkdir()
            old.write_text(json.dumps({"n": 1}))
            with mock.patch.object(dr, "CALIB_FILE", new), mock.patch.object(dr, "CALIB_LEGACY", old):
                self.assertEqual(dr.load_calibration()["n"], 1)          # repli sur l'ancien emplacement
                new.write_text(json.dumps({"n": 2}))
                self.assertEqual(dr.load_calibration()["n"], 2)          # le nouveau prime

    def test_missing_file(self):
        self.assertEqual(dr.load_calibration(dr.Path("/nonexistent/x.json")), {})


if __name__ == "__main__":
    unittest.main()


class TestSources(unittest.TestCase):
    def test_sources_and_refs(self):
        from catmap import references as rf_
        self.assertIn("gem15", dr.SLOPE_SOURCES)
        self.assertIn("meta", dr.TREE_SOURCES)
        self.assertEqual(list(dr.CANOPY_H), sorted(dr.CANOPY_H))
        self.assertIn("Batchu", rf_.refs_themes(("Pente", ["gem15"])))
        self.assertIn("Tolan", rf_.refs_themes(("Arbres", ["meta_canopy"])))
