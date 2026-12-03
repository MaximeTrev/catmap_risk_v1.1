import unittest
import numpy as np
import pandas as pd
from catmap import rga


def synth(n=4000, seed=0, w_dry=1.0):
    r = np.random.default_rng(seed)
    clay = r.uniform(5, 55, n)
    dry = r.normal(0, 1, n)
    eta = 0.12 * (clay - 30) + w_dry * dry + r.logistic(size=n)
    y = np.searchsorted([-2.0, 0.0, 2.0], eta)
    return pd.DataFrame({"lat": r.uniform(43, 50, n), "lon": r.uniform(-4, 7, n), "clay_ol": clay, "clay_sg": clay + r.normal(0, 2, n), "tree": r.uniform(0, 0.4, n),
                         "slope": r.uniform(0, 12, n), "classe": y, rga_col(): -dry})


def rga_col():
    return "secheresse_niveau_sswi_RP10"


class T(unittest.TestCase):
    def test_gradient(self):
        r = np.random.default_rng(1)
        X = r.normal(size=(300, 2)); y = r.integers(0, 4, 300)
        par = np.array([0.3, -0.2, -1.0, 0.1, -0.3])
        f, g = rga._nll_grad(par, X, y, 4)
        for i in range(len(par)):
            d = np.zeros_like(par); d[i] = 1e-6
            num = (rga._nll_grad(par + d, X, y, 4)[0] - rga._nll_grad(par - d, X, y, 4)[0]) / 2e-6
            self.assertAlmostEqual(g[i], num, places=3)

    def test_recovers_coefficients(self):
        df = synth()
        rep = rga.fit_report(df, "ol", rga_col(), "niveau", "none", "fit", 5.0, 0.1)
        m = rep["model"]
        raw = m["beta"] / m["sd"]
        self.assertAlmostEqual(raw[0], 0.12, delta=0.02)
        self.assertAlmostEqual(raw[1], 1.0, delta=0.15)
        self.assertGreater(rep["cv"]["kappa"], 0.4)
        self.assertGreater(rep["cv"]["kappa"], rep["cv_clay_only"]["kappa"] + 0.02)
        self.assertTrue(any("améliore" in v for v in rep["verdict"]))

    def test_parts_match(self):
        df = synth()
        rep = rga.fit_report(df, "ol", rga_col(), "niveau", "none", "parts", 5.0, 0.1)
        self.assertLess(np.abs(rep["in"]["parts_modele"] - rep["in"]["parts_brgm"]).max(), 0.02)

    def test_no_drought_effect_message(self):
        df = synth(w_dry=0.0)
        rep = rga.fit_report(df, "ol", rga_col(), "niveau", "none", "parts", 5.0, 0.1)
        self.assertTrue(any("n'améliore pas" in v for v in rep["verdict"]))

    def test_flags_in_fit_and_bonus(self):
        df = synth()
        rep = rga.fit_report(df, "mean", rga_col(), "niveau", "fit", "parts", 5.0, 0.1)
        self.assertEqual(rep["names"][-2:], ["pente forte", "arbre à proximité"])
        c = rga.add_bonus(np.array([0, 3, 2, 1.0]), np.array([1, 1, 0, 0]), np.array([1, 1, 1, 0]))
        self.assertEqual(list(np.round(c, 2)), [0.0, 3.5, 2.3, 1.0])

    def test_apply_and_nofit(self):
        df = synth()
        rep = rga.fit_report(df, "ol", rga_col(), "niveau", "none", "parts", 5.0, 0.1)
        out = rga.apply_to_points(df, rep, "niveau", 10, "add", "ol", rga_col(), 5.0, 0.1, "tree", "slope", "clay_ol", "clay_sg")
        self.assertIn("rga_classe_RP10", out); self.assertTrue((out["rga_score_RP10"][out["rga_classe_RP10"] == 0] == 0).all())
        c = rga.nofit_class(np.array([3, 2, np.nan]), np.array([-1.5, -0.2, -3]))
        self.assertEqual(c[0], 3); self.assertEqual(c[1], 0); self.assertTrue(np.isnan(c[2]))

    def test_curve_and_errors(self):
        df = synth()
        rep = rga.fit_report(df, "ol", rga_col(), "niveau", "none", "parts", 5.0, 0.1)
        cu = rga.fit_curve(rep)
        self.assertEqual(len(cu["curves"]), 3)
        self.assertTrue(all(c[-1] > c[0] for c in cu["curves"].values()))
        with self.assertRaises(ValueError):
            rga.fit_report(df.head(20), "ol", rga_col(), "niveau", "none", "parts", 5.0, 0.1)

    def test_file_and_dedupe(self):
        df = synth(50)
        df["cell"] = "1_2"
        d2, n = rga.dedupe(pd.concat([df, df.head(5)], ignore_index=True))
        self.assertEqual((len(d2), n), (50, 5))
        back, cfg = rga.load_points_bytes(rga.save_points_bytes(df))
        self.assertEqual(len(back), 50); self.assertEqual(cfg["depth"], "deep")
        self.assertAlmostEqual(back["clay_ol"].iloc[0], round(df["clay_ol"].iloc[0], 4))


class T2(unittest.TestCase):
    def test_wrong_and_csv(self):
        with self.assertRaises(ValueError) as c:
            rga.load_points_bytes(b'{"methode": "x", "sources": {}, "n": 3}')
        self.assertIn("seuils d'argile", str(c.exception))
        df, _ = rga.load_points_bytes("lat;lon;clay_ol;clay_sg;classe\n48;2;30;31;2\n".encode("utf-8-sig"), "p.csv")
        self.assertTrue(np.isnan(df["tree"][0]) and df["classe"][0] == 2)


if __name__ == "__main__":
    unittest.main()


class TestRisk(unittest.TestCase):
    def test_alea_cross(self):
        a = rga.alea_class([0.0, -1.0, -1.6, -2.5, np.nan])
        self.assertEqual(list(a[:4]), [0, 1, 2, 3])
        self.assertTrue(np.isnan(a[4]))
        c = rga.cross([3, 3, 1, 2], [0, 1, 3, 3])
        self.assertEqual(list(c), [0, 1, 1, 2])

    def test_risk_nofit_and_bonus(self):
        df = pd.DataFrame({"cls": [3, 3, 0]})
        r = rga.risk(df, "nofit", None, "ol", "cls", [-2.5, -0.5, -2.5], "add", [10, 10, 10], [1, 1, 1], 5.0, 0.1)
        self.assertEqual(list(r["classe"]), [3, 0, 0])
        self.assertAlmostEqual(r["score"][0], 3.5)
        self.assertEqual(r["score"][2], 0)
        with self.assertRaises(ValueError):
            rga.susceptibility(df, "fit", None, "ol", "cls")


class TestClayOnlyFit(unittest.TestCase):
    def test_fit_report_clay_only(self):
        rng = np.random.default_rng(5)
        n = 500
        clay = rng.uniform(5, 50, n)
        y = np.clip(np.round((clay - 5) / 15 + rng.normal(0, .5, n)), 0, 3).astype(int)
        df = pd.DataFrame({"lat": rng.uniform(43, 48, n), "lon": rng.uniform(-1, 5, n), "clay_ol": clay, "clay_sg": clay, "tree": 0.0, "slope": 0.0, "classe": y})
        rep = rga.fit_report(df, "ol", None, "niveau", "none", "parts", 5.0, 0.1)
        self.assertTrue(rep["verdict"])
        su = rga.susceptibility(df, "fit", rep, "ol", None)
        self.assertEqual(len(su), n)
        self.assertGreater(np.corrcoef(su, y)[0, 1], 0.5)


class TestAggrChoice(unittest.TestCase):
    def test_choices(self):
        df = pd.DataFrame({"cls": [3]})
        sc = {a: rga.risk(df, "nofit", None, "ol", "cls", [-2.5], a, [10], [1], 5.0, 0.1)["score"][0] for a in ("none", "slope", "tree", "both")}
        self.assertEqual(sc["none"], 3)
        self.assertAlmostEqual(sc["slope"], 3.2)
        self.assertAlmostEqual(sc["tree"], 3.3)
        self.assertAlmostEqual(sc["both"], 3.5)
