import unittest

import numpy as np
import pandas as pd

from catmap import damage as dmg
from catmap import globalrisk as gr


class T(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"lat": [48.0, 43.0, 10.0], "long": [2.0, 5.0, 20.0],
                                "vent_RP10_gust": [20.0, 30.0, np.nan], "vent_RP100_gust": [30.0, 40.0, np.nan],
                                "seisme_RP475_pga": [0.05, 0.2, 0.4],
                                "debordement_RP100_raw": [0.0, 0.6, 2.0], "debordement_RP100_croise": [0.1, 0.7, 2.5],
                                "debordement_RP10_raw": [0.0, 0.1, 1.0],
                                "ruissellement_susc_classe": [1, 3, 5]})

    def test_detect(self):
        d = gr.detect(self.df)
        self.assertEqual(set(d), {"vent", "seisme", "debordement", "ruissellement"})
        self.assertEqual(d["debordement"]["rps"][100], "debordement_RP100_croise")      # préférence croisé > raw
        self.assertEqual(d["debordement"]["rps"][10], "debordement_RP10_raw")
        self.assertEqual(d["ruissellement"]["fixed"], "ruissellement_susc_classe")

    def test_levels(self):
        lv = gr.level_from_edges([0.0, 0.2, 0.5, 5.0, np.nan], (0.2, 0.5, 1.0))
        self.assertEqual(list(lv[:4]), [0, 1, 2, 3])
        self.assertTrue(np.isnan(lv[4]))

    def test_interp(self):
        s = {10: np.array([20.0]), 100: np.array([30.0])}
        self.assertAlmostEqual(float(gr.interp_rp(s, 10)[0]), 20.0)
        mid = float(gr.interp_rp(s, np.sqrt(1000.0))[0])             # milieu en ln(T) de 10 et 100
        self.assertAlmostEqual(mid, 25.0, places=6)
        self.assertTrue(np.isnan(gr.interp_rp(s, 200)[0]))           # pas d'extrapolation
        self.assertTrue(np.isnan(gr.interp_rp(s, 5)[0]))

    def test_aal(self):
        p = gr.aal({10: np.array([0.0]), 100: np.array([0.1])})
        self.assertAlmostEqual(float(p[0]), 0.5 * (0.1 + 0.0) * (0.1 - 0.01), places=9)

    def test_analyse(self):
        cfg = gr.Config(curves={"vent": dmg.emanuel_curve(), "debordement": dmg.Curve([0, 1, 3], [0, 0.3, 0.8])}, rps=(10, 100, 475, 1000))
        out, s = gr.analyse(self.df, cfg)
        self.assertIn("seisme", s["sans_courbe"])
        self.assertEqual(list(out["analyse_vent_RP100_niveau_A"].iloc[:2]), [2, 3])     # 30 m/s ≥ 28 ; 40 ≥ 35
        self.assertTrue(np.isnan(out["analyse_vent_RP100_niveau_A"].iloc[2]))
        self.assertEqual(float(out["analyse_seisme_RP475_niveau_A"].iloc[1]), 2)          # 0,2 g
        self.assertTrue(out["analyse_seisme_RP1000_intensite"].isna().all())               # hors intervalle : NaN
        self.assertNotIn("analyse_seisme_RP475_niveau_B", out.columns)                     # pas de courbe
        self.assertIn("analyse_debordement_RP100_niveau_B", out.columns)
        self.assertIn("analyse_moyen_RP100_niveau_A", out.columns)
        m = out["analyse_moyen_RP100_niveau_A"].iloc[1]
        parts = [out[f"analyse_{k}_RP100_niveau_A"].iloc[1] for k in ("vent", "debordement", "ruissellement")]
        self.assertAlmostEqual(m, float(np.mean(parts)))
        mx = out["analyse_max_RP100_niveau_A"].iloc[1]
        self.assertEqual(mx, max(parts))
        self.assertIn("analyse_vent_PAM_taux", out.columns)
        r = gr.radar_values(out, ["vent", "debordement"], 100, "A")
        self.assertAlmostEqual(r["vent"], float(out["analyse_vent_RP100_niveau_A"].mean()))

    def test_merge(self):
        base = pd.DataFrame({"lat": [1.0, 2.0], "long": [3.0, 4.0], "x": [1, 2]})
        extra = pd.DataFrame({"lat_f": [2.0, 1.0], "lon_f": [4.0, 3.0], "seisme_RP475_pga": [0.2, 0.1], "autre": [9, 9]})
        out, new = gr.merge_columns(base, extra, "lat", "long", "lat_f", "lon_f")
        self.assertEqual(new, ["seisme_RP475_pga"])
        self.assertEqual(list(out["seisme_RP475_pga"]), [0.1, 0.2])

    def test_table_curve(self):
        c = gr.table_curve([0, 1, 2], [0, 0.5, 1])
        self.assertAlmostEqual(float(c.at(np.array([0.5]))[0]), 0.25)

    def test_defaults_and_classes(self):
        h = gr.HAZARDS["vent"]
        self.assertEqual(gr.default_edges(h, None), (20.0, 28.0, 35.0))
        self.assertEqual(gr.default_edges(h, "Beaufort"), (25.0, 29.0, 33.0))
        self.assertEqual(gr.default_edges(h, "inconnu"), (20.0, 28.0, 35.0))
        e6 = gr.default_edges(h, None, 6)
        self.assertEqual(len(e6), 5)
        self.assertAlmostEqual(e6[0], 20.0)
        self.assertAlmostEqual(e6[-1], 35.0)
        self.assertEqual(len(gr.default_ratio_edges(3)), 2)
        self.assertEqual(gr.default_ratio_edges(4), gr.RATIO_EDGES_DEFAULT)

    def test_n_classes(self):
        df = pd.DataFrame({"vent_RP100_gust": [10.0, 22.0, 30.0, 50.0]})
        cfg = gr.Config(rps=(100,), n_classes=3, edges={"vent": (20.0, 40.0)})
        out, _ = gr.analyse(df, cfg)
        self.assertEqual(list(out["analyse_vent_RP100_niveau_A"]), [0, 1, 1, 2])

    def test_colors(self):
        self.assertEqual(gr.level_color(0), "#2e7d32")
        self.assertEqual(gr.level_color(3), "#c62828")
        self.assertEqual(gr.level_color(np.nan), "#9e9e9e")
        self.assertEqual(gr.level_color(0, 6), "#2e7d32")
        self.assertEqual(gr.level_color(5, 6), "#c62828")
        self.assertEqual(gr.level_label(1, 6), "niveau 1 / 5")

    def test_adopt(self):
        base = pd.DataFrame({"lat": [1.0, 2.0]})
        res = pd.DataFrame({"lat": [1.0, 2.0], "seisme_RP475_pga": [0.1, 0.2], "seisme_statut": ["ok", "ok"], "autre": [1, 2]})
        t = gr.adopt_columns(base, res)
        self.assertEqual(sorted(t), ["seisme_RP475_pga", "seisme_statut"])
        self.assertNotIn("autre", base.columns)
        self.assertEqual(gr.adopt_columns(base, res.iloc[:1]), [])
        b2 = pd.DataFrame({"lat": [1.0, 2.0]})
        self.assertEqual(gr.adopt_columns(b2, pd.DataFrame({"vent_RP10_gust": [np.nan, np.nan]})), [])

    def test_no_curve_hazards(self):
        for k in ("rga", "ruissellement"):
            self.assertEqual(gr.HAZARDS[k].curve_kind, "none")


if __name__ == "__main__":
    unittest.main()
