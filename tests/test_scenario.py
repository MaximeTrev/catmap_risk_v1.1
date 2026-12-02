import unittest
from datetime import date, timedelta
import numpy as np
from catmap import scenario as sc


class T(unittest.TestCase):
    def test_perimeter(self):
        self.assertTrue(sc.Perimeter().validate())
        self.assertTrue(sc.Perimeter(["FR"], (0, 0, 1, 1)).validate())
        self.assertEqual(sc.Perimeter(bbox=(-60, -180, 80, 180)).validate(), [])           # pas de limite de taille
        self.assertTrue(sc.Perimeter(bbox=(10, 0, 5, 1)).validate())
        m = sc.Perimeter(bbox=(0, 170, 10, -170)).contains([5, 5, 5], [175, -175, 0])      # antiméridien
        self.assertEqual(list(m), [True, True, False])

    def test_period(self):
        with self.assertRaises(ValueError):
            sc.check_period("2024-02-02", "2024-02-01")
        with self.assertRaises(ValueError):
            sc.check_period("2024-02-02", date.today() + timedelta(days=3))
        self.assertEqual(sc.antecedent_window("2024-03-10"), (date(2024, 3, 5), date(2024, 3, 9)))
        self.assertEqual([sc.scs_amc_from_antecedent(v, True) for v in (10, 40, 60)], ["I", "II", "III"])
        self.assertEqual([sc.scs_amc_from_antecedent(v, False) for v in (10, 20, 30)], ["I", "II", "III"])

    def test_dashboard(self):
        t = np.array([1, 1.5, 3, 8, 8, 15, 60, 300, np.nan])
        h = sc.rp_histogram(t)
        self.assertEqual(int(h["mailles"].sum()), 8)
        s = sc.rp_summary(t)
        self.assertEqual((s["classe_haute"], s["mailles_classe_haute"]), ("> 250", 1))
        self.assertAlmostEqual(s["mediane"], 8.0)
        self.assertIn("12.5 %", sc.rp_text(t))
        self.assertIn("Aucune", sc.rp_text([np.nan]))

    def test_ranking(self):
        t = np.array([100, 80, 120, 2, 3, 2, 50])
        c = np.array(["A", "A", "A", "B", "B", "B", "C"], object)
        r = sc.country_ranking(t, c)
        self.assertEqual(list(r["pays"]), ["A", "C", "B"])
        self.assertEqual(r["part ≥ 10 ans (%)"][0], 100.0)
        self.assertIn("Pays : A, B", sc.affected_text(["A", "B"], ["Europe"]))
        self.assertIn("12 pays", sc.affected_text([f"p{i}" for i in range(12)]))


class T3(unittest.TestCase):
    def test_help(self):
        self.assertIn("Aucune référence publiée", sc.RANKING_HELP)
        self.assertIn("log2", sc.RANKING_HELP)


if __name__ == "__main__":
    unittest.main()
