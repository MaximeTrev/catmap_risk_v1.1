import unittest
from datetime import datetime

import numpy as np

from catmap import eventwind as ew


class T(unittest.TestCase):
    def test_names(self):
        self.assertEqual(ew.asset_name(1999, 3), "era5land_wmax_1999_03")
        self.assertTrue(ew.NAME_RE.match(ew.asset_name(2020, 12)))
        self.assertEqual(ew.DESC_RE.match("catmap_wmax_2020_01").groups(), ("2020", "01"))
        self.assertIsNone(ew.DESC_RE.match("catmap_pmax_2020_p001_b120"))

    def test_plan_and_bounds(self):
        self.assertEqual(len(ew.month_plan(range(1951, 2026))), 900)
        a, b = ew.month_bounds(2020, 12)
        self.assertEqual((a, b), (datetime(2020, 12, 1), datetime(2021, 1, 1)))
        self.assertEqual(ew.month_bounds(2020, 2)[1], datetime(2020, 3, 1))

    def test_complete_years(self):
        names = {ew.asset_name(2000, m) for m in range(1, 13)} | {ew.asset_name(2001, m) for m in range(1, 12)} | {"era5land_gev_t1"}
        self.assertEqual(ew.complete_years(names), [2000])
        self.assertEqual(ew.complete_years(names, [2001]), [])

    def test_store(self):
        self.assertAlmostEqual(ew.from_store(3550), 35.5)
        self.assertIsNone(ew.from_store(None))
        self.assertLess(60.0 * ew.STORE, 32767)                    # 60 m/s tient dans un entier 16 bits signé


if __name__ == "__main__":
    unittest.main()
