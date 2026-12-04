import unittest
from datetime import date

import numpy as np
import pandas as pd

from catmap import stormcat as sc

CSV = """SID,SEASON,NUMBER,BASIN,SUBBASIN,NAME,ISO_TIME,NATURE,LAT,LON,WMO_WIND,WMO_PRES,USA_WIND,USA_PRES,TRACK_TYPE
 ,Year, ,, , ,,, degrees_north,degrees_east,kts,mb,kt,mb,
2024001N10300,2024,1,NA,MM,BERYL,2024-06-30 12:00:00,TS,12.0,-60.0,100, 950,110,945,main
2024001N10300,2024,1,NA,MM,BERYL,2024-07-05 00:00:00,TS,24.0,-95.0, 60, 990,65,988,main
2024001N10300,2024,1,NA,MM,BERYL,2024-07-05 06:00:00,TS,25.0,-96.0, 60, 990,65,988,spur
2024050S10170,2024,2,SP,MM,NOT_NAMED,2024-02-01 00:00:00,TS,-15.0,179.0, 40, 1000, ,,main
2024050S10170,2024,2,SP,MM,NOT_NAMED,2024-02-03 00:00:00,TS,-17.0,-178.0, 45, 998, ,,main
"""


class T(unittest.TestCase):
    def setUp(self):
        self.p = sc.parse_ncei_csv(CSV)

    def test_parse(self):
        self.assertEqual(len(self.p), 4)                                    # le point « spur » est écarté
        self.assertEqual(self.p["wind"].iloc[0], 110)                       # USA_WIND prioritaire
        self.assertEqual(self.p[self.p["sid"].str.contains("S10170")]["wind"].iloc[0], 40)   # repli sur WMO_WIND
        self.assertIn("SANS NOM", set(self.p["name"]))

    def test_catalogue(self):
        c = sc.catalogue(self.p, date(2024, 6, 29), date(2024, 7, 6))
        self.assertEqual(list(c["nom"]), ["BERYL"])
        self.assertEqual(int(c["catégorie (Saffir-Simpson)"].iloc[0]), 3)
        self.assertEqual(len(sc.catalogue(self.p, date(2024, 1, 1), date(2024, 12, 31))), 2)
        c2 = sc.catalogue(self.p, date(2024, 1, 1), date(2024, 12, 31), bbox=(10, -100, 30, -50))
        self.assertEqual(list(c2["nom"]), ["BERYL"])
        self.assertEqual(len(sc.catalogue(self.p, date(2000, 1, 1), date(2000, 12, 31))), 0)

    def test_suggest_antimeridian(self):
        s = sc.suggest(self.p, "2024050S10170")
        s0, w, n, e = s["bbox"]
        self.assertGreater(w, e)                                            # franchit l'antiméridien
        self.assertTrue(sc.in_box([-16.0], [180.0], s["bbox"])[0])
        self.assertEqual(s["start"], date(2024, 1, 31))

    def test_suggest_regular(self):
        s = sc.suggest(self.p, "2024001N10300", margin_deg=3)
        self.assertEqual(s["bbox"], (9.0, -98.0, 27.0, -57.0))

    def test_missing_columns(self):
        with self.assertRaises(ValueError):
            sc.parse_ncei_csv("A,B\n1,2\nx,y\n")


if __name__ == "__main__":
    unittest.main()
