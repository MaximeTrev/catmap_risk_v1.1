import unittest
from unittest import mock

import pandas as pd

from catmap import geocountry as gc


class FakeEE:
    class Geometry:
        @staticmethod
        def Point(c):
            return tuple(c)

    class Feature:
        def __init__(self, g, props):
            self.g, self.props = g, props

    class Algorithms:
        If = staticmethod(lambda *a: None)

    class Filter:
        pass

    class FeatureCollection:
        def __init__(self, x):
            self.x = x

        def map(self, fn):
            m = mock.MagicMock()
            # pays fictif : longitude < 1 -> « France », sinon « Italy »
            m.getInfo.return_value = {"features": [{"properties": {"i": f.props["i"], "c": "France" if f.g[0] < 1 else "Italy"}} for f in self.x]}
            return m


class FakeEEWithLsib(FakeEE):
    pass


class T(unittest.TestCase):
    def test_names_and_dedup(self):
        class EE(FakeEE):
            class FeatureCollection(FakeEE.FeatureCollection):
                def __init__(self, x):
                    super().__init__(x)
                    if isinstance(x, str):
                        self.x = []
        lat = pd.Series([48.85, 48.851, 41.9, "x", 95.0])
        lon = pd.Series([0.2, 0.201, 12.5, 3.0, 3.0])
        out = gc.country_names(EE, lat, lon)
        self.assertEqual(list(out), ["France", "France", "Italy", "", ""])


if __name__ == "__main__":
    unittest.main()
