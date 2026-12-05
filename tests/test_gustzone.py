import time
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from catmap import gustcache as gc
from catmap import gustzone as gz
from catmap import wind


class MemStore:
    persistent = True
    kind = "mémoire"

    def __init__(self):
        self.data = {}

    def get(self, p):
        return self.data.get(p)

    def put(self, p, d, m=""):
        self.data[p] = d


def daily():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1940-01-01", "2025-12-31", freq="D")
    return pd.Series((12 + rng.gumbel(0, 1.5, len(idx))).astype("float32"), index=idx)


class T(unittest.TestCase):
    def test_grid(self):
        g = gz.grid((48.0, 2.0, 48.5, 2.5))
        self.assertEqual(sorted(set(g)), sorted({(la, lo) for la in (48.0, 48.25, 48.5) for lo in (2.0, 2.25, 2.5)}))
        a = gz.grid((-10.0, 175.0, 10.0, -175.0))            # antiméridien
        self.assertIn((0.0, 179.75), a)
        self.assertIn((0.0, -180.0), a)

    def test_run_skips_cached_and_flushes(self):
        store = MemStore()
        cache = gc.Cache(store)
        cache.put((48.5, 2.25), 30, 3, -0.1, 80, 1940, 2025)
        cells = [(48.5, 2.25), (48.75, 2.25), (49.0, 2.25), (49.25, 2.25)]
        calls = []

        def ens(cs, y0, y1, client, budget_s=0):
            calls.append(cs[0])
            return {"done": [cs[0]], "pending": [], "errors": {}, "queue_full": False}
        with mock.patch.object(wind, "ensure_cells", ens), mock.patch.object(wind, "load_daily", return_value=daily()):
            r = gz.run(cells, None, cache, step=50, sleep=lambda s: None)
        self.assertEqual(r["sautees"], 1)
        self.assertEqual(r["calculees"], 3)
        self.assertEqual(calls, cells[1:])
        self.assertFalse(cache.dirty)
        self.assertIsNotNone(gc.Cache(store).lookup((49.25, 2.25)))

    def test_queue_full_retry_then_stop(self):
        cache = gc.Cache(MemStore())
        seq = [{"done": [], "pending": [(48.5, 2.25)], "errors": {}, "queue_full": True},
               {"done": [(48.5, 2.25)], "pending": [], "errors": {}, "queue_full": False}]
        waits = []
        with mock.patch.object(wind, "ensure_cells", side_effect=seq), mock.patch.object(wind, "load_daily", return_value=daily()):
            r = gz.run([(48.5, 2.25)], None, cache, sleep=waits.append, retry_wait_s=5)
        self.assertEqual((r["calculees"], waits), (1, [5]))
        with mock.patch.object(wind, "ensure_cells", return_value={"done": [], "pending": [(1.0, 1.0)], "errors": {}, "queue_full": True}):
            r2 = gz.run([(1.0, 1.0)], None, gc.Cache(MemStore()), sleep=lambda s: None, max_retries=2)
        self.assertEqual(r2["restantes"], 1)

    def test_error_counted_and_continue(self):
        cache = gc.Cache(MemStore())
        res = [{"done": [], "pending": [], "errors": {(1.0, 1.0): "HTTP 500"}, "queue_full": False},
               {"done": [(2.0, 2.0)], "pending": [], "errors": {}, "queue_full": False}]
        with mock.patch.object(wind, "ensure_cells", side_effect=res), mock.patch.object(wind, "load_daily", return_value=daily()):
            r = gz.run([(1.0, 1.0), (2.0, 2.0)], None, cache, sleep=lambda s: None)
        self.assertEqual((r["echecs"], r["calculees"]), (1, 1))

    def test_land_cells_with_fake_ee(self):
        class Fake:
            def __init__(self, items=None):
                self.items = items
            def filterBounds(self, g):
                return self
            def getInfo(self):
                return {"features": [{"properties": {"i": i}} for i in range(0, len(self.items), 2)]}
        class EE:
            class Geometry:
                @staticmethod
                def Rectangle(*a, **k):
                    return object()
                @staticmethod
                def Point(*a):
                    return a
            class Feature:
                def __init__(self, g, p):
                    self.p = p
            class Filter:
                @staticmethod
                def inList(*a):
                    return None
            class FeatureCollection:
                def __new__(cls, x):
                    if isinstance(x, list):
                        return Fake(x)
                    reg = mock.MagicMock()
                    reg.filterBounds.return_value = reg
                    reg.filter.return_value = reg
                    reg.geometry.return_value.buffer.return_value = object()
                    return reg
        from catmap import scenario as scn
        cells, trunc = gz.land_cells(EE, scn.Perimeter(bbox=(48.0, 2.0, 48.5, 2.5)), max_cells=3)
        self.assertEqual(len(cells), 3)
        self.assertTrue(trunc)

    def test_background(self):
        cache = gc.Cache(MemStore())
        with mock.patch.object(wind, "ensure_cells", return_value={"done": [(1.0, 1.0)], "pending": [], "errors": {}, "queue_full": False}), \
                mock.patch.object(wind, "load_daily", return_value=daily()):
            self.assertTrue(gz.start([(1.0, 1.0)], None, cache))
            for _ in range(200):
                if not gz.state()["running"]:
                    break
                time.sleep(0.02)
        st = gz.state()
        self.assertFalse(st["running"])
        self.assertTrue(any("Terminé" in l for l in st["lines"]))


if __name__ == "__main__":
    unittest.main()
