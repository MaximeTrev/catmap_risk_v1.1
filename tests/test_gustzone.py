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

    def test_parallel_run_with_gate_learns_limit(self):
        import threading
        from catmap import jobs
        store = MemStore()
        cache = gc.Cache(store)
        cells = [(40.0 + i * 0.25, 2.25) for i in range(12)]
        lock = threading.Lock()
        live = {"n": 0, "max": 0}

        def ens(cs, y0, y1, client, budget_s=0):
            with lock:
                live["n"] += 1
                live["max"] = max(live["max"], live["n"])
                over = live["n"] > 2                                # la « file » du faux CDS n'accepte que 2 requêtes simultanées
            import time as _t
            _t.sleep(0.02)
            with lock:
                live["n"] -= 1
            if over:
                return {"done": [], "pending": [cs[0]], "errors": {}, "queue_full": True}
            return {"done": [cs[0]], "pending": [], "errors": {}, "queue_full": False}
        gate = jobs.Gate(limit=4, ceiling=4, probe_after=1000)
        with mock.patch.object(wind, "ensure_cells", ens), mock.patch.object(wind, "load_daily", return_value=daily()):
            r = gz.run(cells, None, cache, step=50, sleep=lambda s: None, workers=4, gate=gate, retry_wait_s=0)
        self.assertEqual(r["calculees"], 12)
        self.assertLessEqual(gate.limit, 3)                          # le plafond a été réduit après une file pleine
        self.assertFalse(cache.dirty)

    def test_time_based_save(self):
        store = MemStore()
        cache = gc.Cache(store)
        flushes = []
        orig = cache.flush
        cache.flush = lambda: (flushes.append(1), orig())[1]
        cells = [(40.0 + i * 0.25, 2.25) for i in range(5)]

        def ens(cs, y0, y1, client, budget_s=0):
            return {"done": [cs[0]], "pending": [], "errors": {}, "queue_full": False}
        with mock.patch.object(wind, "ensure_cells", ens), mock.patch.object(wind, "load_daily", return_value=daily()):
            gz.run(cells, None, cache, step=0, sleep=lambda s: None, save_every_s=1e-9)
        self.assertGreaterEqual(len(flushes), 5)                     # un enregistrement par maille (délai nul) + final

    def test_error_counted_and_continue(self):
        cache = gc.Cache(MemStore())
        res = [{"done": [], "pending": [], "errors": {(1.0, 1.0): "HTTP 500"}, "queue_full": False},
               {"done": [(2.0, 2.0)], "pending": [], "errors": {}, "queue_full": False}]
        with mock.patch.object(wind, "ensure_cells", side_effect=res), mock.patch.object(wind, "load_daily", return_value=daily()):
            r = gz.run([(1.0, 1.0), (2.0, 2.0)], None, cache, sleep=lambda s: None)
        self.assertEqual((r["echecs"], r["calculees"]), (1, 1))

    def test_raster_land_cells(self):
        ee = mock.MagicMock()
        ee.Image.pixelLonLat.return_value.updateMask.return_value.reduceRegion.return_value.getInfo.return_value = {
            "latitude": [48.5, 48.5, 48.5, 60.0, -80.0], "longitude": [2.25, 2.25, 2.5, 2.25, 10.0]}
        cells = gz.raster_land_cells(ee, (48.0, 2.0, 49.0, 3.0), band_deg=10.0)
        self.assertEqual(cells, [(48.5, 2.25), (48.5, 2.5)])         # doublons et mailles hors boîte retirés
        called = ee.Image.pixelLonLat.return_value.updateMask.return_value.reduceRegion.call_count
        self.assertEqual(called, 1)
        w = gz.raster_land_cells(ee, gz.WORLD)
        self.assertEqual(ee.Image.pixelLonLat.return_value.updateMask.return_value.reduceRegion.call_count, 1 + 18)   # 18 bandes de 10°
        self.assertTrue(all(-90 <= c[0] <= 90 for c in w))

    def test_raster_antimeridian_two_parts(self):
        ee = mock.MagicMock()
        rr = ee.Image.pixelLonLat.return_value.updateMask.return_value.reduceRegion
        rr.return_value.getInfo.side_effect = [{"latitude": [-17.0], "longitude": [179.75]}, {"latitude": [-17.0], "longitude": [-179.75]}]
        cells = gz.raster_land_cells(ee, (-20.0, 175.0, -15.0, -175.0))
        self.assertEqual(rr.call_count, 2)
        self.assertEqual(cells, [(-17.0, -179.75), (-17.0, 179.75)])

    def test_continents_cover_every_longitude_and_latitude(self):
        boxes = [v for k, v in gz.CONTINENTS.items() if not k.startswith("Monde")]
        for la, lo in [(78.9, 12.0), (64.0, -22.0), (71.0, -178.0), (65.0, 178.0), (-54.8, -68.3), (-46.0, 170.0), (19.6, -155.5), (-77.8, 166.7), (14.9, -23.6), (38.7, -27.2), (71.3, -25.0), (-49.3, 69.5), (-54.5, 158.9), (-54.4, 3.4), (-54.3, -36.6), (-17.6, -149.4), (-27.1, -109.4), (-25.0, -130.1), (1.9, -157.4), (-17.7, 178.0), (-21.0, -175.0), (-0.7, -90.5), (-37.1, -12.3), (83.6, -30.0), (80.0, 55.0), (-62.0, -58.0), (71.0, -179.5)]:
            self.assertTrue(any(gz._in_box((la, lo), *b) for b in boxes), (la, lo))

    def test_country_path_with_fake_ee(self):
        ee = mock.MagicMock()
        ee.FeatureCollection.return_value.filter.return_value.geometry.return_value.buffer.return_value.bounds.return_value.getInfo.return_value = {
            "coordinates": [[[5.5, 49.4], [6.6, 49.4], [6.6, 50.2], [5.5, 50.2]]]}
        n = []
        ee.FeatureCollection.return_value.filterBounds.return_value.getInfo.return_value = {"features": [{"properties": {"i": 0}}, {"properties": {"i": 3}}]}
        from catmap import scenario as scn
        cells = gz.land_cells(ee, scn.Perimeter(countries=["Luxembourg"]), on_band=lambda a, b: n.append((a, b)))
        self.assertEqual(len(cells), 2)
        self.assertTrue(n)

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
