import tempfile
import unittest
from pathlib import Path

from catmap import gustcache as gc


class Resp:
    def __init__(self, code, js=None, content=b""):
        self.status_code, self._js, self.content = code, js or {}, content

    def json(self):
        return self._js


class FakeSession:
    """Simule l'API contents de GitHub : un dictionnaire chemin -> (sha, octets)."""

    def __init__(self, conflict_once=False):
        self.files, self.calls, self.conflict_once = {}, [], conflict_once

    def get(self, url, headers=None, params=None, timeout=0):
        path = url.split("/contents/")[1]
        self.calls.append(("GET", path))
        if path not in self.files:
            return Resp(404, {"message": "Not Found"})
        sha, data = self.files[path]
        return Resp(200, {"sha": sha}, data)

    def put(self, url, headers=None, json=None, timeout=0):
        import base64
        path = url.split("/contents/")[1]
        self.calls.append(("PUT", path))
        if self.conflict_once:
            self.conflict_once = False
            return Resp(409, {"message": "conflict"})
        if path in self.files and json.get("sha") != self.files[path][0]:
            return Resp(422, {"message": "sha mismatch"})
        self.files[path] = (f"sha{len(self.calls)}", base64.b64decode(json["content"]))
        return Resp(201 if path not in self.files else 200)


class T(unittest.TestCase):
    def test_roundtrip_and_tile(self):
        rec = {(48.25, 2.0): (30.0, 3.0, -0.1, 80, 1940, 2025), (-33.5, -70.75): (25.0, 2.0, 0.05, 80, 1940, 2025)}
        self.assertEqual(gc.decode(gc.encode(rec)).keys(), rec.keys())
        back = gc.decode(gc.encode(rec))[(48.25, 2.0)]
        self.assertAlmostEqual(back[0], 30.0, 4)
        self.assertEqual(back[3:6], (80, 1940, 2025))
        self.assertTrue(back[6] != back[6])                           # p98 absent : NaN
        rec2 = {(48.25, 2.0): (30.0, 3.0, -0.1, 80, 1940, 2025, 21.5)}
        self.assertAlmostEqual(gc.decode(gc.encode(rec2))[(48.25, 2.0)][6], 21.5, 4)
        self.assertEqual(gc.tile_of((48.25, 2.0)), "gust/t_+40_+000.npz")
        self.assertEqual(gc.tile_of((-33.5, -70.75)), "gust/t_-40_-080.npz")

    def test_cache_flush_merges_remote(self):
        with tempfile.TemporaryDirectory() as d:
            st = gc.LocalStore(Path(d))
            a, b = gc.Cache(st), gc.Cache(st)
            a.put((48.25, 2.0), 30, 3, -0.1, 80, 1940, 2025)
            b.put((48.5, 2.25), 31, 3, -0.1, 80, 1940, 2025)
            self.assertEqual(a.flush(), 1)
            self.assertEqual(b.flush(), 1)                           # fusion : la maille de a n'est pas perdue
            c = gc.Cache(st)
            self.assertIsNotNone(c.lookup((48.25, 2.0)))
            self.assertIsNotNone(c.lookup((48.5, 2.25)))
            self.assertIsNone(c.lookup((10.0, 10.0)))

    def test_flush_error_keeps_dirty(self):
        class Bad(gc.LocalStore):
            def put(self, *a, **k):
                raise RuntimeError("HTTP 403")
        c = gc.Cache(Bad(Path(tempfile.gettempdir()) / "x_bad"))
        c.put((1.0, 1.0), 1, 1, 0, 40, 1940, 2025)
        self.assertEqual(c.flush(), 0)
        self.assertIn("403", c.last_error)
        self.assertTrue(c.dirty)

    def test_github_store(self):
        s = FakeSession()
        g = gc.GitHubStore("me/cache", "secret-token", "main", s)
        self.assertIsNone(g.get("gust/a.npz"))
        g.put("gust/a.npz", b"1")
        self.assertEqual(g.get("gust/a.npz"), b"1")
        g.put("gust/a.npz", b"22")                                    # mise à jour : sha relu
        self.assertEqual(g.get("gust/a.npz"), b"22")
        s2 = FakeSession(conflict_once=True)
        gc.GitHubStore("me/cache", "t", session=s2).put("gust/b.npz", b"x")
        self.assertIn("gust/b.npz", s2.files)                         # nouvelle tentative après conflit

    def test_github_error_hides_token(self):
        class S403(FakeSession):
            def put(self, *a, **k):
                return Resp(403, {"message": "Resource not accessible"})
        c = gc.Cache(gc.GitHubStore("me/cache", "TOPSECRET", session=S403()))
        msg = c.selftest()
        self.assertIn("échec", msg)
        self.assertNotIn("TOPSECRET", msg)

    def test_from_secrets(self):
        c = gc.from_secrets({"GUST_CACHE_REPO": "me/cache", "GUST_CACHE_TOKEN": "t"}, {}, FakeSession())
        self.assertTrue(c.persistent)
        c2 = gc.from_secrets({}, {})
        self.assertFalse(c2.persistent)


if __name__ == "__main__":
    unittest.main()


class TestCheckNoCds:
    def test_check_and_read_error(self):
        from catmap import gustcache as g

        class Boom:
            kind = "x"; persistent = False
            def get(self, p): raise RuntimeError("HTTP 403")
            def put(self, *a, **k): pass
        c = g.Cache(g.LocalStore(__import__("tempfile").mkdtemp()))
        c.put((48.5, 2.25), 1, 2, 0.1, 80, 1940, 2024)
        c.flush()
        r = c.check([(48.5, 2.25), (49.0, 3.0), None])
        assert r["cache"] == [(48.5, 2.25)] and r["absentes"] == [(49.0, 3.0)] and not r["erreur_lecture"]
        b = g.Cache(Boom())
        r2 = b.check([(48.5, 2.25)])
        assert r2["erreur_lecture"] == [(48.5, 2.25)] and b.last_error
        b.put((48.5, 2.25), 1, 2, 0.1, 80, 1940, 2024)               # une tuile illisible ne fait pas perdre l'écriture
        assert b.lookup((48.5, 2.25)) is not None
