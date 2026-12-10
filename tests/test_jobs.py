import threading
import unittest

from catmap import jobs


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class TestRateMeter(unittest.TestCase):
    def test_rates_and_eta(self):
        c = Clock()
        m = jobs.RateMeter(clock=c)
        m.start()
        for _ in range(6):
            c.t += 10
            m.add()
        self.assertAlmostEqual(m.avg_per_min(), 6.0)
        self.assertAlmostEqual(m.per_min(window_s=300), 6.0)
        self.assertAlmostEqual(m.eta_s(12), 120.0)
        c.t += 600                                              # plus aucune fin depuis longtemps : le débit récent tombe à 0
        self.assertEqual(m.per_min(window_s=300), 0.0)
        self.assertIsNotNone(m.eta_s(10))                       # retombe sur la moyenne globale

    def test_empty(self):
        m = jobs.RateMeter()
        self.assertEqual((m.per_min(), m.avg_per_min(), m.eta_s(5)), (0.0, 0.0, None))


class TestGate(unittest.TestCase):
    def test_limit_blocks_and_stop(self):
        g = jobs.Gate(limit=2, ceiling=2)
        self.assertTrue(g.acquire()); self.assertTrue(g.acquire())
        stop = threading.Event()
        stop.set()
        self.assertFalse(g.acquire(stop, poll_s=0.01))           # plein : attente interrompue par l'arrêt
        g.release()
        self.assertTrue(g.acquire())

    def test_queue_full_lowers_then_probes_up(self):
        c = Clock()
        g = jobs.Gate(limit=4, ceiling=4, probe_after=3, clock=c)
        for _ in range(4):
            g.acquire()
        g.queue_full()                                           # 4 en vol dont 1 refusée : 3 acceptées
        self.assertEqual(g.limit, 3)
        for _ in range(4):
            g.release()
        for _ in range(3):
            g.success()
        self.assertEqual(g.limit, 4)                             # remontée d'un cran après 3 succès, jamais au-dessus du plafond
        for _ in range(10):
            g.success()
        self.assertEqual(g.limit, 4)
        self.assertEqual(len(g.snapshot()["events"]), 2)

    def test_never_below_one(self):
        g = jobs.Gate(limit=2, ceiling=2)
        g.acquire(); g.queue_full()
        self.assertEqual(g.limit, 1)

    def test_throughput_table(self):
        c = Clock()
        g = jobs.Gate(limit=2, ceiling=2, clock=c)
        for _ in range(6):
            c.t += 20
            g.success()
        row = g.snapshot()["table"][0]
        self.assertEqual((row["simultanees"], row["fichiers"]), (2, 6))
        self.assertAlmostEqual(row["fichiers_par_min"], 3.0, places=1)

    def test_configure(self):
        g = jobs.Gate(limit=1, ceiling=1)
        g.configure(5)
        self.assertEqual((g.limit, g.ceiling), (5, 5))


class TestGateRegister(unittest.TestCase):
    def test_sum_of_demands(self):
        g = jobs.Gate(limit=1, ceiling=1)
        g.register("a", 3)
        self.assertEqual((g.ceiling, g.limit), (3, 3))
        g.register("b", 3)
        self.assertEqual((g.ceiling, g.limit), (6, 6))
        g.queue_full() if g.in_flight else None
        g.unregister("a")
        self.assertEqual(g.ceiling, 3)
        self.assertLessEqual(g.limit, 3)
        g.unregister("b")
        self.assertEqual((g.ceiling, g.limit), (1, 1))


if __name__ == "__main__":
    unittest.main()


class TestJobRegistry(unittest.TestCase):
    def setUp(self):
        jobs.REGISTRY.clear()

    def test_two_names_run_together_same_name_refused(self):
        ev = threading.Event()

        def slow(j):
            ev.wait(5)
        a, b = jobs.get_job("a"), jobs.get_job("b")
        self.assertTrue(a.start(slow, total=3))
        self.assertFalse(a.start(slow))                           # même nom : refusé
        self.assertTrue(b.start(slow))                            # autre nom : en parallèle
        self.assertEqual(sum(1 for s in jobs.all_states() if s["running"]), 2)
        ev.set()
        for j in (a, b):
            for _ in range(200):
                if not j.state()["running"]:
                    break
                threading.Event().wait(0.01)
        self.assertFalse(a.state()["running"])

    def test_cap_on_active_jobs(self):
        ev = threading.Event()
        started = [jobs.get_job(f"j{i}").start(lambda j: ev.wait(5)) for i in range(jobs.MAX_ACTIVE_JOBS + 1)]
        self.assertEqual(started, [True] * jobs.MAX_ACTIVE_JOBS + [False])
        ev.set()

    def test_error_is_logged_and_job_ends(self):
        def boom(j):
            raise ValueError("x")
        j = jobs.get_job("e")
        j.start(boom)
        for _ in range(200):
            if not j.state()["running"]:
                break
            threading.Event().wait(0.01)
        st = j.state()
        self.assertFalse(st["running"])
        self.assertTrue(any("ValueError" in ln for ln in st["lines"]))
