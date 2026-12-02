import math
import unittest
import numpy as np
from catmap import eventrain as er, rainfall as rf


class F:
    """Double NumPy des méthodes d'image utilisées."""
    def __init__(self, a): self.a = np.asarray(a, float)
    @staticmethod
    def v(o): return o.a if isinstance(o, F) else o
    def add(self, o): return F(self.a + self.v(o))
    def subtract(self, o): return F(self.a - self.v(o))
    def multiply(self, o): return F(self.a * self.v(o))
    def divide(self, o): return F(self.a / self.v(o))
    def pow(self, o): return F(np.power(self.a, self.v(o)))
    def exp(self): return F(np.exp(self.a))
    def abs(self): return F(np.abs(self.a))
    def max(self, o): return F(np.maximum(self.a, self.v(o)))
    def clamp(self, lo, hi): return F(np.clip(self.a, lo, hi))
    def lt(self, o): return F(self.a < self.v(o))
    def lte(self, o): return F(self.a <= self.v(o))
    def gt(self, o): return F(self.a > self.v(o))
    def where(self, test, val): return F(np.where(self.v(test).astype(bool), self.v(val), self.a))


class T(unittest.TestCase):
    def test_gamma(self):
        x = np.linspace(-0.5, 0.5, 11)
        g = er.lanczos_gamma(F(x)).a
        self.assertTrue(np.allclose(g, [math.gamma(1 + v) for v in x], rtol=1e-9))

    def test_gev_matches_python(self):
        r = np.random.default_rng(3)
        x = np.sort(r.gumbel(40, 12, (50, 75)), axis=1)
        x[7] = 5.0                                              # maille plate
        w = er.pwm_weights(75)
        bb = [F((x * wi).sum(axis=1)) for wi in w]
        loc, al, k = er.gev_from_pwm(*bb)
        l2, a2, k2 = rf.gev_fit(x)
        self.assertTrue(np.allclose(loc.a, l2, atol=1e-6) and np.allclose(al.a, a2, atol=1e-6) and np.allclose(k.a, k2, atol=1e-5))

    def test_rp_inversion(self):
        r = np.random.default_rng(4)
        x = r.gumbel(40, 12, (30, 75))
        loc, al, k = rf.gev_fit(x)
        for Tt in (2, 10, 100, 250):
            lv = rf.return_level(loc, al, k, Tt)
            back = er.rp_from_gev(F(lv), F(loc), F(al), F(k)).a
            self.assertTrue(np.allclose(back, Tt, rtol=1e-3), (Tt, back[:3]))
        flat = er.rp_from_gev(F([5.0, 6.0]), F([5.0, 5.0]), F([0.0, 0.0]), F([0.0, 0.0])).a
        self.assertEqual(list(flat), [1.0, er.T_MAX])

    def test_weights_and_names(self):
        w = er.pwm_weights(75)
        self.assertAlmostEqual(w[0].sum(), 1.0)
        self.assertEqual(len(er.GEV_BANDS), 15)
        self.assertEqual(len(er.TILES), 12)


if __name__ == "__main__":
    unittest.main()
