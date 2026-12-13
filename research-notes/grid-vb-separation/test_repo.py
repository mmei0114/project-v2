"""Invariants of the deterministic wrapper around the unchanged src/vb.py."""

import unittest
from unittest.mock import patch
from pathlib import Path
from backend import Params, ROOT
from panels import parameters, sample
from repo_pool import partners, average_diagonals, pool
from repo_fit import fit_original, TEST_IDS, PILOT_IDS
from repo_pp import predictive
from model import integrate, loadings
import numpy as np


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = parameters()
        cls.p = Params(p.pi, p.beta, loadings(p.D, 4))

    def test_original_entrypoint(self):
        try:
            import vb
        except ModuleNotFoundError as err:
            if err.name != "torch":
                raise
            self.skipTest(
                "Install requirements-core.txt to test the repository VB entry point"
            )
        self.assertEqual(Path(vb.__file__).resolve(), (ROOT / "src/vb.py").resolve())
        train, _, _, seed = sample(807, parameters())
        y = train.y.copy()
        with patch.object(
            vb,
            "variational_fit",
            return_value=(self.p, None, dict(trace=[[1, -30], [650, -29]]), [None] * 3),
        ) as spy:
            for start in ("default", "crossed"):
                actual = fit_original(train, seed, 123, start)
                self.assertIs(actual[0], self.p)
                self.assertIs(spy.call_args.args[0], train)
                self.assertEqual(spy.call_args.args[1].A.shape, (4, 10, 4))
                self.assertEqual(spy.call_args.args[2], 123)
                self.assertEqual(spy.call_args.kwargs, dict(scale=0.65, steps=650))
        np.testing.assert_array_equal(y, train.y)
        self.assertTrue(set(TEST_IDS).isdisjoint(PILOT_IDS))

    def test_unordered_classes(self):
        for order in ([1, 3, 2, 0], [3, 2, 0, 1], [2, 3, 0, 1]):
            p = self.p.take(order)
            rows, cols = partners(p, "default")
            np.testing.assert_allclose(p.beta[rows], p.beta)
            np.testing.assert_allclose(p.D[cols], p.D)
            self.assertFalse(np.any(rows == cols))

    def test_diagonal_means(self):
        A = np.arange(16, dtype=float).reshape(4, 4)
        D = A @ A.T
        S = average_diagonals(D)
        np.testing.assert_allclose(S, S.T)
        np.testing.assert_allclose(S.trace(), D.trace())
        for h in range(4):
            np.testing.assert_allclose(np.diag(S, h), np.diag(D, h).mean())

    def test_zero_and_full_sharing(self):
        rng = np.random.default_rng(33)
        p = Params(self.p.pi, rng.normal(size=(4, 12)), rng.normal(size=(4, 10, 4)))
        pairs = partners(p, "crossed")
        raw = pool(p, pairs, 0, 0, True)
        np.testing.assert_array_equal(raw.beta, p.beta)
        np.testing.assert_array_equal(raw.A, p.A)
        for smooth in [True, False]:
            pooled = pool(p, pairs, 1, 1, smooth)
            np.testing.assert_allclose(pooled.beta[::2], pooled.beta[1::2], atol=1e-13)
            np.testing.assert_allclose(pooled.D[:2], pooled.D[2:], atol=1e-12)
            np.testing.assert_array_equal(p.pi, pooled.pi)
            self.assertGreaterEqual(np.linalg.eigvalsh(pooled.D).min(), -1e-10)
            self.assertEqual(pooled.A.shape, (4, 10, 4))
            rotated = Params(p.pi, p.beta, p.A * np.array([-1.0, 1.0, 1.0, -1.0]))
            np.testing.assert_allclose(
                pool(rotated, pairs, 1, 1, smooth).D, pooled.D, atol=1e-12
            )
        for x in (-0.3, 1.1, np.nan):
            with self.assertRaises(ValueError):
                pool(p, pairs, x, 1)

    def test_predictive_normalization(self):
        test = sample(807, parameters())[1].take(np.arange(5))
        base = integrate(test, self.p, 8, 11)
        tau, ll = predictive(test, [self.p], 11)
        np.testing.assert_allclose(base["tau"], tau)
        np.testing.assert_allclose(base["ll"] / 5, ll)


if __name__ == "__main__":
    unittest.main()
