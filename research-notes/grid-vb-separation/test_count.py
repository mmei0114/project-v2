"""Poisson-specific checks. Run with python -m unittest -v test_count."""

import itertools
import unittest

from count_panels import TRACE, Z, X, count_parameters, sample_count
from count_fit import ARMS, REPS, STRESS, tasks
from count_start import crossed
from count_eval import compress, diagnostics, probabilities, zero_ceiling
from panels import parameters, SEEDS
from backend import Params, integrate, loadings
from verify import ari
import numpy as np
from scipy.special import softmax, logsumexp


class Counts(unittest.TestCase):
    def test_frozen_preflight(self):
        p = count_parameters()
        np.testing.assert_allclose(
            p.beta[:, 10] - parameters().beta[:, 10],
            -7.557869315961215,
            rtol=0,
            atol=1e-13,
        )
        (d, _), _, _ = sample_count(36, p)
        self.assertEqual(d.family, "poisson")
        self.assertEqual(int((d.y.sum(1) == 0).sum()), 316)
        self.assertEqual(float(d.y.max()), 7332.0)
        self.assertEqual(float(d.y.mean()), 0.6025)
        self.assertEqual(float((d.y == 0).mean()), 0.99175)

    def test_target_and_pairing(self):
        first = count_parameters()
        for scale in ARMS.values():
            p = count_parameters(scale)
            v = np.diagonal(Z @ p.D @ Z.T, axis1=1, axis2=2)
            rate = np.exp(p.beta @ X.T + 0.5 * v)
            np.testing.assert_allclose((p.pi @ rate).mean(), 2.0, atol=1e-12, rtol=0)
            np.testing.assert_allclose(np.trace(p.D, axis1=1, axis2=2), TRACE)
            np.testing.assert_allclose(
                p.beta[0] - p.beta[2], first.beta[0] - first.beta[2]
            )
            self.assertGreater(np.linalg.eigvalsh(p.D).min(), 0.0)
            if scale is not None:
                np.testing.assert_allclose(v, TRACE)
            for i in (36, 331):
                old = sample_count(i, first)
                cur = sample_count(i, p)
                for j, n in enumerate([400, 120]):
                    d, z = cur[j]
                    self.assertEqual(d.y.shape, (n, 50))
                    self.assertTrue(np.all(d.y >= 0))
                    np.testing.assert_array_equal(d.y, np.floor(d.y))
                    np.testing.assert_array_equal(z, old[j][1])

    def test_heldout_ids_and_seeds(self):
        self.assertFalse(set(REPS) & (set(STRESS) | set(range(813, 817))))
        self.assertEqual(len(tasks()), 128)
        self.assertEqual(len(tasks(True)), 64)
        for long in [True, False]:
            self.assertEqual(len(tasks(long)), len(set(tasks(long))))
        seeds = [
            SEEDS[i - 1][k]
            for i in REPS + STRESS
            for k in ["data_seed", "test_seed", "fit_seed", "init_seed"]
        ]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_equal_rows_and_posterior(self):
        for scale in ARMS.values():
            p = count_parameters(scale)
            _, (test, _), _ = sample_count(36, p)
            test = test.take(np.arange(30))
            unique, inv = compress(test)
            np.testing.assert_array_equal(unique.y[inv], test.y)
            draws = [Params(p.pi, p.beta + v, loadings(p.D, 4)) for v in [0.0, 0.01]]
            a = probabilities(unique, draws, 6, 333)[inv]
            terms = np.stack(
                [
                    integrate(test, q, 6, 333 + 11 * j)["logm"] + np.log(q.pi)
                    for j, q in enumerate(draws)
                ]
            )
            b = softmax(logsumexp(terms, axis=0), axis=1)
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
            np.testing.assert_allclose(a.sum(1), 1.0, atol=1e-13, rtol=0)

    def test_extreme_counts(self):
        p = count_parameters()
        train, _, _ = sample_count(36, p)
        d = train[0].take([int(train[0].y.sum(1).argmax())])
        tau = probabilities(d, [p, p], 7, 55)
        self.assertTrue(np.isfinite(tau).all())
        np.testing.assert_allclose(tau.sum(1), 1.0, atol=1e-13, rtol=0)

    def test_no_observation_edits(self):
        for scale in ARMS.values():
            (d, _), _, s = sample_count(331, count_parameters(scale))
            y = d.y.copy()
            p = crossed(d, s["init_seed"])
            self.assertEqual(p.A.shape, (4, 10, 4))
            np.testing.assert_array_equal(d.y, y)
            np.testing.assert_allclose(p.D[:2], p.D[2:])

    def test_zero_bound(self):
        z = np.array([0, 1, 2, 1, 0, 3])
        y = np.array([[0], [0], [0], [0], [1], [2]])
        bound = zero_ceiling(y, z)
        self.assertAlmostEqual(bound, 1 - 5 / 15)
        for i, j, k in itertools.product(range(4), repeat=3):
            pred = np.array([i, i, i, i, j, k])
            self.assertLessEqual(ari(z, pred), bound + 1e-13)

    def test_stability_is_not_merely_completion(self):
        trace = np.array([[i, v] for i, v in enumerate([0, 1, 1, 1, 1, 1, 1])], float)
        self.assertTrue(diagnostics(trace)["strict"])
        trace[-1, 1] += 10
        self.assertTrue(diagnostics(trace)["improved"])
        self.assertFalse(diagnostics(trace)["plateau"])


if __name__ == "__main__":
    unittest.main()
