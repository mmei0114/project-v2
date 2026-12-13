"""Run with python -m unittest -v from this directory."""

import hashlib
import unittest
from dataclasses import replace

from backend import ARCHIVE
from experiment import ARMS, BASE_SCALE, PILOT, REPS, generate, probabilities
from features import preprocess, validate
from grid_vb import CrossPosterior, choose, coarse_to_fine, fit
from panels import parameters, sample, X, SEEDS
from verify import ari, decode
import numpy as np


class DataTests(unittest.TestCase):
    def test_archive_equivalence(self):
        # Stable fixtures from replication_0002/predictions.npz at e91934a.
        train, test, z, _ = generate(2, "original")
        digests = {
            "train_response": "df9d5f4ab9b71c479fb3e7db009d492a91af6ac5d458384754ae465a93416eaa",
            "train_y": "ca083ef60b2042a6fcb369c7658a6fb3f1ee7ae784a493bcb5de952bd227fc16",
            "test_response": "3ca90ddc9abcf11bd676c0c7dfac3f1fbb8c7cd1481217131a1c2b71646780e8",
            "test_y": "f91238f513adab7259758dc070dd3cbd610dd9ec05bf75eab9b5eb22daa3c5e4",
        }
        for key, values in zip(digests, [train.y, z[0], test.y, z[1]]):
            self.assertEqual(
                hashlib.sha256(values.astype("uint8").tobytes()).hexdigest(),
                digests[key],
            )
        # Where the full archive is available, compare every stored response and label.
        for path in (ARCHIVE / "replications").glob("replication_*/predictions.npz"):
            i = int(path.parent.name.split("_")[-1])
            train, test, z, _ = generate(i, "original")
            with np.load(path, allow_pickle=False) as f:
                for name, x in zip(digests, [train.y, z[0], test.y, z[1]]):
                    np.testing.assert_array_equal(x, f[name])

    def test_seed_independence_and_pairing(self):
        self.assertFalse(set(PILOT) & set(REPS))
        seeds = [s[k] for s in SEEDS for k in ("data_seed", "test_seed", "init_seed")]
        self.assertEqual(len(seeds), len(set(seeds)))
        for rep in REPS:
            orig = generate(rep, "original")
            for arm in ARMS:
                tr, te, labels, seed = generate(rep, arm)
                self.assertEqual(seed, orig[3])
                for a, b in zip(labels, orig[2]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(tr.y.shape, (400, 50))
                self.assertEqual(te.y.shape, (120, 50))
        with self.assertRaises(ValueError):
            sample(0, parameters())

    def test_full_rank_and_matching_marginals(self):
        Z = X[:, :10]
        for name, (scale, row) in ARMS.items():
            p = parameters(scale, row=row)
            self.assertTrue((np.linalg.eigvalsh(p.D) > 0).all())
            np.testing.assert_allclose(p.D[:2], p.D[2:])
            self.assertFalse(np.allclose(p.D[0], p.D[1]))
            np.testing.assert_allclose(p.beta[::2], p.beta[1::2])
            np.testing.assert_allclose(
                p.beta[0] - p.beta[-1],
                row * (parameters().beta[0] - parameters().beta[-1]),
            )
            if name != "original":
                np.testing.assert_allclose(
                    np.diagonal(Z @ p.D @ Z.T, axis1=-2, axis2=-1), scale, atol=1e-12
                )
        np.testing.assert_allclose(
            np.trace(parameters().D, axis1=-2, axis2=-1), BASE_SCALE
        )
        with self.assertRaises(ValueError):
            parameters(0.01)

    def test_invalid_panels(self):
        d = generate(802, "strong")[0]
        for bad in (
            replace(d, y=d.y + 0.01),
            replace(d, time=d.time[:, ::-1]),
            replace(d, x=d.x + 1),
            replace(d, mask=~d.mask),
            replace(d, q=8),
            replace(d, y=d.y * np.nan),
            replace(d, family="poisson"),
        ):
            with self.assertRaises((AssertionError, ValueError)):
                validate(bad, 400)

    def test_label_permutation(self):
        a = decode("02031102", 8)
        self.assertEqual(ari(a, 3 - a), 1.0)
        self.assertEqual(ari(a, a * 0), 0.0)
        with self.assertRaises(ValueError):
            decode("1234", 4)


class EstimatorTests(unittest.TestCase):
    def test_training_starts(self):
        for arm, method in (("original", "lag"), ("strong", "band")):
            train, _, _, seed = generate(801, arm)
            y = train.y.copy()
            p, metadata = preprocess(train, seed)
            self.assertEqual(metadata["method"], method)
            self.assertEqual(p.A.shape, (4, 10, 4))
            self.assertGreater(p.pi.min(), 0.0)
            np.testing.assert_array_equal(y, train.y)
            np.testing.assert_allclose(p.D[:2], p.D[2:])

    def test_monotone_and_probabilities(self):
        train, test, _, seed = generate(802, "strong")
        posterior, info = fit(train, preprocess(train, seed)[0])
        self.assertTrue(info["converged"])
        self.assertGreaterEqual(np.diff(info["trace"]).min(), -1e-9)
        p = posterior.point(0.625, 0.25)
        v = probabilities(test, p, 6, seed)
        np.testing.assert_array_equal(v, probabilities(test, p, 6, seed))
        np.testing.assert_allclose(v.sum(1), 1)

    def test_inner_split_no_leakage(self):
        train, _, _, seed = generate(801, "original")
        _, before = choose(train, seed, True)
        ids = before["validation_ids"]
        self.assertEqual(len(set(ids)), 80)
        changed = train.y.copy()
        changed[ids] = 1 - changed[ids]
        _, after = choose(replace(train, y=changed), seed, True)
        self.assertEqual(before["preprocessing"], after["preprocessing"])
        self.assertEqual(before["fit"], after["fit"])
        self.assertNotEqual(before["grid"], after["grid"])

    def test_grid_refinement(self):
        optimum, points = coarse_to_fine(
            lambda a, b: -((a - 0.375) ** 2) - (b - 0.875) ** 2
        )
        self.assertEqual(optimum, (0.375, 0.875))
        self.assertEqual(len({(k["row"], k["column"]) for k in points}), len(points))
        self.assertEqual(set(k["stage"] for k in points), {1, 2, 3})
        self.assertEqual(coarse_to_fine(lambda a, b: a - b)[0], (1.0, 0.0))
        with self.assertRaises(ArithmeticError):
            coarse_to_fine(lambda a, b: np.inf)

    def test_pooling_rotation_and_covariance(self):
        rng = np.random.default_rng(3)
        p, q, r = 3, 4, 2
        w = p + q * r
        m = rng.normal(size=(4, w))
        L = rng.normal(size=(4, w, w))
        V = L @ L.swapaxes(-2, -1) + np.eye(w)
        post = CrossPosterior(dict(mu=m, V=V, z=np.zeros(3)), p, q, r)
        initial = post.point(0, 0)
        np.testing.assert_allclose(initial.beta, m[:, :p])
        A = m[:, p:].reshape(4, r, q).transpose(0, 2, 1)
        np.testing.assert_allclose(initial.D, A @ A.transpose(0, 2, 1), atol=1e-11)
        pooled = post.point(1, 1)
        np.testing.assert_allclose(pooled.beta[::2], pooled.beta[1::2], atol=1e-11)
        np.testing.assert_allclose(pooled.A[:2], pooled.A[2:], atol=1e-11)
        for pair in [(0, 0), (0.5, 0.25), (1, 1)]:
            _, C = post.pool(*pair)
            self.assertGreater(np.linalg.eigvalsh(C).min(), -1e-9)
        for bad in (1.1, -0.1, np.nan):
            with self.assertRaises(ValueError):
                post.point(bad, 1)


if __name__ == "__main__":
    unittest.main()
