import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swlm_lab.core import (assign, codebooks, dp_int8_codebook, evaluate,
                           gen_activations, gen_mixture, hadamard, int8_grid,
                           lloyd_max, normalize, per_token_scale, quantize,
                           reconstruction_mse, rotate, round_to_int8,
                           uniform_levels, weighted_mse)


class TestRotation(unittest.TestCase):
    def test_hadamard_orthonormal(self):
        h = hadamard(64)
        np.testing.assert_allclose(h @ h.T, np.eye(64), atol=1e-12)

    def test_rotate_preserves_norm(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((50, 128))
        np.testing.assert_allclose(
            np.sum(rotate(x) ** 2, axis=1), np.sum(x ** 2, axis=1), rtol=1e-10)

    def test_hadamard_rejects_non_power_of_two(self):
        with self.assertRaises(ValueError):
            hadamard(100)


class TestScales(unittest.TestCase):
    def test_max_scale_normalizes_into_unit(self):
        rng = np.random.default_rng(1)
        x = gen_activations(rng, 200, 256)
        u, _ = normalize(x, per_token_scale(x, "max"))
        self.assertLessEqual(np.abs(u).max(), 1.0 + 1e-12)
        self.assertAlmostEqual(np.abs(u).max(), 1.0, places=9)

    def test_error_decomposition_identity(self):
        # (x - s c)^2 == s^2 (u - c)^2 exactly, per value
        rng = np.random.default_rng(2)
        x = rotate(gen_activations(rng, 100, 64))
        s = per_token_scale(x)
        levels = uniform_levels(3)
        direct = np.mean((x - quantize(x, s, levels)) ** 2)
        self.assertAlmostEqual(direct, reconstruction_mse(x, s, levels),
                               places=12)

    def test_unknown_scale_mode(self):
        with self.assertRaises(ValueError):
            per_token_scale(np.ones((2, 4)), "bogus")


class TestLloydMax(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = gen_mixture(rng, 1500, 128, big_scale=5)
        self.s = per_token_scale(self.x)
        self.u, self.w = normalize(self.x, self.s)

    def test_weighted_history_non_increasing(self):
        _, hist = lloyd_max(self.u, self.w, uniform_levels(3))
        for a, b in zip(hist, hist[1:]):
            self.assertLessEqual(b, a + 1e-9)

    def test_swlm_never_worse_than_uniform_on_calibration(self):
        # the paper's guarantee: iterations start at the uniform grid
        levels, hist = lloyd_max(self.u, self.w, uniform_levels(3))
        self.assertLessEqual(weighted_mse(self.u, self.w, levels),
                             weighted_mse(self.u, self.w, uniform_levels(3)) + 1e-9)
        self.assertLess(hist[-1], hist[0])

    def test_swlm_beats_unweighted_on_weighted_objective(self):
        sw, _ = lloyd_max(self.u, self.w, uniform_levels(3))
        lm, _ = lloyd_max(self.u, np.ones_like(self.w), uniform_levels(3))
        self.assertLess(weighted_mse(self.u, self.w, sw),
                        weighted_mse(self.u, self.w, lm))

    def test_unweighted_can_be_worse_than_uniform(self):
        # the paper's motivating failure, on the controlled mixture
        lm, _ = lloyd_max(self.u, np.ones_like(self.w), uniform_levels(3))
        self.assertGreater(weighted_mse(self.u, self.w, lm),
                           weighted_mse(self.u, self.w, uniform_levels(3)))

    def test_no_coupling_no_gap(self):
        # normalized shape independent of scale: weighted == unweighted
        rng = np.random.default_rng(4)
        z = rng.standard_normal((30000, 64)) * 0.3
        s = np.exp(rng.standard_normal(30000))
        u, w = z.ravel(), np.repeat(s ** 2, 64)
        sw, _ = lloyd_max(u, w, uniform_levels(3))
        lm, _ = lloyd_max(u, np.ones_like(w), uniform_levels(3))
        np.testing.assert_allclose(sw, lm, atol=0.02)

    def test_levels_sorted_and_count(self):
        levels, _ = lloyd_max(self.u, self.w, uniform_levels(2))
        self.assertEqual(len(levels), 4)
        self.assertTrue(np.all(np.diff(levels) > 0))


class TestInt8DP(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        x = rotate(gen_activations(rng, 1500, 256, outlier_amp_spread=1.5))
        self.u, self.w = normalize(x, per_token_scale(x))

    def test_dp_levels_on_grid(self):
        levels = dp_int8_codebook(self.u, self.w, 3)
        grid = int8_grid()
        for lv in levels:
            self.assertIn(round(float(lv), 12), [round(float(g), 12) for g in grid])
        self.assertEqual(len(levels), 8)

    def test_dp_beats_rounded_lloyd_on_calibration(self):
        sw, _ = lloyd_max(self.u, self.w, uniform_levels(3))
        dp = dp_int8_codebook(self.u, self.w, 3)
        self.assertLessEqual(weighted_mse(self.u, self.w, dp),
                             weighted_mse(self.u, self.w, round_to_int8(sw)) + 1e-9)

    def test_dp_brute_force_small(self):
        # exactness check against brute force on a coarse sub-grid problem:
        # restrict data so the optimum is findable by enumeration over
        # candidate level sets drawn from a small pool
        rng = np.random.default_rng(6)
        u = np.clip(rng.standard_normal(3000) * 0.4, -1, 1)
        w = np.exp(rng.standard_normal(3000))
        dp = dp_int8_codebook(u, w, 2)
        pool = np.arange(-127, 128, 16) / 127.0
        from itertools import combinations
        best = min(weighted_mse(u, w, np.array(c))
                   for c in combinations(pool, 4))
        self.assertLessEqual(weighted_mse(u, w, dp), best + 1e-12)

    def test_dp_rejects_too_many_levels(self):
        with self.assertRaises(ValueError):
            dp_int8_codebook(self.u, self.w, 9)


class TestPipeline(unittest.TestCase):
    def test_codebooks_evaluate_roundtrip(self):
        rng = np.random.default_rng(7)
        x = rotate(gen_activations(rng, 800, 128, outlier_amp_spread=1.0))
        xe = rotate(gen_activations(rng, 800, 128, outlier_amp_spread=1.0))
        ev = evaluate(xe, codebooks(x, 3))
        self.assertLess(ev["sw_lm"], ev["uniform"])
        self.assertLess(ev["sw_lm"], ev["lloyd_max"])

    def test_assign_nearest(self):
        levels = np.array([-0.75, -0.25, 0.25, 0.75])
        idx = assign(np.array([-1.0, -0.49, 0.01, 0.49, 1.0]), levels)
        np.testing.assert_array_equal(idx, [0, 1, 2, 2, 3])

    def test_uniform_levels(self):
        lv = uniform_levels(2)
        np.testing.assert_allclose(lv, [-0.75, -0.25, 0.25, 0.75])

    def test_mixture_big_tokens_dominate_weight(self):
        rng = np.random.default_rng(8)
        x = gen_mixture(rng, 4000, 64, big_frac=0.1, big_scale=5)
        s = per_token_scale(x)
        w_token = s ** 2
        top_decile_share = np.sort(w_token)[-400:].sum() / w_token.sum()
        self.assertGreater(top_decile_share, 0.5)


if __name__ == "__main__":
    unittest.main()
