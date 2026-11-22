"""Unit/integration tests for controlled-noise robustness evaluation."""
import math
import unittest
import numpy as np

from noise_robustness import (
    NoiseSetting, DEFAULT_SETTINGS, simulate_noise, evaluation_masks,
    fixed_threshold_metrics, ranking_average_precision,
    make_calibration_thresholds, evaluate_pair
)
from small_object_preservation import synthetic_object


class NoiseRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.clean, self.mask = synthetic_object('square', 8)

    def test_clean_copy_does_not_alias(self):
        out = simulate_noise(self.clean, DEFAULT_SETTINGS[0], seed=1)
        self.assertTrue(np.array_equal(out, self.clean))
        self.assertFalse(np.shares_memory(out, self.clean))

    def test_reproducibility(self):
        for setting in DEFAULT_SETTINGS:
            a = simulate_noise(self.clean, setting, seed=42)
            b = simulate_noise(self.clean, setting, seed=42)
            self.assertTrue(np.array_equal(a,b), setting.name)

    def test_noisy_seed_changes_output(self):
        for setting in DEFAULT_SETTINGS[1:]:
            self.assertFalse(np.array_equal(
                simulate_noise(self.clean, setting, seed=41),
                simulate_noise(self.clean, setting, seed=42)))

    def test_dtypes_range_and_shape(self):
        for setting in DEFAULT_SETTINGS:
            y = simulate_noise(self.clean, setting, seed=1)
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(y.shape, self.clean.shape)
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(np.all((y >= 0) & (y <= 1)))

    def test_constant_gaussian_statistics(self):
        clean = np.full((400,400), .5, np.float32)
        y = simulate_noise(clean, NoiseSetting('test','gaussian', gaussian_sigma=.02),seed=9)
        self.assertAlmostEqual(float(np.mean(y)), .5, delta=.0003)
        self.assertAlmostEqual(float(np.var(y)), .02**2, delta=.000007)

    def test_constant_poisson_statistics(self):
        clean = np.full((400,400), .5, np.float32)
        peak = 200
        y = simulate_noise(clean, NoiseSetting('test','poisson',peak_photons=peak),seed=9)
        self.assertAlmostEqual(float(np.mean(y)), .5, delta=.001)
        self.assertAlmostEqual(float(np.var(y)), .5/peak, delta=.00009)

    def test_mixed_statistics(self):
        clean = np.full((400,400), .5, np.float32)
        y = simulate_noise(clean, NoiseSetting('test','mixed',gaussian_sigma=.02, peak_photons=200),seed=9)
        self.assertAlmostEqual(float(np.var(y)), .5/200 + .02**2, delta=.0001)

    def test_invalid_noise_inputs(self):
        with self.assertRaises(TypeError):
            simulate_noise(self.clean.astype(np.float64), DEFAULT_SETTINGS[0], seed=1)
        with self.assertRaises(ValueError):
            simulate_noise(self.clean, NoiseSetting('bad','gaussian',gaussian_sigma=-1), seed=1)
        with self.assertRaises(ValueError):
            simulate_noise(self.clean, NoiseSetting('bad','poisson',peak_photons=0), seed=1)
        with self.assertRaises(ValueError):
            simulate_noise(self.clean, DEFAULT_SETTINGS[1], seed=-1)

    def test_masks_are_disjoint(self):
        edge, bg = evaluation_masks(self.mask)
        self.assertTrue(edge.any())
        self.assertTrue(bg.any())
        self.assertFalse((edge & bg).any())

    def test_ap_perfect_ordering(self):
        ap = ranking_average_precision(np.array([1,1,0,0]), np.array([1.,.9,.2,.1]))
        self.assertAlmostEqual(ap, 1.0)

    def test_ap_ties_and_no_positives(self):
        ap = ranking_average_precision(np.array([1,0,1,0]), np.ones(4))
        self.assertAlmostEqual(ap, .5)
        self.assertTrue(math.isnan(ranking_average_precision(np.array([0,0]),np.array([.1,.2]))))
        self.assertTrue(math.isnan(ranking_average_precision(np.array([1,1]),np.array([.1,.2]))))

    def test_metrics_perfect_reliability(self):
        edge,bg = evaluation_masks(self.mask)
        rel = edge.astype(np.float32)
        grad = np.full(edge.shape, .5, np.float32)
        m = fixed_threshold_metrics(grad, rel, edge, bg, reliability_threshold=.5)
        self.assertAlmostEqual(m['retained_true_edge_fraction'],1)
        self.assertAlmostEqual(m['false_support_density'],0)
        self.assertAlmostEqual(m['noise_candidate_density'],1)

    def test_calibration_bounds(self):
        thresholds = make_calibration_thresholds()
        self.assertEqual(set(thresholds), {'exponential','vector'})
        self.assertTrue(all(np.isfinite(v) and 0 <= v <= 1 for v in thresholds.values()))

    def test_paired_evaluation(self):
        results = evaluate_pair(self.clean, self.mask, DEFAULT_SETTINGS[2],
                                seed=99,sigma=1.,factor=2,thresholds=make_calibration_thresholds())
        self.assertEqual(len(results),2)
        self.assertEqual({r['method'] for r in results}, {'exponential','vector'})
        for result in results:
            self.assertTrue(0 <= result['retained_true_edge_fraction'] <= 1)
            self.assertTrue(0 <= result['false_support_density'] <= 1)


if __name__ == '__main__':
    unittest.main()
