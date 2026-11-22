"""Small fast sanity checks for Step 4.11 methodology and outputs."""
import unittest
import numpy as np
from noise_robustness import NoiseSetting
from config_selection import (
    benchmark_pipeline, pareto_front, run_sweep, summarize, validate_grid
)


class TestConfigSelection(unittest.TestCase):
    def test_validate_grid(self):
        for sigmas, factors, repeats, seed in [((0,), (2,), 1, 1), ((1,), (1,), 1, 1), ((1,), (2,), 0, 1), ((1,), (2,), 1, -1)]:
            with self.assertRaises(ValueError):
                validate_grid(sigmas, factors, repeats, seed)

    def test_sweep_pairing_and_bounds(self):
        settings = (NoiseSetting("gaussian_light", "gaussian", gaussian_sigma=.01),)
        scenes = (("square_4px", "square", 4, .06, .12),)
        rows, thresholds = run_sweep(
            sigmas=(.7, 1.), factors=(2,), repeats=1, seed=42,
            settings=settings, scenes=scenes
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["seed"] for r in rows}, {42})
        self.assertEqual({r["method"] for r in rows}, {"exponential", "vector"})
        for row in rows:
            self.assertGreaterEqual(row["retained_true_edge_fraction"], 0)
            self.assertLessEqual(row["retained_true_edge_fraction"], 1)
            self.assertGreaterEqual(row["false_support_density"], 0)
            self.assertLessEqual(row["false_support_density"], 1)
        self.assertEqual(len(summarize(rows)), 4)
        self.assertEqual(len(thresholds), 2)

    def test_pareto(self):
        rows = [
            {"method":"a", "mean_candidate_ap":.5, "mean_small_edge_retention":.7, "mean_false_support":.1},
            {"method":"b", "mean_candidate_ap":.4, "mean_small_edge_retention":.6, "mean_false_support":.2},
            {"method":"c", "mean_candidate_ap":.6, "mean_small_edge_retention":.3, "mean_false_support":.05},
        ]
        selected = pareto_front(rows)
        self.assertEqual([r["pareto_optimal"] for r in selected], [True, False, True])

    def test_benchmark_shapes(self):
        rows = benchmark_pipeline(sigmas=(.7,), factors=(2,), image_size=64,
                                  warmups=0, repeats=2, seed=1)
        self.assertEqual(len(rows), 1)
        self.assertTrue(np.isfinite(rows[0]["median_ms_both_methods"]))
        self.assertGreaterEqual(rows[0]["median_ms_both_methods"], 0)


if __name__ == "__main__":
    unittest.main()
