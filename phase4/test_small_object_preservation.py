"""Run with: python -m unittest -v test_structural_reliability test_small_object_preservation"""
import unittest
import numpy as np
from small_object_preservation import (
    synthetic_object, true_boundary, measure_boundary_support, sweep_object_sizes
)


class TestSmallObjectPreservation(unittest.TestCase):
    def test_square_area_and_dtype(self):
        image, mask = synthetic_object("square", 4)
        self.assertEqual(image.shape, (160, 160))
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 16)
        self.assertEqual(float(image[mask == 0].min()), float(image[mask == 0].max()))

    def test_line_geometry(self):
        _, mask = synthetic_object("line", 3)
        self.assertEqual(int(mask.sum()), 3 * 48)

    def test_offset_moves_object_without_changing_area(self):
        _, first = synthetic_object("square", 4, offset=(0, 0))
        _, second = synthetic_object("square", 4, offset=(2, 3))
        self.assertEqual(int(first.sum()), int(second.sum()))
        self.assertFalse(np.array_equal(first, second))

    def test_known_boundary_is_nonempty(self):
        _, mask = synthetic_object("square", 8)
        border = true_boundary(mask)
        self.assertEqual(border.dtype, np.bool_)
        self.assertGreater(int(border.sum()), 0)
        self.assertLess(int(border.sum()), int(mask.size))

    def test_invalid_geometry_and_contrast(self):
        for kwargs in (dict(kind="circle", size=5), dict(kind="square", size=0),
                       dict(kind="square", size=True), dict(kind="square", size=8, contrast=-0.1),
                       dict(kind="square", size=8, background=0.95, contrast=0.1),
                       dict(kind="square", size=8, offset=(200, 0))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                synthetic_object(**kwargs)

    def test_reliability_is_bounded(self):
        image, mask = synthetic_object("square", 6)
        for method in ("vector", "exponential"):
            metrics = measure_boundary_support(image, mask, method=method)
            self.assertGreaterEqual(metrics["mean_reliability"], 0)
            self.assertLessEqual(metrics["mean_reliability"], 1)
            self.assertGreaterEqual(metrics["supported_boundary_fraction"], 0)
            self.assertLessEqual(metrics["supported_boundary_fraction"], 1)

    def test_small_square_has_better_vector_agreement_at_2x(self):
        image, mask = synthetic_object("square", 4)
        two = measure_boundary_support(image, mask, factor=2)
        four = measure_boundary_support(image, mask, factor=4)
        self.assertGreater(two["mean_reliability"], four["mean_reliability"])

    def test_shrinking_square_reduces_vector_boundary_support(self):
        small_i, small_m = synthetic_object("square", 2)
        large_i, large_m = synthetic_object("square", 16)
        small = measure_boundary_support(small_i, small_m, factor=2)
        large = measure_boundary_support(large_i, large_m, factor=2)
        self.assertGreater(large["mean_reliability"], small["mean_reliability"])

    def test_sweep_averages_multiple_offsets_and_keeps_config(self):
        rows = sweep_object_sizes(sizes=(2, 4), factors=(2, 4), offsets=((0, 0), (1, 1)))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["offset_count"] == 2 for r in rows))
        self.assertTrue(all(np.isfinite(r["reliability_std_across_offsets"]) for r in rows))

    def test_invalid_threshold(self):
        image, mask = synthetic_object("square", 4)
        for threshold in (-0.1, 1.1, float("nan"), True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                measure_boundary_support(image, mask, threshold=threshold)

    def test_mask_image_shape_mismatch(self):
        image, mask = synthetic_object("square", 4)
        with self.assertRaises(ValueError):
            measure_boundary_support(image, mask[:-1])

    def test_sweep_is_deterministic(self):
        settings = dict(sizes=(2, 4), factors=(2,), offsets=((0, 0),))
        self.assertEqual(sweep_object_sizes(**settings), sweep_object_sizes(**settings))


if __name__ == "__main__":
    unittest.main()
