"""Run with: python -m unittest -v test_structural_reliability.py"""

import unittest

import numpy as np

from illumination_estimator import estimate_illumination
from structural_reliability import extract_fine_gradients


class TestFineGradients(unittest.TestCase):
    def test_uniform_image_has_no_edges(self):
        luminance = np.full((32, 48), 0.25, dtype=np.float32)
        result = extract_fine_gradients(luminance)
        for name in ("gx", "gy", "magnitude"):
            self.assertTrue(np.allclose(result[name], 0, atol=1e-6))

    def test_vertical_step_activates_horizontal_derivative(self):
        luminance = np.zeros((32, 48), dtype=np.float32)
        luminance[:, 24:] = 1.0
        result = extract_fine_gradients(luminance)
        self.assertAlmostEqual(float(result["gx"][16, 23]), 1.0, places=5)
        self.assertAlmostEqual(float(result["gx"][16, 24]), 1.0, places=5)
        self.assertTrue(np.allclose(result["gy"], 0.0, atol=1e-6))
        self.assertAlmostEqual(float(result["magnitude"][16, 23]), 1.0, places=5)

    def test_horizontal_step_activates_vertical_derivative(self):
        luminance = np.zeros((32, 48), dtype=np.float32)
        luminance[16:, :] = 1.0
        result = extract_fine_gradients(luminance)
        self.assertAlmostEqual(float(result["gy"][15, 24]), 1.0, places=5)
        self.assertTrue(np.allclose(result["gx"], 0.0, atol=1e-6))

    def test_phase3_output_is_accepted(self):
        rgb = np.zeros((40, 64, 3), dtype=np.uint8)
        rgb[10:30, 20:50] = (50, 100, 150)
        luminance = estimate_illumination(rgb)["luminance"]
        result = extract_fine_gradients(luminance)
        for array in result.values():
            self.assertEqual(array.shape, (40, 64))
            self.assertEqual(array.dtype, np.float32)
            self.assertTrue(np.isfinite(array).all())
        self.assertTrue(np.all(result["magnitude"] >= 0))

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            extract_fine_gradients(np.ones((20, 20, 3), dtype=np.float32))
        with self.assertRaises(TypeError):
            extract_fine_gradients(np.ones((20, 20), dtype=np.float64))
        with self.assertRaises(ValueError):
            extract_fine_gradients(np.full((20, 20), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            extract_fine_gradients(np.full((20, 20), 1.1, dtype=np.float32))


from structural_reliability import extract_coarse_gradients


class TestCoarseGradients(unittest.TestCase):
    def test_uniform_image_all_coarse_gradients_zero(self):
        image = np.full((64, 80), 0.25, np.float32)
        result = extract_coarse_gradients(image)
        for name in ("gx", "gy", "magnitude", "aligned_gx", "aligned_gy", "aligned_magnitude"):
            self.assertTrue(np.allclose(result[name], 0, atol=1e-5), name)

    def test_coarse_and_aligned_shapes_odd_image(self):
        image = np.zeros((65, 97), np.float32)
        result = extract_coarse_gradients(image, sigma=1.0, downsample_factor=2)
        self.assertEqual(result["smoothed"].shape, (65, 97))
        self.assertEqual(result["downsampled"].shape, (33, 49))
        for name in ("gx", "gy", "magnitude"):
            self.assertEqual(result[name].shape, (33, 49))
        for name in ("aligned_gx", "aligned_gy", "aligned_magnitude"):
            self.assertEqual(result[name].shape, (65, 97))
        for arr in result.values():
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())

    def test_vertical_step_orientation_and_alignment(self):
        image = np.zeros((128, 128), np.float32)
        image[:, 64:] = 1.0
        coarse = extract_coarse_gradients(image)
        profile = coarse["aligned_magnitude"][64]
        peak_col = int(np.argmax(profile))
        self.assertLessEqual(abs(peak_col - 64), 3)
        self.assertGreater(float(coarse["aligned_gx"][64, peak_col]), 0)
        self.assertTrue(np.allclose(coarse["aligned_gy"], 0, atol=1e-5))
        self.assertAlmostEqual(float(np.max(coarse["aligned_magnitude"])),
                               float(np.max(coarse["aligned_gx"])), places=5)

    def test_coarse_smoothing_reduces_pixelwise_noise_variance(self):
        rng = np.random.default_rng(12)
        image = np.clip(rng.normal(0.5, 0.06, (128, 160)), 0, 1).astype(np.float32)
        coarse = extract_coarse_gradients(image)
        self.assertLess(float(np.std(coarse["smoothed"])), float(np.std(image)))
        self.assertLess(float(np.std(coarse["downsampled"])), float(np.std(image)))

    def test_luminance_phase3_integration(self):
        rgb = np.zeros((72, 104, 3), dtype=np.uint8)
        rgb[20:50, 30:80] = (30, 80, 120)
        phase3 = estimate_illumination(rgb)
        fine = extract_fine_gradients(phase3["luminance"])
        coarse = extract_coarse_gradients(phase3["luminance"])
        self.assertEqual(fine["magnitude"].shape, coarse["aligned_magnitude"].shape)
        self.assertTrue(np.isfinite(coarse["aligned_magnitude"]).all())
        self.assertTrue(np.all(coarse["aligned_magnitude"] >= 0))

    def test_invalid_parameters(self):
        image = np.ones((48, 64), np.float32)
        for sigma in (0, -1, np.inf, np.nan, "1"):
            with self.assertRaises(ValueError):
                extract_coarse_gradients(image, sigma=sigma)
        for factor in (0, 1, 1.5, True):
            with self.assertRaises(ValueError):
                extract_coarse_gradients(image, downsample_factor=factor)
        with self.assertRaises(ValueError):
            extract_coarse_gradients(np.ones((4, 4), np.float32), downsample_factor=2)

    def test_input_unmodified(self):
        image = np.random.default_rng(123).random((65, 75)).astype(np.float32)
        original = image.copy()
        extract_coarse_gradients(image)
        np.testing.assert_array_equal(image, original)

    def test_factor_four(self):
        image = np.zeros((80, 112), np.float32)
        image[:, 56:] = 1.0
        coarse = extract_coarse_gradients(image, downsample_factor=4, sigma=1.5)
        self.assertEqual(coarse["downsampled"].shape, (20, 28))
        self.assertEqual(coarse["aligned_magnitude"].shape, image.shape)


if __name__ == "__main__":
    unittest.main()


from structural_reliability import calibrate_coarse_gradients


class TestGradientCalibration(unittest.TestCase):
    def test_ramp_horizontal_calibration_matches_fine_interior(self):
        height, width = 96, 160
        ramp = np.tile(np.linspace(0.1, 0.9, width, dtype=np.float32),
                       (height, 1))
        fine = extract_fine_gradients(ramp)
        coarse = extract_coarse_gradients(ramp, sigma=1.0, downsample_factor=2)
        calibrated = calibrate_coarse_gradients(coarse)

        interior = (slice(20, -20), slice(20, -20))
        fine_values = fine["gx"][interior]
        raw_values = coarse["aligned_gx"][interior]
        calibrated_values = calibrated["calibrated_gx"][interior]
        raw_error = np.mean(np.abs(raw_values - fine_values))
        calibrated_error = np.mean(np.abs(calibrated_values - fine_values))
        self.assertLess(float(calibrated_error), 0.15 * float(raw_error))
        self.assertLess(float(calibrated_error), 2e-4)
        self.assertTrue(np.allclose(calibrated["calibrated_gy"], 0, atol=1e-5))

    def test_ramp_vertical_calibration_with_odd_sizes_and_factor_four(self):
        height, width = 129, 161
        ramp = np.tile(np.linspace(0.1, 0.8, height, dtype=np.float32)[:, None],
                       (1, width))
        fine = extract_fine_gradients(ramp)
        coarse = extract_coarse_gradients(ramp, sigma=1.5, downsample_factor=4)
        calibrated = calibrate_coarse_gradients(coarse)
        self.assertAlmostEqual(calibrated["stride_x"], width / 41)
        self.assertAlmostEqual(calibrated["stride_y"], height / 33)
        interior = (slice(24, -24), slice(24, -24))
        fine_values = fine["gy"][interior]
        raw_values = coarse["aligned_gy"][interior]
        calibrated_values = calibrated["calibrated_gy"][interior]
        self.assertLess(float(np.mean(abs(calibrated_values - fine_values))),
                        0.15 * float(np.mean(abs(raw_values - fine_values))))
        self.assertTrue(np.allclose(calibrated["calibrated_gx"], 0, atol=1e-5))

    def test_uniform_image_stays_zero(self):
        image = np.full((64, 96), 0.25, np.float32)
        calibrated = calibrate_coarse_gradients(extract_coarse_gradients(image))
        for k in ("calibrated_gx", "calibrated_gy", "calibrated_magnitude"):
            self.assertEqual(calibrated[k].dtype, np.float32)
            self.assertTrue(np.allclose(calibrated[k], 0, atol=1e-6))

    def test_signed_orientation_and_shape_at_edge(self):
        image = np.ones((96, 160), np.float32)
        image[:, 80:] = 0
        coarse = extract_coarse_gradients(image)
        calibrated = calibrate_coarse_gradients(coarse)
        signed = calibrated["calibrated_gx"][40]
        self.assertLess(float(np.min(signed)), -0.1)
        self.assertTrue(np.allclose(calibrated["calibrated_gy"], 0, atol=1e-5))
        self.assertEqual(calibrated["calibrated_magnitude"].shape, image.shape)
        self.assertTrue(np.all(calibrated["calibrated_magnitude"] >= 0))

    def test_inputs_are_not_mutated(self):
        image = np.random.default_rng(321).random((64, 96)).astype(np.float32)
        coarse = extract_coarse_gradients(image)
        original_gx = coarse["aligned_gx"].copy()
        original_gy = coarse["aligned_gy"].copy()
        calibrate_coarse_gradients(coarse)
        np.testing.assert_array_equal(coarse["aligned_gx"], original_gx)
        np.testing.assert_array_equal(coarse["aligned_gy"], original_gy)

    def test_rejects_invalid_calibration_inputs(self):
        with self.assertRaises(ValueError):
            calibrate_coarse_gradients({})
        coarse = extract_coarse_gradients(np.ones((64, 96), np.float32))
        broken = coarse.copy()
        broken["aligned_gx"] = coarse["aligned_gx"][:10]
        with self.assertRaises(ValueError):
            calibrate_coarse_gradients(broken)
        broken = coarse.copy()
        broken["aligned_gy"] = np.full_like(coarse["aligned_gy"], np.inf)
        with self.assertRaises(ValueError):
            calibrate_coarse_gradients(broken)

    def test_phase3_luminance_compatibility(self):
        rgb = np.full((83, 115, 3), 17, dtype=np.uint8)
        rgb[12:40, 20:43] = [35, 60, 110]
        lum = estimate_illumination(rgb)["luminance"]
        fine = extract_fine_gradients(lum)
        calibration = calibrate_coarse_gradients(
            extract_coarse_gradients(lum))
        self.assertEqual(fine["magnitude"].shape,
                         calibration["calibrated_magnitude"].shape)
        self.assertTrue(np.isfinite(calibration["calibrated_magnitude"]).all())


class TestStructuralConsistency(unittest.TestCase):
    """Step 4.7 tests: the equations should behave as explicitly specified."""

    @staticmethod
    def inputs(fx, fy, cx, cy):
        # Build matching gradient bundles without relying on actual images,
        # so that direction and zero-gradient cases can be tested exactly.
        fx = np.asarray(fx, dtype=np.float32)
        fy = np.asarray(fy, dtype=np.float32)
        cx = np.asarray(cx, dtype=np.float32)
        cy = np.asarray(cy, dtype=np.float32)
        fine = {
            "gx": fx, "gy": fy,
            "magnitude": np.sqrt(fx * fx + fy * fy).astype(np.float32),
        }
        coarse = {
            "calibrated_gx": cx,
            "calibrated_gy": cy,
            "calibrated_magnitude": np.sqrt(cx * cx + cy * cy).astype(np.float32),
        }
        return fine, coarse

    def test_identical_gradient_vectors_score_near_one(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.3]], [[0.4]], [[0.3]], [[0.4]])
        self.assertGreater(float(compute_structural_reliability(fine, coarse, "vector")[0, 0]), 0.999)
        self.assertAlmostEqual(float(compute_structural_reliability(fine, coarse, "exponential")[0, 0]), 1.0, places=6)

    def test_flat_regions_are_exp_one_but_vector_zero(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.0]], [[0.0]], [[0.0]], [[0.0]])
        self.assertEqual(float(compute_structural_reliability(fine, coarse, "exponential")[0, 0]), 1.0)
        self.assertEqual(float(compute_structural_reliability(fine, coarse, "vector")[0, 0]), 0.0)

    def test_orthogonal_gradients_exponential_high_vector_zero(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.4]], [[0.0]], [[0.0]], [[0.4]])
        self.assertAlmostEqual(float(compute_structural_reliability(fine, coarse, "exponential")[0, 0]), 1.0, places=6)
        self.assertEqual(float(compute_structural_reliability(fine, coarse, "vector")[0, 0]), 0.0)

    def test_opposite_directions_vector_clips_to_zero(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.4]], [[0.0]], [[-0.4]], [[0.0]])
        self.assertEqual(float(compute_structural_reliability(fine, coarse, "vector")[0, 0]), 0.0)

    def test_one_zero_vector_scores_zero(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.8]], [[0]], [[0]], [[0]])
        vector = float(compute_structural_reliability(fine, coarse, "vector")[0, 0])
        exponential = float(compute_structural_reliability(fine, coarse, "exponential")[0, 0])
        self.assertEqual(vector, 0.0)
        self.assertAlmostEqual(exponential, np.exp(-1.0), places=5)

    def test_vector_agreement_decreases_with_magnitude_mismatch(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.5, 0.5]], [[0, 0]], [[0.5, 0.1]], [[0, 0]])
        scores = compute_structural_reliability(fine, coarse, "vector")
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_invalid_method_and_epsilon(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.5]], [[0]], [[0.4]], [[0]])
        for method in ("mag", "cosine", ""):
            with self.assertRaises(ValueError):
                compute_structural_reliability(fine, coarse, method=method)
        for epsilon in (-1, 0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_structural_reliability(fine, coarse, epsilon=epsilon)

    def test_invalid_shapes_and_types(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.5]], [[0]], [[0.4]], [[0]])
        coarse["calibrated_gy"] = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_structural_reliability(fine, coarse)
        coarse["calibrated_gy"] = np.array([[0.0]], dtype=np.float64)
        with self.assertRaises(TypeError):
            compute_structural_reliability(fine, coarse)
        coarse["calibrated_gy"] = np.array([[float("nan")]], dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_structural_reliability(fine, coarse)

    def test_both_methods_full_pipeline_and_phase3(self):
        from structural_reliability import estimate_structural_reliability
        rgb = np.full((85, 123, 3), 15, dtype=np.uint8)
        rgb[18:64, 20:77] = [43, 32, 25]
        lum = estimate_illumination(rgb)["luminance"]
        for method in ("exponential", "vector"):
            result = estimate_structural_reliability(lum, method=method)
            reliability = result["reliability"]
            self.assertEqual(reliability.shape, lum.shape)
            self.assertEqual(reliability.dtype, np.float32)
            self.assertTrue(np.isfinite(reliability).all())
            self.assertGreaterEqual(float(reliability.min()), 0.0)
            self.assertLessEqual(float(reliability.max()), 1.0)

    def test_no_mutation_of_upstream_maps(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[0.3]], [[0.1]], [[0.2]], [[0.2]])
        fine_copy = {k: v.copy() for k, v in fine.items()}
        coarse_copy = {k: v.copy() for k, v in coarse.items()}
        for method in ("exponential", "vector"):
            compute_structural_reliability(fine, coarse, method)
        for k, v in fine.items():
            np.testing.assert_array_equal(v, fine_copy[k])
        for k, v in coarse.items():
            np.testing.assert_array_equal(v, coarse_copy[k])

    def test_stability_on_near_zero_gradient_vectors(self):
        from structural_reliability import compute_structural_reliability
        fine, coarse = self.inputs([[1e-8]], [[0]], [[1e-8]], [[0]])
        score = compute_structural_reliability(fine, coarse, method="vector")
        self.assertTrue(np.isfinite(score).all())
        self.assertLess(float(score[0, 0]), 1e-5)

    def test_two_dimensional_validity_with_random_data(self):
        from structural_reliability import estimate_structural_reliability
        rng = np.random.default_rng(48)
        lum = rng.uniform(0, 0.5, size=(72, 96)).astype(np.float32)
        output = estimate_structural_reliability(lum, sigma=1.4, downsample_factor=4)
        self.assertEqual(output["reliability"].shape, lum.shape)
        self.assertTrue(np.isfinite(output["reliability"]).all())
        self.assertTrue(np.all((output["reliability"] >= 0) & (output["reliability"] <= 1)))
