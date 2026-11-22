"""Regression tests for Phase 4 Step 4.9 visualization and optional YOLO boxes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import cv2
import numpy as np

from visualize_phase4_step49 import (
    analyze_image, diagnostics, edge_mask, find_inputs, load_yolo_boxes,
)


class VisualizationTests(unittest.TestCase):
    def test_edge_mask_uniform_has_no_edges(self):
        mask, threshold = edge_mask(np.zeros((32, 32), np.float32))
        self.assertEqual(int(mask.sum()), 0)
        self.assertGreater(threshold, 0)

    def test_edge_mask_detects_clear_step(self):
        gradient = np.zeros((20, 20), dtype=np.float32)
        gradient[:, 10] = 0.5
        mask, _ = edge_mask(gradient)
        self.assertEqual(int(mask.sum()), 20)

    def test_yolo_box_parsing(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.txt"
            path.write_text("2 0.5 0.5 0.25 0.5\n", encoding="utf8")
            boxes = load_yolo_boxes(path, 100, 80)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0]["box"], [37, 20, 63, 60])

    def test_missing_yolo_label_is_ok(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(load_yolo_boxes(Path(temp) / "missing.txt", 40, 40), [])

    def test_yolo_rejects_malformed(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.txt"
            path.write_text("0 0.5 0.5 -0.2 0.1\n", encoding="utf8")
            with self.assertRaises(ValueError):
                load_yolo_boxes(path, 20, 20)

    def test_diagnostics_uniform(self):
        z = np.zeros((16, 16), dtype=np.float32)
        exp = np.ones_like(z)
        report = diagnostics(z, z, exp, z, [])
        self.assertEqual(report["strong_gradient_fraction"], 0)
        self.assertIsNone(report["vector_mean_on_strong_gradients"])

    def test_input_list_requires_paths(self):
        with self.assertRaises(ValueError):
            find_inputs(None, None)

    def test_full_pipeline_saves_maps_and_figure(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rgb = np.zeros((64, 80, 3), dtype=np.uint8) + 8
            rgb[10:40, 15:50, :] = (55, 60, 65)
            # OpenCV writes BGR, matching the loader's BGR -> RGB conversion.
            self.assertTrue(cv2.imwrite(str(root / "sample.png"), rgb))
            labels = root / "labels"
            labels.mkdir()
            (labels / "sample.txt").write_text("1 0.4 0.4 0.3 0.3\n", encoding="utf8")
            report = analyze_image(root / "sample.png", root / "out",
                                   labels_dir=labels, save_arrays=True)
            self.assertEqual(report["image_shape"], [64, 80, 3])
            self.assertEqual(len(report["diagnostics"]["boxes"]), 1)
            self.assertTrue((root / "out" / "sample_phase49.png").is_file())
            self.assertTrue((root / "out" / "sample_summary.json").is_file())
            self.assertTrue((root / "out" / "sample_maps.npz").is_file())
            with np.load(root / "out" / "sample_maps.npz") as maps:
                for key in ["luminance", "darkness", "fine_gradient", "calibrated_coarse_gradient", "r_exponential", "r_vector"]:
                    self.assertEqual(maps[key].shape, (64, 80))
                    self.assertEqual(maps[key].dtype, np.float32)
                self.assertTrue(np.all((maps["r_vector"] >= 0) & (maps["r_vector"] <= 1)))
                self.assertTrue(np.all((maps["r_exponential"] >= 0) & (maps["r_exponential"] <= 1)))

    def test_json_roundtrip(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "img.png"
            self.assertTrue(cv2.imwrite(str(path), np.full((20, 30, 3), 20, np.uint8)))
            report = analyze_image(path, Path(temp) / "out")
            loaded = json.loads((Path(temp) / "out" / "img_summary.json").read_text())
            self.assertEqual(loaded["diagnostics"], report["diagnostics"])


if __name__ == "__main__":
    unittest.main()
