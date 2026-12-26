import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from smallmedseg.evaluation import evaluate
from smallmedseg.metrics import METRIC_SPECS, binary_metrics, error_overlay


class MetricTests(unittest.TestCase):
    def test_standard_five_metric_keys(self):
        self.assertEqual(tuple(METRIC_SPECS.keys()), ("dice", "iou", "precision", "recall", "hd95"))

    def test_hand_computed_overlap(self):
        m = binary_metrics(np.array([[1, 1, 1, 0]], bool), np.array([[0, 1, 1, 1]], bool))
        self.assertEqual(set(m.keys()), {"dice", "iou", "precision", "recall", "hd95"})
        self.assertAlmostEqual(m["dice"], 2 / 3)
        self.assertAlmostEqual(m["iou"], 0.5)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)

    def test_error_overlay_and_neutral_background(self):
        a = np.zeros((16, 16), bool)
        b = a.copy()
        a[4:10, 4:10] = True
        b[5:11, 4:10] = True
        rgb = np.full((16, 16, 3), [200, 90, 60], dtype=np.uint8)
        ov_color = error_overlay(rgb, a, b, neutral_bg=False)
        ov_gray = error_overlay(rgb, a, b, neutral_bg=True)
        self.assertEqual(ov_color.shape, (16, 16, 3))
        self.assertEqual(ov_gray.shape, (16, 16, 3))
        # Outside masks, neutral_bg makes R == G == B (no warm red tint interference)
        self.assertEqual(int(ov_gray[0, 0, 0]), int(ov_gray[0, 0, 1]))
        self.assertEqual(int(ov_gray[0, 0, 1]), int(ov_gray[0, 0, 2]))

    def test_hd95_known_translation(self):
        a = np.zeros((9, 9), bool)
        b = a.copy()
        a[4, 2] = True
        b[4, 5] = True
        self.assertEqual(binary_metrics(a, b)["hd95"], 3.0)

    def test_empty_truth_false_positive(self):
        a = np.zeros((8, 8), bool)
        b = a.copy()
        b[2, 2] = True
        self.assertEqual(binary_metrics(a, a)["dice"], 1.0)
        self.assertEqual(binary_metrics(a, a)["hd95"], 0.0)
        self.assertEqual(binary_metrics(b, a)["dice"], 0.0)
        self.assertTrue(np.isnan(binary_metrics(b, a)["hd95"]))

    def test_drive_roi_masks_both_sides(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            roi = np.zeros((8, 8), np.uint8)
            roi[2:6, 2:6] = 255
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p / "image.png")
            for name in ("mask", "roi"):
                Image.fromarray(roi).save(p / f"{name}.png")
            (p / "manifest.csv").write_text(
                "image,mask,case_id,split,roi\n"
                + ",".join([str(p / "image.png"), str(p / "mask.png"), "one", "test", str(p / "roi.png")])
                + "\n"
            )
            with patch("smallmedseg.evaluation.otsu_probability", return_value=np.ones((8, 8), np.float32)):
                m = evaluate(p / "manifest.csv", "otsu", p / "out", image_size=8)
            self.assertEqual(m["dice"], 1.0)
            self.assertEqual(m["hd95"], 0.0)
            self.assertNotIn("bf1", m)
            self.assertIn("FOV", m["evaluation_region"])


if __name__ == "__main__":
    unittest.main()
