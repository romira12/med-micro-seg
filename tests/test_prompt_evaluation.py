import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from smallmedseg.evaluation import evaluate


class PromptEvaluationTests(unittest.TestCase):
    def _patch(self, target, **kwargs):
        p = patch(target, **kwargs)
        mock_obj = p.start()
        self.addCleanup(p.stop)
        return mock_obj

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.medsam = self._patch("smallmedseg.evaluation.medsam_probability")
        self._patch("smallmedseg.evaluation.torch.cuda.is_available", return_value=False)

    def evaluate_case(self, model, truth, roi=None):
        image_path = self.root / "sample.png"
        mask_path = self.root / "truth.png"
        Image.new("RGB", truth.shape[::-1]).save(image_path)
        Image.fromarray(truth.astype(np.uint8) * 255).save(mask_path)
        row = dict(image=image_path, mask=mask_path, split="test", case_id="sample")
        if roi is not None:
            row["roi"] = self.root / "roi.png"
            Image.fromarray(roi.astype(np.uint8) * 255).save(row["roi"])
        manifest = self.root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        out = self.root / model
        summary = evaluate(
            manifest,
            model,
            out,
            image_size=truth.shape[0],
            sam_checkpoint=self.root / f"{model}.pth",
            prompt_protocol="oracle-box",
        )
        self.assertEqual(summary["model"], model)
        self.assertEqual(summary["prompt_protocol"], "oracle-box-from-test-mask")
        with Image.open(out / "sample_prediction.png") as raw, Image.open(out / "sample_evaluation.png") as scored:
            return summary, np.array(raw), np.array(scored)

    def test_medsam_one_global_box_and_fractional_probabilities(self):
        truth = np.zeros((24, 24), dtype=bool)
        truth[6:9, 7:10] = True
        truth[13:16, 15:18] = True
        self.medsam.return_value = np.where(truth, 0.8, 0.2).astype(np.float32)
        summary, raw, scored = self.evaluate_case("medsam", truth)
        self.medsam.assert_called_once()
        _, checkpoint, box, device = self.medsam.call_args.args
        self.assertEqual(checkpoint, self.root / "medsam.pth")
        self.assertEqual(box, (2, 1, 22, 20))
        self.assertEqual(device.type, "cpu")
        np.testing.assert_array_equal(raw, truth * 255)
        np.testing.assert_array_equal(scored, raw)
        self.assertEqual(summary["dice"], 1.0)

    def test_empty_truth_skips_predictor(self):
        summary, raw, scored = self.evaluate_case("medsam", np.zeros((8, 8), dtype=bool))
        self.medsam.assert_not_called()
        self.assertFalse(raw.any())
        self.assertFalse(scored.any())
        self.assertEqual(summary["dice"], 1.0)
        self.assertEqual(summary["hd95"], 0.0)

    def test_fov_excludes_both_false_positive_and_false_negative(self):
        roi = np.zeros((8, 8), dtype=bool)
        roi[2:6, 2:6] = True
        truth = np.eye(8, dtype=bool)
        prediction = truth & roi
        prediction[0, 7] = True
        self.medsam.return_value = np.where(prediction, 0.8, 0.2).astype(np.float32)
        summary, raw, scored = self.evaluate_case("medsam", truth, roi)
        np.testing.assert_array_equal(raw, prediction * 255)
        np.testing.assert_array_equal(scored, (truth & roi) * 255)
        self.assertEqual(summary["precision"], 1.0)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["hd95"], 0.0)
