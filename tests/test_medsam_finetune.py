import unittest

import numpy as np

from smallmedseg.medsam_finetune import _best_threshold, _extract_tile, _stitch_image, _tile_starts


class MedSAMTileTests(unittest.TestCase):
    def test_tile_starts_cover_end_with_requested_overlap(self):
        starts = _tile_starts(565, 256, 192)
        self.assertEqual(starts, [0, 192, 309])
        covered = np.zeros(565, dtype=bool)
        for start in starts:
            covered[start:min(start + 256, 565)] = True
        self.assertTrue(covered.all())

    def test_edge_padding_uses_image_edge_and_empty_mask_background(self):
        image = np.arange(6, dtype=np.uint8).reshape(2, 3)
        padded = _extract_tile(image, 1, 1, 4, is_mask=False)
        self.assertEqual(padded.shape, (4, 4))
        self.assertEqual(int(padded[0, 0]), int(image[1, 1]))
        self.assertEqual(int(padded[-1, -1]), int(image[-1, -1]))

        mask = np.ones((2, 3), dtype=np.uint8)
        padded_mask = _extract_tile(mask, 1, 1, 4, is_mask=True)
        self.assertEqual(int(padded_mask[0, 0]), 1)
        self.assertEqual(int(padded_mask[-1, -1]), 0)

    def test_overlap_stitch_averages_probabilities(self):
        items = [
            {"x": 0, "y": 0, "width": 2, "height": 2},
            {"x": 1, "y": 0, "width": 2, "height": 2},
        ]
        probs = [np.full((2, 2), 0.2, dtype=np.float32), np.full((2, 2), 0.8, dtype=np.float32)]
        stitched = _stitch_image(items, probs, (2, 3))
        np.testing.assert_allclose(stitched[:, 0], 0.2)
        np.testing.assert_allclose(stitched[:, 1], 0.5)
        np.testing.assert_allclose(stitched[:, 2], 0.8)

    def test_validation_threshold_uses_full_image_masks(self):
        truth = np.zeros((4, 4), dtype=bool)
        truth[1:3, 1:3] = True
        probability = np.full((4, 4), 0.05, dtype=np.float32)
        probability[truth] = 0.75
        roi = np.ones_like(truth)
        threshold, dice = _best_threshold([(probability, truth, roi)])
        self.assertGreaterEqual(threshold, 0.5)
        self.assertEqual(dice, 1.0)


if __name__ == "__main__":
    unittest.main()
