import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from smallmedseg.inference import medsam_probability


class _Encoder:
    def __init__(self):
        self.image = None

    def __call__(self, image):
        self.image = image.detach().cpu()
        return torch.zeros((1, 256, 64, 64), device=image.device)


class _Prompt:
    def __init__(self):
        self.box = None

    def __call__(self, points, boxes, masks):
        self.box = boxes.detach().cpu()
        return torch.zeros((1, 2, 256), device=boxes.device), torch.zeros((1, 256, 64, 64), device=boxes.device)

    def get_dense_pe(self):
        return torch.zeros((1, 256, 64, 64))


class _Decoder:
    def __call__(self, **kwargs):
        return torch.zeros((1, 1, 256, 256)), torch.ones((1, 1))


class _MedSAMStub:
    def __init__(self):
        self.image_encoder = _Encoder()
        self.prompt_encoder = _Prompt()
        self.mask_decoder = _Decoder()


class MedSAMInferenceTests(unittest.TestCase):
    def test_uses_medsam_preprocessing_box_scaling_and_original_size(self):
        model = _MedSAMStub()
        pixels = np.zeros((11, 7, 3), dtype=np.uint8)
        pixels[..., 0] = np.arange(7, dtype=np.uint8)[None, :] * 30
        image = Image.fromarray(pixels)
        with patch("smallmedseg.inference._medsam_model", return_value=model):
            result = medsam_probability(image, Path("medsam.pth"), (1, 2, 5, 8), torch.device("cpu"))
        self.assertEqual(result.shape, (11, 7))
        self.assertAlmostEqual(float(model.image_encoder.image.min()), 0.0, places=5)
        self.assertAlmostEqual(float(model.image_encoder.image.max()), 1.0, places=5)
        expected = np.asarray([[[1 / 7 * 1024, 2 / 11 * 1024, 5 / 7 * 1024, 8 / 11 * 1024]]], dtype=np.float32)
        np.testing.assert_allclose(model.prompt_encoder.box.numpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(result, 0.5)


if __name__ == "__main__":
    unittest.main()
