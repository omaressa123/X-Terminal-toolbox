import asyncio
import unittest

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.main import _store_image, api_compare, apply_deblur


class ImageFeatureTests(unittest.TestCase):
    def test_compare_reports_metrics_for_equal_sized_images(self):
        source = Image.new("RGB", (4, 4), (10, 10, 10))
        result = Image.new("RGB", (4, 4), (11, 10, 10))
        source_id = _store_image(source, "source.png")
        result_id = _store_image(result, "result.png")

        comparison = asyncio.run(api_compare(source_id, result_id))

        self.assertTrue(comparison["dimensions_match"])
        self.assertAlmostEqual(comparison["metrics"]["mse"], 1 / 3)
        self.assertFalse(comparison["metrics"]["identical"])

    def test_compare_omits_metrics_for_different_dimensions(self):
        source_id = _store_image(Image.new("RGB", (4, 4)), "source.png")
        result_id = _store_image(Image.new("RGB", (3, 4)), "result.png")

        comparison = asyncio.run(api_compare(source_id, result_id))

        self.assertFalse(comparison["dimensions_match"])
        self.assertIsNone(comparison["metrics"])

    def test_deblur_preserves_dimensions_and_rejects_invalid_parameters(self):
        pixels = np.zeros((16, 16, 3), dtype=np.uint8)
        pixels[4:12, 4:12] = 255
        image = Image.fromarray(pixels)

        restored = apply_deblur(image, blur_sigma=1.0, regularization=0.01)

        self.assertEqual(restored.size, image.size)
        with self.assertRaises(HTTPException):
            apply_deblur(image, blur_sigma="not-a-number")


if __name__ == "__main__":
    unittest.main()
