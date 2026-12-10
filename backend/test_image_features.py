import asyncio
import json
import unittest

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.advanced_image_ops import LAPLACIAN_3X3, SOBEL_KERNELS, process_advanced
from backend.main import _decode_upload, _store_image, api_compare, api_process, apply_deblur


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

    def test_spatial_kernels_are_zero_sum_and_sobel_preserves_ignored_border(self):
        self.assertEqual(int(LAPLACIAN_3X3.sum()), 0)
        self.assertTrue(all(int(kernel.sum()) == 0 for kernel in SOBEL_KERNELS.values()))
        pixels = np.zeros((9, 9), dtype=np.uint8)
        pixels[2:7, 4:] = 255
        image = Image.fromarray(pixels).convert("RGB")
        before = np.asarray(image).copy()

        result, details, visualizations = process_advanced(image, "sobel", {"kernel_size": 3})

        output = np.asarray(result)
        self.assertTrue(np.array_equal(output[0], before[0]))
        self.assertTrue(np.array_equal(output[-1], before[-1]))
        self.assertEqual(details["magnitude"], "sqrt(Gx^2 + Gy^2)")
        self.assertEqual(len(visualizations), 3)
        self.assertTrue(np.array_equal(np.asarray(image), before))

    def test_normalization_and_fixed_threshold_use_expected_ranges(self):
        constant = Image.new("RGB", (4, 3), (80, 80, 80))
        normalized, details, _ = process_advanced(constant, "normalize", {})
        self.assertTrue(np.all(np.asarray(normalized) == 0))
        self.assertEqual(details["minimum_input"], details["maximum_input"])

        values = np.array([[10, 127, 128, 255]], dtype=np.uint8)
        thresholded, _, _ = process_advanced(Image.fromarray(values), "threshold_segment", {"threshold": 127})
        self.assertEqual(np.asarray(thresholded)[0, :, 0].tolist(), [0, 0, 255, 255])

    def test_iterative_threshold_matches_lecture_example(self):
        pixels = np.array([
            [80, 160, 200, 100, 80],
            [125, 250, 255, 130, 100],
            [70, 160, 250, 140, 70],
            [80, 180, 255, 110, 50],
            [90, 140, 255, 255, 200],
        ], dtype=np.uint8)
        result, details, _ = process_advanced(Image.fromarray(pixels), "threshold_iterative", {
            "initial_threshold": float(pixels.mean()),
            "tolerance": 0.01,
            "max_iterations": 100,
        })

        # The lecture's matrix has a lower-class mean of 97.5 (not the printed 91),
        # which gives the mathematically consistent threshold (220 + 97.5) / 2.
        self.assertAlmostEqual(details["threshold"], 158.75, places=2)
        self.assertGreater(details["iterations"], 0)
        self.assertEqual(np.asarray(result)[0, 0, 0], 0)
        self.assertEqual(np.asarray(result)[0, 1, 0], 255)

    def test_region_growing_uses_four_connectivity_and_validates_seed(self):
        pixels = np.array([
            [10, 11, 0],
            [11, 10, 0],
            [0, 0, 10],
        ], dtype=np.uint8)
        image = Image.fromarray(pixels)
        result, details, _ = process_advanced(image, "region_grow", {
            "seed_x": 0,
            "seed_y": 0,
            "similarity_threshold": 1,
            "similarity_mode": "seed",
        })
        mask = np.asarray(result)[:, :, 0]
        self.assertEqual(details["connectivity"], 4)
        self.assertEqual(details["region_pixels"], 4)
        self.assertEqual(mask[2, 2], 0)
        with self.assertRaises(ValueError):
            process_advanced(image, "region_grow", {"seed_x": 3, "seed_y": 0})

    def test_order_statistics_ignore_padding_and_preserve_border(self):
        pixels = np.arange(25, dtype=np.uint8).reshape(5, 5)
        image = Image.fromarray(pixels).convert("RGB")
        for operation, expected in (("minimum", 6), ("median", 12), ("maximum", 18)):
            result, details, _ = process_advanced(image, operation, {"kernel_size": 3})
            output = np.asarray(result)[:, :, 0]
            self.assertEqual(int(output[2, 2]), expected)
            self.assertTrue(np.array_equal(output[0], pixels[0]))
            self.assertTrue(np.array_equal(output[-1], pixels[-1]))
            self.assertEqual(details["border_policy"], "preserve original border pixels")

    def test_morphological_operations_use_binary_structuring_elements(self):
        pixels = np.zeros((9, 9), dtype=np.uint8)
        pixels[3:6, 3:6] = 255
        image = Image.fromarray(pixels)
        erosion, erode_details, _ = process_advanced(image, "morph_erosion", {})
        dilation, dilate_details, _ = process_advanced(image, "morph_dilation", {})
        gradient, _, _ = process_advanced(image, "morph_gradient", {})
        opening, _, _ = process_advanced(image, "morph_opening", {})
        closing, _, _ = process_advanced(image, "morph_closing", {})

        self.assertEqual(np.count_nonzero(np.asarray(erosion)[:, :, 0]), 1)
        self.assertGreater(np.count_nonzero(np.asarray(dilation)[:, :, 0]), np.count_nonzero(pixels))
        self.assertGreater(np.count_nonzero(np.asarray(gradient)[:, :, 0]), 0)
        self.assertEqual(np.count_nonzero(np.asarray(opening)[:, :, 0]), np.count_nonzero(pixels))
        self.assertEqual(np.count_nonzero(np.asarray(closing)[:, :, 0]), np.count_nonzero(pixels))
        self.assertEqual(erode_details["structuring_element"], [[1, 1, 1]] * 3)
        self.assertEqual(dilate_details["shape"], "square")

    def test_frequency_pipeline_returns_idft_and_intermediate_visualizations(self):
        pixels = np.zeros((8, 10), dtype=np.uint8)
        pixels[2:6, 3:7] = 255
        image = Image.fromarray(pixels)
        result, details, visualizations = process_advanced(image, "frequency_lowpass", {"cutoff": 2})

        self.assertEqual(result.size, image.size)
        self.assertEqual(len(visualizations), 5)
        self.assertEqual(details["filter"], "ideal circular low-pass")
        self.assertGreaterEqual(details["optimal_dft_size"][0], image.width)
        self.assertGreaterEqual(details["optimal_dft_size"][1], image.height)
        self.assertEqual(visualizations[2]["name"], "ideal_low_pass_mask")

    def test_huffman_lossless_round_trip_and_lossy_metrics(self):
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[:4] = (20, 80, 160)
        pixels[4:] = (200, 120, 40)
        image = Image.fromarray(pixels)
        lossless, exact, visuals = process_advanced(image, "compress_huffman", {"mode": "lossless"})
        self.assertTrue(np.array_equal(np.asarray(lossless), pixels))
        self.assertEqual(exact["mse"], 0)
        self.assertTrue(exact["psnr_infinite"])
        self.assertGreater(exact["compression_ratio"], 0)
        self.assertAlmostEqual(sum(entry["probability"] for entry in exact["histogram"]), 1.0)
        self.assertEqual(len(visuals), 2)

        lossy, metrics, visuals = process_advanced(image, "compress_huffman", {
            "mode": "lossy",
            "quantization_step": 32,
        })
        self.assertEqual(lossy.size, image.size)
        self.assertGreater(metrics["mse"], 0)
        self.assertGreater(metrics["rmse"], 0)
        self.assertIsNotNone(metrics["psnr_db"])
        self.assertEqual(len(visuals), 3)

    def test_advanced_api_analysis_and_invalid_upload(self):
        image_id = _store_image(Image.new("L", (4, 4), 90), "sample.png")
        response = asyncio.run(api_process(
            "lab11",
            "threshold_segment",
            image_id=image_id,
            params=json.dumps({"threshold": 80}),
            analysis=True,
        ))
        payload = json.loads(response.body)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["results"]["foreground_pixels"], 16)
        self.assertEqual(payload["visualizations"][0]["name"], "segmentation_mask")

        with self.assertRaises(HTTPException) as error:
            asyncio.run(api_process(
                "lab11",
                "threshold_segment",
                image_id=image_id,
                params=json.dumps({"threshold": 256}),
                analysis=True,
            ))
        self.assertEqual(error.exception.status_code, 400)
        with self.assertRaises(HTTPException):
            _decode_upload(b"not an image")


if __name__ == "__main__":
    unittest.main()
