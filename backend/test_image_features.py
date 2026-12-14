import asyncio
import json
import unittest

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.advanced_image_ops import LAPLACIAN_3X3, SOBEL_KERNELS, process_advanced
from backend.main import (
    _decode_upload,
    _store_image,
    api_compare,
    api_process,
    apply_affine,
    apply_bit_plane,
    apply_crop,
    apply_deblur,
    draw_black,
    apply_dynamic_range,
    apply_gray_level_slicing,
    apply_histogram,
    apply_log,
)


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

    def test_log_transform_is_monotonic_and_validates_factor(self):
        pixels = np.array([[[0, 0, 0], [1, 1, 1], [15, 15, 15], [255, 255, 255]]], dtype=np.uint8)
        output = np.asarray(apply_log(Image.fromarray(pixels), c=1.0))[0, :, 0]
        self.assertEqual(int(output[0]), 0)
        self.assertEqual(int(output[-1]), 255)
        self.assertTrue(all(a < b for a, b in zip(output, output[1:])))
        with self.assertRaises(HTTPException):
            apply_log(Image.fromarray(pixels), c=0)

    def test_dynamic_range_stretches_each_channel_to_full_range(self):
        pixels = np.array([[[100, 50, 0], [200, 50, 255]]], dtype=np.uint8)
        output = np.asarray(apply_dynamic_range(Image.fromarray(pixels)))
        # Channel 0: 100..200 -> 0..255; constant channel 1 -> 0; channel 2 already full range.
        self.assertEqual(output[0, 0].tolist(), [0, 0, 0])
        self.assertEqual(output[0, 1].tolist(), [255, 0, 255])

    def test_bit_plane_slicing_selects_requested_bit(self):
        # 10 = 0b1010: bit 1 set, bit 0 clear; 13 = 0b1101: bit 0 set.
        image = Image.fromarray(np.array([[10, 13]], dtype=np.uint8))
        self.assertEqual(np.asarray(apply_bit_plane(image, bit_plane=1))[0, :, 0].tolist(), [255, 0])
        self.assertEqual(np.asarray(apply_bit_plane(image, bit_plane=0))[0, :, 0].tolist(), [0, 255])
        with self.assertRaises(HTTPException):
            apply_bit_plane(image, bit_plane=8)

    def test_gray_level_slicing_supports_both_modes_and_validates_bounds(self):
        image = Image.fromarray(np.array([[[50, 50, 50], [150, 150, 150], [220, 220, 220]]], dtype=np.uint8))
        with_bg = np.asarray(apply_gray_level_slicing(image, 100, 200, "with_background"))
        self.assertEqual(with_bg[0, :, 0].tolist(), [0, 255, 0])
        without_bg = np.asarray(apply_gray_level_slicing(image, 100, 200, "without_background"))
        self.assertEqual(without_bg[0, :, 0].tolist(), [50, 255, 220])
        with self.assertRaises(HTTPException):
            apply_gray_level_slicing(image, 200, 100)

    def test_histogram_display_returns_fixed_size_chart(self):
        chart = apply_histogram(Image.new("RGB", (8, 8), (128, 128, 128)))
        self.assertEqual(chart.size, (512, 220))
        self.assertEqual(chart.mode, "RGB")

    def test_affine_translation_shifts_image_and_validates_scale(self):
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[4, 2] = (255, 255, 255)
        shifted = np.asarray(apply_affine(Image.fromarray(pixels), translate_x=3))
        self.assertEqual(int(shifted[4, 5, 0]), 255)
        self.assertEqual(int(shifted[4, 2, 0]), 0)
        same = np.asarray(apply_affine(Image.fromarray(pixels)))
        self.assertTrue(np.array_equal(same, pixels))
        with self.assertRaises(HTTPException):
            apply_affine(Image.fromarray(pixels), scale=0)

    def test_crop_clamps_out_of_bounds_and_normalizes_reversed_corners(self):
        image = Image.new("RGB", (100, 80), (200, 100, 50))
        self.assertEqual(apply_crop(image, 0, 0, 200, 200).size, (100, 80))
        self.assertEqual(apply_crop(image, 10, 10, 99999, 99999).size, (90, 70))
        self.assertEqual(apply_crop(image, 50, 40, 10, 10).size, (40, 30))
        # UI defaults / cleared fields: 0 or empty means the far edge.
        self.assertEqual(apply_crop(image, 0, 0, 0, 0).size, (100, 80))
        self.assertEqual(apply_crop(image, "", None, "", None).size, (100, 80))
        with self.assertRaises(HTTPException) as error:
            apply_crop(image, 200, 200, 300, 300)
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("100x80", error.exception.detail)
        with self.assertRaises(HTTPException):
            apply_crop(image, 50, 50, 50, 50)

    def test_draw_black_clamps_normalizes_and_tolerates_empty_values(self):
        image = Image.new("RGB", (20, 20), (255, 255, 255))
        drawn = draw_black(image, 10, 10, 5, 5)  # reversed corners
        self.assertEqual(drawn.getpixel((7, 7)), (0, 0, 0))
        self.assertEqual(drawn.getpixel((5, 5)), (0, 0, 0))
        filled = draw_black(image, 0, 0, 100000, 100000)
        self.assertEqual(filled.getpixel((19, 19)), (0, 0, 0))
        defaulted = draw_black(image, "", None, "", None)
        self.assertEqual(defaulted.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(defaulted.getpixel((15, 15)), (255, 255, 255))
        outside = draw_black(image, 100, 100, 200, 200)
        self.assertEqual(outside.getpixel((19, 19)), (255, 255, 255))

    def test_crop_and_draw_black_are_reachable_with_sloppy_params(self):
        image_id = _store_image(Image.new("RGB", (30, 20), (120, 120, 120)), "sample.png")
        for lab_id, operation_id, params in (
            ("lab4", "crop", {"left": 0, "top": 0, "right": 500, "bottom": 500}),
            ("lab4", "crop", {"left": "", "top": "", "right": "", "bottom": ""}),
            ("lab5", "draw_black", {"left": 25, "top": 15, "right": 5, "bottom": 5}),
            ("lab5", "draw_black", {"left": "", "top": "", "right": "", "bottom": ""}),
        ):
            response = asyncio.run(api_process(
                lab_id, operation_id, image_id=image_id, params=json.dumps(params),
            ))
            self.assertEqual(response.status_code, 200, (lab_id, operation_id, params))

    def test_new_operations_are_reachable_through_api(self):
        image_id = _store_image(Image.new("RGB", (4, 4), (150, 150, 150)), "sample.png")
        for lab_id, operation_id in (
            ("lab1", "log_transform"),
            ("lab1", "bit_plane_slicing"),
            ("lab1", "gray_level_slicing"),
            ("lab1", "dynamic_range"),
            ("lab1", "histogram_display"),
            ("lab4", "affine_transform"),
        ):
            response = asyncio.run(api_process(lab_id, operation_id, image_id=image_id, params="{}"))
            self.assertEqual(response.status_code, 200)
            self.assertIn("x-image-id", response.headers)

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
