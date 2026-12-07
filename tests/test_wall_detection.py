import unittest

import numpy as np
from PIL import Image, ImageDraw

from wall_detection import analyze_walls, compare_masks, detect_ground_truth, make_overlay


class WallDetectionTests(unittest.TestCase):
    def test_detects_long_horizontal_and_vertical_runs(self) -> None:
        image = Image.new("RGB", (64, 64), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 18, 45, 20), fill="black")
        draw.rectangle((40, 30, 42, 58), fill="black")

        result = analyze_walls(image, threshold=100, min_run=12)

        self.assertGreater(result.horizontal_runs, 0)
        self.assertGreater(result.vertical_runs, 0)
        self.assertGreater(result.wall_pixels, 0)
        self.assertTrue(result.mask[19, 20])
        self.assertTrue(result.mask[40, 41])

    def test_filters_runs_shorter_than_minimum(self) -> None:
        image = Image.new("RGB", (32, 32), "white")
        ImageDraw.Draw(image).line((3, 10, 8, 10), fill="black", width=1)

        result = analyze_walls(image, threshold=100, min_run=10)

        self.assertEqual(result.wall_pixels, 0)

    def test_benchmark_scores_and_empty_ground_truth(self) -> None:
        predicted = np.array([[True, True], [False, False]])
        truth = np.array([[True, False], [True, False]])

        scores = compare_masks(predicted, truth)

        self.assertEqual(scores.precision, 0.5)
        self.assertEqual(scores.recall, 0.5)
        self.assertEqual(scores.f1, 0.5)
        self.assertEqual(scores.iou, 1 / 3)
        self.assertIsNone(compare_masks(np.zeros((2, 2)), np.zeros((2, 2))).iou)

    def test_ground_truth_and_overlay_preserve_dimensions(self) -> None:
        image = Image.new("RGB", (16, 16), "white")
        ImageDraw.Draw(image).line((2, 8, 13, 8), fill="black", width=2)
        truth = detect_ground_truth(image)
        overlay = make_overlay(image, truth)

        self.assertEqual(truth.shape, (16, 16))
        self.assertEqual(overlay.size, image.size)
        self.assertTrue(truth[8, 8])

    def test_rejects_mismatched_masks(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching dimensions"):
            compare_masks(np.zeros((2, 2)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
