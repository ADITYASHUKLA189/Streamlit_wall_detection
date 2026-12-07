"""Small, explainable image-processing helpers for floor-plan wall previews."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class WallAnalysis:
    mask: np.ndarray
    wall_pixels: int
    horizontal_runs: int
    vertical_runs: int


@dataclass(frozen=True)
class MaskScores:
    precision: float | None
    recall: float | None
    f1: float | None
    iou: float | None


def _dark_pixel_mask(image: Image.Image, threshold: int) -> np.ndarray:
    grayscale = image.convert("L")
    binary = Image.fromarray(
        np.where(np.asarray(grayscale) <= threshold, 255, 0).astype(np.uint8)
    )
    closed = binary.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return np.asarray(closed) > 0


def _find_runs(mask: np.ndarray, min_run: int) -> tuple[np.ndarray, int]:
    result = np.zeros_like(mask, dtype=bool)
    run_count = 0

    for row_index, row in enumerate(mask):
        transitions = np.diff(np.pad(row.astype(np.int8), (1, 1)))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        for start, end in zip(starts, ends):
            if end - start >= min_run:
                result[row_index, start:end] = True
                run_count += 1

    return result, run_count


def analyze_walls(image: Image.Image, threshold: int = 110, min_run: int = 14) -> WallAnalysis:
    """Keep connected dark pixels that form a minimum-length horizontal or vertical run."""
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if min_run < 1:
        raise ValueError("min_run must be at least 1")

    candidates = _dark_pixel_mask(image, threshold)
    horizontal, horizontal_runs = _find_runs(candidates, min_run)
    vertical, vertical_runs = _find_runs(candidates.T, min_run)
    combined = horizontal | vertical.T
    return WallAnalysis(
        mask=combined,
        wall_pixels=int(np.count_nonzero(combined)),
        horizontal_runs=horizontal_runs,
        vertical_runs=vertical_runs,
    )


def detect_ground_truth(image: Image.Image, threshold: int = 128) -> np.ndarray:
    """Treat dark pixels in a light-background annotation as the ground-truth foreground."""
    return np.asarray(image.convert("L")) <= threshold


def compare_masks(predicted: np.ndarray, ground_truth: np.ndarray) -> MaskScores:
    """Calculate pixel-level overlap scores; undefined empty-set scores are returned as None."""
    if predicted.shape != ground_truth.shape:
        raise ValueError("predicted and ground-truth masks must have matching dimensions")

    predicted = predicted.astype(bool, copy=False)
    ground_truth = ground_truth.astype(bool, copy=False)
    true_positive = int(np.count_nonzero(predicted & ground_truth))
    predicted_count = int(np.count_nonzero(predicted))
    truth_count = int(np.count_nonzero(ground_truth))
    union = int(np.count_nonzero(predicted | ground_truth))

    precision = true_positive / predicted_count if predicted_count else None
    recall = true_positive / truth_count if truth_count else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision == 0 or recall == 0 else None)
    )
    iou = true_positive / union if union else None
    return MaskScores(precision=precision, recall=recall, f1=f1, iou=iou)


def make_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Blend a teal highlight over the detected mask without changing the source image."""
    base = np.asarray(image.convert("RGB")).copy()
    if mask.shape != base.shape[:2]:
        raise ValueError("image and mask dimensions must match")

    highlight = np.array([20, 184, 166], dtype=np.float32)
    base[mask] = (base[mask].astype(np.float32) * 0.45 + highlight * 0.55).astype(np.uint8)
    return Image.fromarray(base)
