from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter

from .constants import (
    DEFAULT_ROAD_GAP_FILL_MIN_RUN_PIXELS,
    DEFAULT_ROAD_GAP_FILL_PIXELS,
)
from .runtime import cv2


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection) / float(max(int(union), 1))


def intersect_area(mask_a: np.ndarray, mask_b: np.ndarray) -> int:
    return int(np.logical_and(mask_a, mask_b).sum())


def accepts_absolute_overlap(
    overlap_pixels: int,
    mask_area: int,
    min_overlap_pixels: int,
    max_mask_area: int,
) -> bool:
    if overlap_pixels < min_overlap_pixels:
        return False
    return max_mask_area <= 0 or mask_area <= max_mask_area


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    pixels = max(0, int(pixels))
    if pixels <= 0:
        return mask

    if cv2 is not None:
        kernel_size = 2 * pixels + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    filter_size = 2 * pixels + 1
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.array(mask_img.filter(ImageFilter.MaxFilter(filter_size))) > 0


def boundary_pixels(mask: np.ndarray) -> np.ndarray:
    """Return the 1-pixel inner perimeter of a boolean mask.

    Equivalent to `mask & ~erode(mask, 1)`. Uses cv2 when available; otherwise
    falls back to PIL MinFilter for parity with dilate_mask/close_mask.
    """
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)

    if not mask.any():
        return np.zeros_like(mask, dtype=bool)

    if cv2 is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        return mask & ~eroded

    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    eroded = np.array(mask_img.filter(ImageFilter.MinFilter(3))) > 0
    return mask & ~eroded


def close_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    pixels = max(0, int(pixels))
    if pixels <= 0:
        return mask

    if cv2 is not None:
        kernel_size = 2 * pixels + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1,
        ).astype(bool)

    filter_size = 2 * pixels + 1
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    closed = mask_img.filter(ImageFilter.MaxFilter(filter_size)).filter(
        ImageFilter.MinFilter(filter_size)
    )
    return np.array(closed) > 0


def fill_scanline_gaps(
    mask: np.ndarray,
    max_gap_pixels: int = DEFAULT_ROAD_GAP_FILL_PIXELS,
    min_run_pixels: int = DEFAULT_ROAD_GAP_FILL_MIN_RUN_PIXELS,
) -> Tuple[np.ndarray, int]:
    max_gap_pixels = max(0, int(max_gap_pixels))
    min_run_pixels = max(1, int(min_run_pixels))
    if max_gap_pixels <= 0:
        return mask, 0

    filled = mask.copy()
    added_pixels = 0
    height = mask.shape[0]
    for y in range(height):
        xs = np.flatnonzero(mask[y])
        if xs.size < 2:
            continue

        split_at = np.flatnonzero(np.diff(xs) > 1)
        if split_at.size == 0:
            continue

        run_starts = np.r_[xs[0], xs[split_at + 1]]
        run_ends = np.r_[xs[split_at], xs[-1]]
        run_lengths = run_ends - run_starts + 1

        for i in range(len(run_starts) - 1):
            gap_start = int(run_ends[i] + 1)
            gap_end = int(run_starts[i + 1] - 1)
            gap_len = gap_end - gap_start + 1
            if gap_len <= 0 or gap_len > max_gap_pixels:
                continue
            if min(run_lengths[i], run_lengths[i + 1]) < min_run_pixels:
                continue
            filled[y, gap_start : gap_end + 1] = True
            added_pixels += gap_len

    return filled, added_pixels
