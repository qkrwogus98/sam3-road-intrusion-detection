# scripts/task2_road_hazard_lib/person.py
"""Road-person detection helpers.

A person standing/walking on the road rises ABOVE the road plane, so the surface
hazard filters (depth consistency, full-mask road overlap) reject them. Instead we
keep a person only if the BOTTOM band of their mask (the feet) overlaps the road.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .constants import (
    DEFAULT_PERSON_FOOT_BAND_RATIO,
    DEFAULT_PERSON_MIN_FOOT_OVERLAP_PIXELS,
    DEFAULT_ROAD_EXPAND_PIXELS,
)
from .geometry import dilate_mask, intersect_area


def feet_on_road(
    mask: Optional[np.ndarray],
    road_mask: Optional[np.ndarray],
    *,
    band_ratio: float = DEFAULT_PERSON_FOOT_BAND_RATIO,
    expand_pixels: int = 0,
    min_foot_overlap_pixels: int = DEFAULT_PERSON_MIN_FOOT_OVERLAP_PIXELS,
) -> bool:
    """True if the bottom ``band_ratio`` of ``mask`` overlaps ``road_mask``.

    The band is measured from the mask's own bounding box, so it tracks the
    person's feet regardless of where they stand in the frame. ``expand_pixels``
    dilates the road mask first to tolerate road-edge jitter.
    """
    if mask is None or road_mask is None:
        return False
    rows = np.where(mask.any(axis=1))[0]
    if rows.size == 0:
        return False
    y_top, y_bottom = int(rows[0]), int(rows[-1])
    height = y_bottom - y_top + 1
    band_h = max(1, int(round(height * band_ratio)))
    band_top = y_bottom - band_h + 1

    foot = np.zeros_like(mask, dtype=bool)
    foot[band_top:y_bottom + 1, :] = mask[band_top:y_bottom + 1, :]

    road = dilate_mask(road_mask, expand_pixels) if expand_pixels > 0 else road_mask
    return intersect_area(foot, road) >= min_foot_overlap_pixels


def persons_on_road(
    detections: List[Dict[str, Any]],
    road_mask: Optional[np.ndarray],
    args,
) -> List[Dict[str, Any]]:
    """Return the subset of person detections whose feet are on the road.

    Reads tuning from ``args`` (falling back to constants) so it matches the rest
    of the pipeline's configuration. No depth check is applied.
    """
    if road_mask is None or not detections:
        return []
    band_ratio = getattr(args, "person_foot_band_ratio", DEFAULT_PERSON_FOOT_BAND_RATIO)
    expand_pixels = getattr(args, "road_expand_pixels", DEFAULT_ROAD_EXPAND_PIXELS)
    min_overlap = getattr(
        args, "person_min_foot_overlap_pixels", DEFAULT_PERSON_MIN_FOOT_OVERLAP_PIXELS
    )
    return [
        det
        for det in detections
        if feet_on_road(
            det.get("mask"),
            road_mask,
            band_ratio=band_ratio,
            expand_pixels=expand_pixels,
            min_foot_overlap_pixels=min_overlap,
        )
    ]
