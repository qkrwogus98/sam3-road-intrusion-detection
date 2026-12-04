from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .runtime import cv2


@dataclass
class TileTransform:
    bbox: Tuple[int, int, int, int]
    scale: float
    pad_left: int
    pad_top: int
    resized_w: int
    resized_h: int
    target_resolution: int


def compute_tile_bbox(
    road_mask: Optional[np.ndarray],
    image_size: Tuple[int, int],
    padding_ratio: float,
    min_bbox_pixels: int,
    max_coverage_ratio: float,
) -> Optional[Tuple[int, int, int, int]]:
    if road_mask is None:
        return None

    ys, xs = np.where(road_mask)
    if xs.size == 0 or ys.size == 0:
        return None

    width, height = image_size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    bbox_w = x1 - x0
    bbox_h = y1 - y0
    pad_x = int(round(bbox_w * max(0.0, padding_ratio)))
    pad_y = int(round(bbox_h * max(0.0, padding_ratio)))

    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(width, x1 + pad_x)
    y1 = min(height, y1 + pad_y)

    bbox_w = x1 - x0
    bbox_h = y1 - y0
    if min(bbox_w, bbox_h) < int(min_bbox_pixels):
        return None

    frame_area = max(width * height, 1)
    if max_coverage_ratio > 0 and (bbox_w * bbox_h) / float(frame_area) >= max_coverage_ratio:
        return None

    return (x0, y0, x1, y1)


def crop_and_letterbox(
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    target_resolution: int,
) -> Tuple[Image.Image, TileTransform]:
    x0, y0, x1, y1 = bbox
    bbox_w = x1 - x0
    bbox_h = y1 - y0

    crop = image.crop((x0, y0, x1, y1))
    long_side = max(bbox_w, bbox_h)
    scale = float(target_resolution) / float(long_side)
    resized_w = max(1, int(round(bbox_w * scale)))
    resized_h = max(1, int(round(bbox_h * scale)))
    resized = crop.resize((resized_w, resized_h), Image.BILINEAR)

    canvas = Image.new("RGB", (target_resolution, target_resolution), (128, 128, 128))
    pad_left = (target_resolution - resized_w) // 2
    pad_top = (target_resolution - resized_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    transform = TileTransform(
        bbox=(x0, y0, x1, y1),
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        resized_w=resized_w,
        resized_h=resized_h,
        target_resolution=target_resolution,
    )
    return canvas, transform


def _resize_mask_to_bbox(mask: np.ndarray, bbox_w: int, bbox_h: int) -> np.ndarray:
    if mask.shape == (bbox_h, bbox_w):
        return mask.astype(bool, copy=False)
    if cv2 is not None:
        resized = cv2.resize(
            mask.astype(np.uint8),
            (bbox_w, bbox_h),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized.astype(bool, copy=False)
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    img = img.resize((bbox_w, bbox_h), Image.NEAREST)
    return np.array(img, dtype=bool)


def remap_mask_to_full(
    tile_mask: np.ndarray,
    transform: TileTransform,
    full_shape: Tuple[int, int],
) -> np.ndarray:
    height, width = full_shape
    x0, y0, x1, y1 = transform.bbox
    bbox_w = x1 - x0
    bbox_h = y1 - y0

    crop_y1 = transform.pad_top + transform.resized_h
    crop_x1 = transform.pad_left + transform.resized_w
    content = tile_mask[transform.pad_top : crop_y1, transform.pad_left : crop_x1]

    mask_bbox = _resize_mask_to_bbox(content, bbox_w, bbox_h)

    full_mask = np.zeros((height, width), dtype=bool)
    full_mask[y0:y1, x0:x1] = mask_bbox
    return full_mask


def _remap_box_to_full(
    tile_box: Sequence[float],
    transform: TileTransform,
) -> List[float]:
    """SAM3 box (target_resolution coord) → original frame coord.

    Clip to bbox bounds because SAM3 may return boxes slightly inside the
    letterbox padding band.
    """
    x0, y0, x1, y1 = transform.bbox
    bbox_w = x1 - x0
    bbox_h = y1 - y0

    bx0 = (float(tile_box[0]) - transform.pad_left) / transform.scale
    by0 = (float(tile_box[1]) - transform.pad_top) / transform.scale
    bx1 = (float(tile_box[2]) - transform.pad_left) / transform.scale
    by1 = (float(tile_box[3]) - transform.pad_top) / transform.scale

    bx0 = float(np.clip(bx0, 0.0, bbox_w))
    by0 = float(np.clip(by0, 0.0, bbox_h))
    bx1 = float(np.clip(bx1, 0.0, bbox_w))
    by1 = float(np.clip(by1, 0.0, bbox_h))

    return [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0]


def remap_detections(
    tile_detections_by_category: Dict[str, List[Dict[str, Any]]],
    transform: TileTransform,
    full_shape: Tuple[int, int],
) -> Dict[str, List[Dict[str, Any]]]:
    remapped: Dict[str, List[Dict[str, Any]]] = {}
    for category, detections in tile_detections_by_category.items():
        kept: List[Dict[str, Any]] = []
        for det in detections:
            full_mask = remap_mask_to_full(det["mask"], transform, full_shape)
            area = int(full_mask.sum())
            if area <= 0:
                continue
            new_box = _remap_box_to_full(det["box"], transform)
            kept.append(
                {
                    **det,
                    "mask": full_mask,
                    "box": new_box,
                    "area": area,
                }
            )
        remapped[category] = kept
    return remapped
