# scripts/task2_road_hazard_lib/change_gate.py
"""Frame-change gating for the clip pipeline.

Goal: real-time inference on mostly-static CCTV. Grounding (SAM3 + depth) is the GPU
bottleneck (~70-76% of per-frame cost); on quiet rural rockfall cameras most frames
are identical to the last one we grounded. This module decides, cheaply on the CPU,
whether a clip's road-ROI region changed since the last GROUNDED frame. If nothing
changed, the caller skips the GPU forward and reuses the last frame's filtered
detections; tracker/temporal still advance so dwell-time keeps counting.

Safety (this guards a hazard detector, so every default errs toward grounding):
* The change test runs on EVERY sampled frame of a clip, so a hazard that appears
  mid-clip is never gated away -- the GPU is skipped only when ALL frames are static.
* The diff is taken against the last GROUNDED frame (not the previous frame), so slow
  drift accumulates and eventually trips instead of sneaking under a per-step delta.
* A heartbeat (max_skip_sec) force-regrounds even a fully static scene, bounding the
  worst-case detection latency for anything the coarse diff cannot resolve.
* A small-object floor (min_changed_px) trips on a handful of changed pixels, so a
  distant rock that is too small to move the ratio threshold still grounds.
* Lighting robustness: each frame's ROI is zero-meaned before the diff, so a global
  brightness shift (sun/cloud) cancels while a local object remains.

State is per-camera and touched by exactly one worker thread (mirrors road_state /
tracker ownership), so no lock is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .constants import (
    DEFAULT_CHANGE_GATE_DOWNSCALE,
    DEFAULT_CHANGE_GATE_MIN_ROI_PX,
)


@dataclass
class ChangeGateState:
    """Per-camera gate memory: the last grounded frame's road-ROI signature plus the
    filtered detections to reuse while the scene stays static."""
    last_roi_gray: Optional[np.ndarray] = None        # float32 (h_s, w_s), zero-meaned, off-ROI=0
    last_roi_small_mask: Optional[np.ndarray] = None  # bool (h_s, w_s), downscaled road ROI
    last_grounded_ts: Optional[float] = None
    last_hazard_results: Optional[Dict[str, Any]] = None
    last_road_prompt: Optional[str] = None
    grounded_count: int = 0
    gated_count: int = 0


def _small_size(w: int, h: int, downscale: int) -> Tuple[int, int]:
    long_edge = max(w, h)
    if downscale <= 0 or long_edge <= downscale:
        return w, h
    scale = downscale / float(long_edge)
    return max(1, int(round(w * scale))), max(1, int(round(h * scale)))


def _signature(image: Image.Image, road_mask: Optional[np.ndarray], downscale: int):
    """Downscaled, grayscale, zero-meaned road-ROI signature of a frame.

    Returns ``(gray_small_float32, small_bool_mask)`` with off-ROI pixels zeroed, or
    ``(None, None)`` when there is no usable road ROI."""
    if road_mask is None:
        return None, None
    w, h = image.size
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape != (h, w) or road_mask.shape != (h, w):
        return None, None
    sw, sh = _small_size(w, h, downscale)
    gray_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(
        road_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    if not mask_small.any():
        return None, None
    # zero-mean over the ROI for robustness to global lighting shifts
    gray_small = gray_small - float(gray_small[mask_small].mean())
    gray_small[~mask_small] = 0.0
    return gray_small, mask_small


def remember_grounded(
    state: ChangeGateState,
    image: Image.Image,
    road_mask: Optional[np.ndarray],
    hazard_results: Optional[Dict[str, Any]],
    timestamp_sec: Optional[float],
    road_prompt: Optional[str] = None,
    *,
    downscale: int = DEFAULT_CHANGE_GATE_DOWNSCALE,
) -> None:
    """Store the just-grounded frame as the baseline the next clip diffs against.

    A ``road_mask`` of None (ROI lost this frame) clears the signature so the next
    clip fails open and re-grounds rather than reusing a stale ROI."""
    gray_small, mask_small = _signature(image, road_mask, int(downscale))
    state.last_roi_gray = gray_small
    state.last_roi_small_mask = mask_small
    state.last_hazard_results = hazard_results
    state.last_road_prompt = road_prompt
    state.last_grounded_ts = timestamp_sec
    # grounded_count / gated_count are tallied by the caller in frame units (it knows
    # the clip's frame count); kept here only as observability fields on the state.


def frame_changed(
    image: Image.Image,
    road_mask: Optional[np.ndarray],
    state: ChangeGateState,
    *,
    delta: float,
    ratio: float,
    min_changed_px: int,
    downscale: int,
    min_roi_px: int = DEFAULT_CHANGE_GATE_MIN_ROI_PX,
) -> Tuple[bool, float]:
    """Has the road-ROI region changed vs the last grounded frame?

    Returns ``(changed, fraction_of_roi_changed)``. Fails OPEN (``True``) when there
    is no baseline, the geometry mismatches, or the shared ROI is too small to judge,
    so an uncertain frame is always grounded."""
    if state.last_roi_gray is None or state.last_roi_small_mask is None:
        return True, 1.0
    gray_small, mask_small = _signature(image, road_mask, int(downscale))
    if gray_small is None or gray_small.shape != state.last_roi_gray.shape:
        return True, 1.0
    common = mask_small & state.last_roi_small_mask
    n = int(common.sum())
    if n < int(min_roi_px):
        return True, 1.0
    diff = np.abs(gray_small[common] - state.last_roi_gray[common])
    changed_px = int(np.count_nonzero(diff >= float(delta)))
    fraction = changed_px / float(n)
    changed = (changed_px >= int(min_changed_px)) or (fraction >= float(ratio))
    return changed, fraction
