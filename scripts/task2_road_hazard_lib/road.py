from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from sam3.model.sam3_image_processor import Sam3Processor

from .constants import (
    DEFAULT_ROAD_MASK_MODE,
    DEFAULT_ROAD_MAX_MASK_FRAME_RATIO,
    DEFAULT_ROAD_REFRESH_INTERVAL_SECONDS,
    DEFAULT_ROAD_TEMPORAL_FILL_CLOSE_PIXELS,
    DEFAULT_ROAD_TEMPORAL_FILL_MIN_OVERLAP_RATIO,
    ROAD_PROMPTS,
)
from .geometry import fill_scanline_gaps, intersect_area, close_mask
from .runtime import infer_prompt_from_state
from .source_utils import derive_source_id


@dataclass
class RoadMaskState:
    mask: Optional[np.ndarray] = None
    prompt: Optional[str] = None
    updated_frame_index: Optional[int] = None
    updated_timestamp_sec: Optional[float] = None
    source: str = "none"
    observed_area: Optional[int] = None
    temporal_fill_mode: str = "none"
    temporal_overlap_ratio: Optional[float] = None


def road_detection_rank(detections):
    if not detections:
        return (-1.0, -1, -1.0)
    weighted_area = sum(
        float(det["score"]) * int(det["area"]) for det in detections
    )
    total_area = sum(det["area"] for det in detections)
    max_score = max(det["score"] for det in detections)
    return (
        weighted_area,
        total_area,
        max_score,
    )


def choose_best_road_mask_from_dets(prompt_dets: Dict[str, List[Dict[str, Any]]]):
    """Pick the best road prompt from precomputed per-prompt detections.

    ``prompt_dets`` maps each road prompt to its detection list (same shape as
    :func:`infer_prompt_from_state`). Splitting this out lets the batched clip path
    feed detections decoded in one cross-frame grounding pass, while the live
    single-image path still decodes on demand via :func:`choose_best_road_mask` --
    both share this ranking/combine so the road ROI is identical either way.
    """
    best_prompt = None
    best_detections = []
    for prompt in ROAD_PROMPTS:
        detections = prompt_dets.get(prompt, [])
        if detections and road_detection_rank(detections) > road_detection_rank(
            best_detections
        ):
            best_prompt = prompt
            best_detections = detections

    if best_detections:
        combined = None
        for det in best_detections:
            if combined is None:
                combined = det["mask"].copy()
            else:
                combined = np.logical_or(combined, det["mask"])
        return combined, best_prompt, best_detections
    return None, None, []


def choose_best_road_mask(processor: Sam3Processor, base_state: Dict[str, Any]):
    prompt_dets = {
        prompt: infer_prompt_from_state(processor, base_state, prompt)
        for prompt in ROAD_PROMPTS
    }
    return choose_best_road_mask_from_dets(prompt_dets)


def parse_road_polygon(raw_polygon: Optional[str]) -> Optional[List[Tuple[float, float]]]:
    if not raw_polygon:
        return None

    points = []
    for token in raw_polygon.replace(";", " ").split():
        try:
            x_str, y_str = token.split(",", 1)
            points.append((float(x_str), float(y_str)))
        except ValueError as exc:
            raise ValueError(
                "Road polygon must look like 'x1,y1;x2,y2;x3,y3'."
            ) from exc

    if len(points) < 3:
        raise ValueError("Road polygon fallback needs at least three points.")
    return points


def polygon_to_mask(image_size: Tuple[int, int], points: Sequence[Tuple[float, float]]):
    width, height = image_size
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.polygon(points, fill=1)
    return np.array(mask_img, dtype=bool)


def resolve_road_mask_cache_path(
    args,
    default_root: Optional[Path] = None,
) -> Optional[Path]:
    if args.road_mask_cache:
        return Path(args.road_mask_cache)
    source_id = getattr(args, "source_id", None) or derive_source_id(args)
    root = Path(default_root if default_root is not None else args.output_dir)
    return root / "road_masks" / f"{source_id}.npz"


def load_road_mask_cache(
    cache_path: Optional[Path],
    image_size: Tuple[int, int],
    frame_index: Optional[int],
    timestamp_sec: Optional[float],
) -> RoadMaskState:
    state = RoadMaskState()
    if cache_path is None or not cache_path.exists():
        return state

    width, height = image_size
    try:
        data = np.load(cache_path, allow_pickle=False)
        mask = data["mask"].astype(bool)
        metadata_raw = str(data["metadata"].item()) if "metadata" in data else "{}"
        metadata = json.loads(metadata_raw)
    except Exception as exc:  # pragma: no cover - corrupted local cache
        print(f"Warning: failed to load road mask cache {cache_path}: {exc}")
        return state

    if mask.shape != (height, width):
        print(
            "Warning: cached road mask shape "
            f"{mask.shape} does not match current frame {(height, width)}. Ignoring cache."
        )
        return state

    is_legacy_cache = (
        "frame_index" not in metadata and "timestamp_sec" not in metadata
    )
    state.mask = mask
    state.prompt = metadata.get("road_prompt", "cached_road_mask")
    state.updated_frame_index = frame_index
    state.updated_timestamp_sec = timestamp_sec
    state.source = "legacy_cache" if is_legacy_cache else "cache"
    observed_area = metadata.get("road_observed_area")
    state.observed_area = (
        int(observed_area) if observed_area is not None else int(mask.sum())
    )
    state.temporal_fill_mode = metadata.get("road_temporal_fill_mode", "cache")
    state.temporal_overlap_ratio = None
    print(f"Loaded road mask cache: {cache_path}")
    if is_legacy_cache:
        print(
            "Warning: road mask cache was created before refresh-safe cache "
            "metadata was added. If the ROI looks stale, rerun once with "
            "--force-road-refresh to rebuild it from the first processed frame."
        )
    return state


def save_road_mask_cache(
    cache_path: Optional[Path],
    road_mask,
    road_prompt,
    image_size: Tuple[int, int],
    source_id: Optional[str],
    camera_id: Optional[str],
    frame_index: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    road_source: Optional[str] = None,
    road_observed_area: Optional[int] = None,
    road_temporal_fill_mode: Optional[str] = None,
) -> None:
    if cache_path is None or road_mask is None:
        return

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": 1,
        "source_id": source_id,
        "camera_id": camera_id,
        "road_prompt": road_prompt,
        "road_mask_source": road_source,
        "road_mask_area": int(road_mask.sum()),
        "road_observed_area": road_observed_area,
        "road_temporal_fill_mode": road_temporal_fill_mode,
        "image_size": list(image_size),
        "frame_index": frame_index,
        "timestamp_sec": timestamp_sec,
        "saved_unix": time.time(),
    }
    np.savez_compressed(
        cache_path,
        mask=road_mask.astype(np.uint8),
        metadata=json.dumps(metadata, ensure_ascii=True),
    )


def road_mask_refresh_due(
    state: RoadMaskState,
    args,
    frame_index: Optional[int],
    timestamp_sec: Optional[float],
) -> bool:
    if state.mask is None:
        return True

    if getattr(args, "refresh_road_each_sample", False):
        return True

    refresh_interval_sec = float(
        getattr(
            args,
            "road_refresh_interval_seconds",
            DEFAULT_ROAD_REFRESH_INTERVAL_SECONDS,
        )
    )
    if refresh_interval_sec <= 0:
        return False

    if timestamp_sec is None or state.updated_timestamp_sec is None:
        return False

    return timestamp_sec - state.updated_timestamp_sec >= refresh_interval_sec


def temporal_mask_overlap_ratio(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    area_a = int(mask_a.sum())
    area_b = int(mask_b.sum())
    if area_a <= 0 or area_b <= 0:
        return 0.0
    overlap = intersect_area(mask_a, mask_b)
    return overlap / float(max(min(area_a, area_b), 1))


def road_observation_too_large(
    observed_area: int,
    frame_area: int,
    max_ratio: float,
) -> bool:
    """A single road observation covering more than ``max_ratio`` of the frame is
    almost always SAM3 over-segmenting grass/sky/forest as road. ``max_ratio<=0``
    disables the gate."""
    if max_ratio <= 0.0 or frame_area <= 0:
        return False
    return observed_area > max_ratio * float(frame_area)


def _resolve_close_pixels(args) -> int:
    return int(
        getattr(
            args,
            "road_temporal_fill_close_pixels",
            DEFAULT_ROAD_TEMPORAL_FILL_CLOSE_PIXELS,
        )
    )


def stabilize_road_mask(
    fresh_mask: np.ndarray,
    previous_mask: Optional[np.ndarray],
    args,
) -> Tuple[np.ndarray, str, Optional[float]]:
    close_pixels = _resolve_close_pixels(args)

    if previous_mask is None:
        filled_mask, gap_fill_pixels = fill_scanline_gaps(fresh_mask)
        if close_pixels > 0:
            filled_mask = close_mask(filled_mask, close_pixels)
        if gap_fill_pixels > 0:
            return filled_mask, "fresh_gap_fill", None
        return filled_mask, "fresh", None

    overlap_ratio = temporal_mask_overlap_ratio(fresh_mask, previous_mask)
    mode = getattr(args, "road_mask_mode", DEFAULT_ROAD_MASK_MODE)

    if mode == "accumulate":
        # Legacy behaviour: union the fresh ROI into the previous stable mask.
        # Kept for comparison/rollback; grows unboundedly over long runs.
        min_overlap_ratio = max(
            0.0,
            float(
                getattr(
                    args,
                    "road_temporal_fill_min_overlap",
                    DEFAULT_ROAD_TEMPORAL_FILL_MIN_OVERLAP_RATIO,
                )
            ),
        )
        if overlap_ratio < min_overlap_ratio:
            return previous_mask, "keep_previous", overlap_ratio

        filled_mask = np.logical_or(previous_mask, fresh_mask)
        if close_pixels > 0:
            filled_mask = close_mask(filled_mask, close_pixels)

        temporal_added = int(filled_mask.sum()) > int(fresh_mask.sum())
        filled_mask, gap_fill_pixels = fill_scanline_gaps(filled_mask)
        if gap_fill_pixels > 0:
            fill_mode = "temporal_fill_gap_fill" if temporal_added else "gap_fill"
            return filled_mask, fill_mode, overlap_ratio
        if temporal_added:
            return filled_mask, "temporal_fill", overlap_ratio
        return filled_mask, "fresh_compatible", overlap_ratio

    # Default "replace" mode: track the latest good observation. The mask follows
    # camera pan/tilt and never accumulates stale off-road regions. Implausible
    # observations are rejected upstream by the frame-area gate in
    # get_road_mask_for_frame, so whatever reaches here is trusted.
    filled_mask, gap_fill_pixels = fill_scanline_gaps(fresh_mask)
    if close_pixels > 0:
        filled_mask = close_mask(filled_mask, close_pixels)
    if gap_fill_pixels > 0:
        return filled_mask, "fresh_replace_gap_fill", overlap_ratio
    return filled_mask, "fresh_replace", overlap_ratio


def should_save_refreshed_road_mask_cache(
    had_existing_mask: bool,
    temporal_fill_mode: str,
) -> bool:
    if not had_existing_mask:
        return True
    if (
        "fresh_replace" in temporal_fill_mode
        or "temporal_fill" in temporal_fill_mode
        or "gap_fill" in temporal_fill_mode
    ):
        return True
    return False


def get_road_mask_for_frame(
    processor: Sam3Processor,
    image: Image.Image,
    base_state: Dict[str, Any],
    args,
    state: RoadMaskState,
    cache_path: Optional[Path],
    frame_index: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    road_observation: Optional[Tuple[Optional[np.ndarray], Optional[str]]] = None,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    # ``road_observation`` (batched clip path) injects a road mask/prompt already
    # decoded off the shared cross-frame grounding, so this function never touches
    # the GPU; ``base_state`` may be None then. Left None (single-image path), the
    # road prompt is decoded on demand from ``base_state`` below.
    expected_shape = (image.height, image.width)
    if state.mask is not None and state.mask.shape != expected_shape:
        print("Warning: frame size changed; resetting in-memory road mask.")
        state.mask = None
        state.prompt = None
        state.source = "none"
        state.observed_area = None
        state.temporal_fill_mode = "none"
        state.temporal_overlap_ratio = None

    if not road_mask_refresh_due(state, args, frame_index, timestamp_sec):
        return state.mask, state.prompt

    had_existing_mask = state.mask is not None
    previous_mask = state.mask
    previous_prompt = state.prompt
    if not args.quiet:
        print("Inferring road ROI...")

    if road_observation is not None:
        road_mask, road_prompt = road_observation
    elif base_state is not None:
        road_mask, road_prompt, _ = choose_best_road_mask(processor, base_state)
    else:
        # Batch path safety net: the refresh fired but no fresh road decode was
        # supplied for this frame (the clip processor decodes road only on refresh
        # frames and passes it in). Keep the cached ROI rather than touching the GPU.
        return state.mask, state.prompt
    road_source = "sam3"

    if road_mask is None and args.road_polygon_points:
        road_mask = polygon_to_mask(image.size, args.road_polygon_points)
        road_prompt = "fallback_polygon"
        road_source = "polygon"

    if road_mask is None:
        if state.mask is None:
            print("Warning: no road ROI found. Hazard detection will be skipped.")
        else:
            print("Warning: road ROI refresh failed. Keeping previous road mask.")
        return state.mask, state.prompt

    observed_area = int(road_mask.sum())
    frame_area = int(image.width) * int(image.height)
    max_mask_ratio = max(
        0.0,
        float(
            getattr(
                args,
                "road_max_mask_frame_ratio",
                DEFAULT_ROAD_MAX_MASK_FRAME_RATIO,
            )
        ),
    )
    if road_observation_too_large(observed_area, frame_area, max_mask_ratio):
        coverage = observed_area / float(frame_area) if frame_area else 0.0
        if state.mask is not None:
            if not args.quiet:
                print(
                    f"Road observation too large ({observed_area}/{frame_area} = "
                    f"{coverage:.0%} > {max_mask_ratio:.0%}); keeping previous road mask."
                )
            # Advance the refresh clock so we wait a full interval before retrying
            # instead of re-running SAM3 on every frame.
            state.updated_frame_index = frame_index
            state.updated_timestamp_sec = timestamp_sec
            return state.mask, state.prompt
        if not args.quiet:
            print(
                f"Road observation too large ({observed_area}/{frame_area} = "
                f"{coverage:.0%} > {max_mask_ratio:.0%}); skipping road ROI this refresh."
            )
        return None, None

    road_mask, temporal_fill_mode, temporal_overlap_ratio = stabilize_road_mask(
        road_mask,
        previous_mask,
        args,
    )
    if temporal_fill_mode == "keep_previous":
        road_prompt = previous_prompt
        road_source = "temporal_keep_previous"
    elif temporal_fill_mode not in {"fresh", "fresh_compatible"}:
        road_source = f"{road_source}_{temporal_fill_mode}"

    state.mask = road_mask
    state.prompt = road_prompt
    state.updated_frame_index = frame_index
    state.updated_timestamp_sec = timestamp_sec
    state.source = road_source
    state.observed_area = observed_area
    state.temporal_fill_mode = temporal_fill_mode
    state.temporal_overlap_ratio = temporal_overlap_ratio

    if should_save_refreshed_road_mask_cache(
        had_existing_mask,
        temporal_fill_mode,
    ):
        save_road_mask_cache(
            cache_path,
            road_mask,
            road_prompt,
            image.size,
            getattr(args, "source_id", None),
            args.camera_id,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            road_source=road_source,
            road_observed_area=observed_area,
            road_temporal_fill_mode=temporal_fill_mode,
        )

    if not args.quiet:
        print(
            f"Road ROI found with {road_source} prompt '{road_prompt}' "
            f"({int(road_mask.sum())} pixels; observed {observed_area})"
        )
    return state.mask, state.prompt
