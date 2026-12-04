from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set

from sam3.model.sam3_image_processor import Sam3Processor

from .constants import (
    DEFAULT_ABSOLUTE_OVERLAP_MAX_AREA,
    DEFAULT_DEDUPE_IOU,
    DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
    DEFAULT_MAX_ROAD_COVERAGE_RATIO,
    DEFAULT_MIN_MASK_AREA,
    DEFAULT_MIN_ROAD_OVERLAP_PIXELS,
    DEFAULT_ROAD_EXPAND_PIXELS,
    DEFAULT_ROAD_OVERLAP_RATIO,
    HAZARD_PROMPTS,
    ROAD_PROMPTS,
    ROAD_SURFACE_CONFUSION_CATEGORIES,
    VEHICLE_CLASSES,
)
from .geometry import accepts_absolute_overlap, dilate_mask, intersect_area, mask_iou
from .runtime import YOLO, infer_prompt_from_state, infer_prompts_batched


class TemporalConfirmation:
    """Simple category-level persistence check across sampled frames."""

    def __init__(self, window: int = 1, min_hits: int = 1):
        self.window = max(1, int(window))
        self.min_hits = max(1, int(min_hits))
        self.history: List[Set[str]] = []

    def update(self, hazard_results: Dict[str, List[Dict[str, Any]]]) -> List[str]:
        present = {category for category, detections in hazard_results.items() if detections}
        self.history.append(present)
        if len(self.history) > self.window:
            self.history = self.history[-self.window :]

        if self.min_hits <= 1:
            return sorted(present)

        confirmed = []
        for category in HAZARD_PROMPTS:
            hits = sum(category in frame_categories for frame_categories in self.history)
            if hits >= self.min_hits:
                confirmed.append(category)
        return confirmed


def dedupe_detections(
    detections: Sequence[Dict[str, Any]],
    max_detections: int,
    iou_threshold: float = DEFAULT_DEDUPE_IOU,
) -> List[Dict[str, Any]]:
    ordered = sorted(
        detections,
        key=lambda det: (-float(det["score"]), int(det["area"])),
    )
    kept = []
    for det in ordered:
        if any(mask_iou(det["mask"], prev["mask"]) >= iou_threshold for prev in kept):
            continue
        kept.append(det)
        if len(kept) >= max_detections:
            break
    return kept


def known_prompt_lists() -> List[List[str]]:
    """Every distinct prompt list the pipeline feeds to ``forward_text``.

    Pre-encode all of these before offloading the text encoder so no forward_text
    cache miss happens afterward. Road prompts are decoded one at a time
    (choose_best_road_mask), hazards as the flattened list, and the batched clip
    path as road+hazard combined.
    """
    road = list(ROAD_PROMPTS)
    hazard = [prompt for _, prompt in flat_hazard_prompts()]
    lists: List[List[str]] = [[prompt] for prompt in road]
    lists.append(hazard)
    lists.append(road + hazard)
    return lists


def flat_hazard_prompts() -> List[tuple]:
    """All hazard prompts flattened to ``(category, prompt)`` pairs, in fixed order.

    Shared by the single-image and batched-clip paths so both feed the grounding
    forward the same prompt list and regroup its output identically.
    """
    return [
        (category, prompt)
        for category, prompts in HAZARD_PROMPTS.items()
        for prompt in prompts
    ]


def group_hazard_dets(
    category_prompts: Sequence[tuple],
    per_prompt: Sequence[List[Dict[str, Any]]],
    max_detections_per_category: int = DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
    dedupe_iou: float = DEFAULT_DEDUPE_IOU,
):
    """Regroup per-prompt detections back into per-category, deduped results.

    ``per_prompt`` is aligned with ``category_prompts`` (the flattened prompt list).
    Pulled out of :func:`detect_hazard_evidence` so the batched clip path can reuse
    the exact regroup/dedupe after a cross-frame grounding decode.
    """
    prefilter_limit = max(20, int(max_detections_per_category) * 4)
    grouped = {category: [] for category in HAZARD_PROMPTS}
    for (category, _), detections in zip(category_prompts, per_prompt):
        grouped[category].extend(detections)
    return {
        category: dedupe_detections(
            grouped[category],
            max_detections=prefilter_limit,
            iou_threshold=dedupe_iou,
        )
        for category in HAZARD_PROMPTS
    }


def detect_hazard_evidence(
    processor: Sam3Processor,
    base_state: Dict[str, Any],
    max_detections_per_category: int = DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
    dedupe_iou: float = DEFAULT_DEDUPE_IOU,
):
    # Flatten all category prompts and run them in ONE batched grounding forward
    # (~1.9x faster than one decode per prompt), then regroup by category. The
    # backbone is already cached in base_state, so this only batches the decode.
    category_prompts = flat_hazard_prompts()
    per_prompt = infer_prompts_batched(
        processor, base_state, [prompt for _, prompt in category_prompts]
    )
    return group_hazard_dets(
        category_prompts, per_prompt, max_detections_per_category, dedupe_iou
    )


def is_road_surface_confusion(
    category: str,
    overlap_ratio: float,
    road_coverage_ratio: float,
    max_road_coverage_ratio: float,
    mask_area: int,
    road_area: int,
) -> bool:
    if category not in ROAD_SURFACE_CONFUSION_CATEGORIES:
        return False
    if max_road_coverage_ratio <= 0:
        return False
    if road_coverage_ratio < max_road_coverage_ratio:
        return False

    oversized_candidate = mask_area >= road_area
    return (
        overlap_ratio >= max_road_coverage_ratio
        or oversized_candidate
    )


def filter_by_road_roi(
    hazard_results,
    road_mask,
    overlap_ratio=DEFAULT_ROAD_OVERLAP_RATIO,
    min_road_overlap_pixels=DEFAULT_MIN_ROAD_OVERLAP_PIXELS,
    road_expand_pixels=DEFAULT_ROAD_EXPAND_PIXELS,
    absolute_overlap_max_area=DEFAULT_ABSOLUTE_OVERLAP_MAX_AREA,
    max_road_coverage_ratio=DEFAULT_MAX_ROAD_COVERAGE_RATIO,
    min_mask_area=DEFAULT_MIN_MASK_AREA,
):
    if road_mask is None:
        return hazard_results

    filtered = {}
    road_area = int(road_mask.sum())
    expanded_road_masks: Dict[int, np.ndarray] = {}
    for category, detections in hazard_results.items():
        kept = []
        category_overlap_ratio = overlap_ratio
        category_expand_pixels = road_expand_pixels
        for det in detections:
            area = det["area"]
            if area < min_mask_area:
                continue
            overlap = intersect_area(det["mask"], road_mask)
            ratio = overlap / float(max(area, 1))
            road_coverage_ratio = overlap / float(max(road_area, 1))

            accepted = ratio >= category_overlap_ratio or overlap >= min_road_overlap_pixels
            acceptance = "road_overlap" if accepted else None
            if accepted and overlap >= min_road_overlap_pixels and ratio < category_overlap_ratio:
                acceptance = "road_overlap_pixels"
            near_overlap = overlap
            near_ratio = ratio
            near_road_coverage_ratio = road_coverage_ratio

            if category_expand_pixels > 0 and not accepted:
                if category_expand_pixels not in expanded_road_masks:
                    expanded_road_masks[category_expand_pixels] = dilate_mask(
                        road_mask,
                        category_expand_pixels,
                    )
                expanded_road_mask = expanded_road_masks[category_expand_pixels]
                near_overlap = intersect_area(det["mask"], expanded_road_mask)
                near_ratio = near_overlap / float(max(area, 1))
                near_road_coverage_ratio = near_overlap / float(max(road_area, 1))
                accepted = (
                    near_ratio >= category_overlap_ratio
                    or accepts_absolute_overlap(
                        near_overlap,
                        area,
                        min_road_overlap_pixels,
                        absolute_overlap_max_area,
                    )
                )
                acceptance = "expanded_road_overlap" if accepted else None
                if (
                    accepted
                    and near_overlap >= min_road_overlap_pixels
                    and near_ratio < category_overlap_ratio
                ):
                    acceptance = "expanded_road_overlap_pixels"

            if accepted:
                if is_road_surface_confusion(
                    category,
                    ratio,
                    road_coverage_ratio,
                    max_road_coverage_ratio,
                    area,
                    road_area,
                ):
                    continue
                kept.append(
                    {
                        **det,
                        "road_overlap_ratio": float(ratio),
                        "road_overlap_pixels": int(overlap),
                        "road_coverage_ratio": float(road_coverage_ratio),
                        "road_near_overlap_ratio": float(near_ratio),
                        "road_near_overlap_pixels": int(near_overlap),
                        "road_near_coverage_ratio": float(near_road_coverage_ratio),
                        "roi_acceptance": acceptance,
                    }
                )
        filtered[category] = kept
    return filtered


def limit_hazard_detections(
    hazard_results,
    max_detections_per_category: int = DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
):
    limit = max(1, int(max_detections_per_category))
    limited = {}
    for category, detections in hazard_results.items():
        ordered = sorted(
            detections,
            key=lambda det: (
                -float(det["score"]),
                -int(det.get("road_near_overlap_pixels", det.get("road_overlap_pixels", 0))),
                int(det["area"]),
            ),
        )
        limited[category] = ordered[:limit]
    return limited


def prepare_yolo_model(model_name: str = "yolov8n.pt"):
    if YOLO is None:
        raise RuntimeError(
            "YOLO integration requires the ultralytics package. Install with "
            "'pip install ultralytics'."
        )
    return YOLO(model_name)


def run_yolo(image, model, classes=None, device: Optional[str] = None):
    results = model(image, device=device) if device else model(image)
    detections = []
    if len(results) == 0:
        return detections
    res = results[0]
    boxes = res.boxes
    names = res.names

    for xyxy, conf, cls_id in zip(
        boxes.xyxy.cpu().numpy(),
        boxes.conf.cpu().numpy(),
        boxes.cls.cpu().numpy(),
    ):
        label = names[int(cls_id)] if names is not None else str(int(cls_id))
        if classes is not None and label not in classes:
            continue
        detections.append(
            {
                "label": label,
                "confidence": float(conf),
                "box": [float(x) for x in xyxy.tolist()],
            }
        )
    return detections


def filter_hazard_by_yolo(hazard_results, vehicle_boxes, containment_threshold=0.7):
    """Suppress hazards that are likely the vehicle itself.

    A hazard is dropped only when its bbox is mostly contained inside a vehicle
    bbox (intersection / hazard_area >= containment_threshold). This avoids
    discarding real hazards that merely touch a parked car or pass under it.
    """
    if not vehicle_boxes:
        return hazard_results

    def containment_ratio(hazard_box, vehicle_box):
        x0 = max(hazard_box[0], vehicle_box[0])
        y0 = max(hazard_box[1], vehicle_box[1])
        x1 = min(hazard_box[2], vehicle_box[2])
        y1 = min(hazard_box[3], vehicle_box[3])
        inter_w = max(0.0, x1 - x0)
        inter_h = max(0.0, y1 - y0)
        inter_area = inter_w * inter_h
        hazard_area = max(0.0, (hazard_box[2] - hazard_box[0]) * (hazard_box[3] - hazard_box[1]))
        return inter_area / (hazard_area + 1e-8)

    filtered = {}
    for category, detections in hazard_results.items():
        kept = []
        for det in detections:
            mask_box = det["box"]
            mostly_inside_vehicle = any(
                containment_ratio(mask_box, vehicle_box) >= containment_threshold
                for vehicle_box in vehicle_boxes
            )
            if not mostly_inside_vehicle:
                kept.append(det)
        filtered[category] = kept
    return filtered


def prepare_optional_yolo(args):
    if not args.use_yolo:
        return None
    if YOLO is None:
        print("YOLO is not installed. Skipping YOLO post-filtering.")
        return None
    print(f"Loading YOLO model {args.yolo_model}")
    return prepare_yolo_model(args.yolo_model)
