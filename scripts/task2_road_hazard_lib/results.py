from __future__ import annotations

from typing import Dict, Optional, Sequence


def hazard_counts(hazard_results) -> Dict[str, int]:
    return {category: len(detections) for category, detections in hazard_results.items()}


def serialize_results(
    image_path,
    source,
    source_id,
    camera_id,
    frame_index,
    timestamp_sec,
    wall_time_unix,
    road_prompt,
    road_mask,
    road_source,
    road_observed_area,
    road_temporal_fill_mode,
    road_temporal_overlap_ratio,
    hazard_results,
    yolo_info=None,
    confirmed_categories: Optional[Sequence[str]] = None,
    tracking_summary: Optional[dict] = None,
):
    output = {
        "source": str(source) if source is not None else None,
        "source_id": source_id,
        "camera_id": camera_id,
        "frame_index": frame_index,
        "timestamp_sec": timestamp_sec,
        "wall_time_unix": wall_time_unix,
        "image_path": str(image_path) if image_path is not None else None,
        "road_prompt": road_prompt,
        "road_mask_source": road_source,
        "road_mask_found": road_mask is not None,
        "road_mask_area": int(road_mask.sum()) if road_mask is not None else 0,
        "road_observed_area": road_observed_area,
        "road_temporal_fill_mode": road_temporal_fill_mode,
        "road_temporal_overlap_ratio": road_temporal_overlap_ratio,
        "hazard_counts": hazard_counts(hazard_results),
        "confirmed_hazard_categories": list(confirmed_categories or []),
        "hazard_results": {},
        "yolo": yolo_info,
        "unique_hazard_count": (tracking_summary or {}).get("unique_hazard_count", 0),
        "unique_hazard_count_by_category": (tracking_summary or {}).get(
            "unique_hazard_count_by_category", {}
        ),
        "active_tracks": (tracking_summary or {}).get("active_tracks", []),
        "new_hazard_track_ids": (tracking_summary or {}).get("new_track_ids", []),
    }
    for category, detections in hazard_results.items():
        output["hazard_results"][category] = [
            {
                "prompt": det.get("prompt", ""),
                "score": det["score"],
                "box": det["box"],
                "area": det["area"],
                "road_overlap_ratio": det.get("road_overlap_ratio", 0.0),
                "road_overlap_pixels": det.get("road_overlap_pixels", 0),
                "road_coverage_ratio": det.get("road_coverage_ratio", 0.0),
                "road_near_overlap_ratio": det.get("road_near_overlap_ratio", 0.0),
                "road_near_overlap_pixels": det.get("road_near_overlap_pixels", 0),
                "road_near_coverage_ratio": det.get(
                    "road_near_coverage_ratio",
                    0.0,
                ),
                "roi_acceptance": det.get("roi_acceptance"),
                "depth_check": det.get("depth_check"),
                "track_id": det.get("track_id"),
            }
            for det in detections
        ]
    return output
