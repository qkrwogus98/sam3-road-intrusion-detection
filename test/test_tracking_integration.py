from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.task2_road_hazard_lib.results import serialize_results
from scripts.task2_road_hazard_lib.tracking import build_hazard_tracker


def _det(top=10, left=10, size=20):
    m = np.zeros((50, 50), dtype=bool)
    m[top : top + size, left : left + size] = True
    return {
        "prompt": "puddle",
        "score": 0.91,
        "box": [float(left), float(top), float(left + size), float(top + size)],
        "area": int(m.sum()),
        "mask": m,
    }


class TestTrackerSerializeHandoff(unittest.TestCase):
    """The tracker.update() -> serialize_results() handoff must carry track_id,
    expose the tracking summary, and stay JSON-serializable (no numpy/set leakage,
    since results are written to JSONL)."""

    def _serialize(self, hazard_results, summary, ts):
        return serialize_results(
            image_path=None, source="cam1", source_id="cam1", camera_id="cam1",
            frame_index=0, timestamp_sec=ts, wall_time_unix=0.0,
            road_prompt="road", road_mask=None, road_source="initial",
            road_observed_area=0, road_temporal_fill_mode="fresh",
            road_temporal_overlap_ratio=None, hazard_results=hazard_results,
            yolo_info=None, confirmed_categories=["road_water"],
            tracking_summary=summary,
        )

    def test_track_id_and_summary_reach_jsonl(self):
        args = SimpleNamespace(
            track_max_age_sec=30.0, track_min_hits=1,
            track_iou_match_threshold=0.3, track_centroid_match_dist=50.0,
        )
        tracker = build_hazard_tracker(args)
        det = _det()
        hazard_results = {"road_water": [det], "road_rock": []}

        summary = tracker.update(hazard_results, timestamp_sec=0.0)
        self.assertEqual(det["track_id"], 1)               # assigned in place

        out = self._serialize(hazard_results, summary, 0.0)
        self.assertEqual(out["hazard_results"]["road_water"][0]["track_id"], 1)
        self.assertEqual(out["unique_hazard_count"], 1)
        self.assertEqual(out["unique_hazard_count_by_category"], {"road_water": 1})
        self.assertEqual(out["new_hazard_track_ids"], [1])
        self.assertEqual(len(out["active_tracks"]), 1)
        self.assertEqual(out["active_tracks"][0]["dwell_sec"], 0.0)

        json.dumps(out)  # must not raise (numpy/set would break the JSONL writer)

    def test_serialize_without_tracking_summary_is_backward_compatible(self):
        # tracking_summary=None (e.g. tracker not wired) -> additive keys default,
        # existing keys unchanged, still JSON-serializable.
        det = _det()
        hazard_results = {"road_water": [det]}
        out = self._serialize(hazard_results, None, 0.0)
        self.assertEqual(out["unique_hazard_count"], 0)
        self.assertEqual(out["active_tracks"], [])
        self.assertIsNone(out["hazard_results"]["road_water"][0]["track_id"])
        self.assertIn("hazard_counts", out)                # existing key intact
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()
