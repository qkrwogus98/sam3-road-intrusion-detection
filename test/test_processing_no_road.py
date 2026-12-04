from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from scripts.task2_road_hazard_lib.constants import HAZARD_PROMPTS
from scripts.task2_road_hazard_lib.hazards import TemporalConfirmation
from scripts.task2_road_hazard_lib.processing import process_frame
from scripts.task2_road_hazard_lib.road import RoadMaskState


class TestProcessFrameNoRoad(unittest.TestCase):
    def test_skips_hazard_detection_when_road_is_missing(self) -> None:
        args = SimpleNamespace(
            camera_id=None,
            quiet=True,
            source_id="cam01",
        )
        image = Image.new("RGB", (32, 24), "black")
        road_state = RoadMaskState()
        temporal = TemporalConfirmation(window=1, min_hits=1)

        with (
            patch(
                "scripts.task2_road_hazard_lib.processing.set_image_once",
                return_value={},
            ),
            patch(
                "scripts.task2_road_hazard_lib.processing.get_road_mask_for_frame",
                return_value=(None, None),
            ),
            patch(
                "scripts.task2_road_hazard_lib.processing.detect_hazard_evidence",
            ) as detect_hazard_evidence,
        ):
            result_data, road_mask, hazard_results = process_frame(
                image=image,
                processor=Mock(),
                args=args,
                road_state=road_state,
                temporal=temporal,
                frame_index=7,
                timestamp_sec=1.25,
            )

        detect_hazard_evidence.assert_not_called()
        self.assertIsNone(road_mask)
        self.assertEqual(hazard_results, {category: [] for category in HAZARD_PROMPTS})
        self.assertFalse(result_data["road_mask_found"])
        self.assertTrue(result_data["hazard_detection_skipped"])
        self.assertEqual(result_data["hazard_skip_reason"], "no_road_mask")
        self.assertEqual(
            result_data["hazard_counts"],
            {category: 0 for category in HAZARD_PROMPTS},
        )


if __name__ == "__main__":
    unittest.main()
