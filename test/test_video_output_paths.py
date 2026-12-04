from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.task2_road_hazard_lib.road import resolve_road_mask_cache_path
from scripts.task2_road_hazard_lib.video import (
    frame_output_dir_for_source,
    jsonl_path_for_frame_output,
)


class TestVideoOutputPaths(unittest.TestCase):
    def test_jsonl_and_default_road_mask_cache_live_under_frames_dir(self) -> None:
        args = SimpleNamespace(
            output_dir=Path("/tmp/road_hazard"),
            source_id="cam01",
            road_mask_cache=None,
        )

        frames_dir = frame_output_dir_for_source(args, "cam01")

        self.assertEqual(
            frames_dir,
            Path("/tmp/road_hazard/cam01_sam3_road_hazard_frames"),
        )
        self.assertEqual(
            jsonl_path_for_frame_output(frames_dir, "cam01"),
            frames_dir / "json" / "cam01_sam3_road_hazard.jsonl",
        )
        self.assertEqual(
            resolve_road_mask_cache_path(args, default_root=frames_dir),
            frames_dir / "road_masks" / "cam01.npz",
        )

    def test_explicit_road_mask_cache_is_preserved(self) -> None:
        args = SimpleNamespace(
            output_dir=Path("/tmp/road_hazard"),
            source_id="cam01",
            road_mask_cache="/tmp/custom_mask.npz",
        )
        frames_dir = frame_output_dir_for_source(args, "cam01")

        self.assertEqual(
            resolve_road_mask_cache_path(args, default_root=frames_dir),
            Path("/tmp/custom_mask.npz"),
        )


if __name__ == "__main__":
    unittest.main()
