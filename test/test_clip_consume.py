# test/test_clip_consume.py
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from task2_road_hazard_lib import clip_consumer
from task2_road_hazard_lib.clip_consumer import (
    build_consume_runtime,
    discover_consume_cameras,
    _drain_camera,
)


def _consume_args(output_dir):
    return SimpleNamespace(
        output_dir=Path(output_dir),
        temporal_window=1, temporal_min_hits=1,
        track_max_age_sec=43200.0, track_unconfirmed_max_age_sec=300.0,
        track_min_hits=2, track_iou_match_threshold=0.3,
        track_centroid_match_dist=50.0,
        clip_seconds=3.0, clip_fps=1.0,
        clip_retention=500, frames_retention=500,
        event_window_sec=10.0, quiet=True,
    )


class TestConsumeDiscovery(unittest.TestCase):
    def test_finds_only_folders_with_tmp(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "camA" / "tmp").mkdir(parents=True)
            (root / "camB" / "tmp").mkdir(parents=True)
            (root / "camC").mkdir()                 # no tmp/ -> excluded
            (root / "stray.txt").write_text("x")    # a file -> excluded
            self.assertEqual(discover_consume_cameras(root), ["camA", "camB"])

    def test_missing_root_returns_empty(self):
        self.assertEqual(discover_consume_cameras("/no/such/dir"), [])


class TestConsumeRuntime(unittest.TestCase):
    def test_build_consume_runtime_has_no_recorder(self):
        with tempfile.TemporaryDirectory() as d:
            args = _consume_args(d)
            (Path(d) / "cam1" / "tmp").mkdir(parents=True)
            rt = build_consume_runtime(args, "cam1", Path(d), processor=None,
                                       depth_estimator=None, yolo_model=None)
            try:
                # recorder-less: consume mode never captures
                self.assertIsNone(rt.recorder)
                self.assertEqual(rt.camera_id, "cam1")
                # output dirs are created even though tmp/ came from outside
                self.assertTrue(rt.paths.processed.is_dir())
                self.assertTrue(rt.paths.events.is_dir())
                self.assertIsNotNone(rt.events)
            finally:
                rt.event_log.close()

    def test_drain_camera_processes_then_reports_empty(self):
        with tempfile.TemporaryDirectory() as d:
            args = _consume_args(d)
            (Path(d) / "cam1" / "tmp").mkdir(parents=True)
            rt = build_consume_runtime(args, "cam1", Path(d), processor=None,
                                       depth_estimator=None, yolo_model=None)
            clip = rt.paths.tmp / "20260531_140621_967.mp4"
            clip.write_bytes(b"x")  # presence is enough; process_clip is patched

            calls = []

            def _fake_process_clip(clip_path, cp, **kw):
                calls.append(Path(clip_path).name)
                return {"clip": "20260531_140621_967", "frames": 1,
                        "hazard_frames": 0, "saved_frames": 0,
                        "processed_dir": str(cp.processed / "x"), "events": []}

            try:
                with patch.object(clip_consumer, "process_clip",
                                  side_effect=_fake_process_clip):
                    self.assertTrue(_drain_camera(rt, args))   # one clip handled
                    self.assertFalse(_drain_camera(rt, args))  # nothing left
                self.assertEqual(calls, ["20260531_140621_967.mp4"])
                self.assertIn("20260531_140621_967", rt.processed)
            finally:
                rt.event_log.close()


if __name__ == "__main__":
    unittest.main()
