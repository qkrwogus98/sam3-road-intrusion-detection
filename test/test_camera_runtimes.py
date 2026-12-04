# test/test_camera_runtimes.py
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from task2_road_hazard_lib.clip_consumer import build_camera_runtimes


def _args():
    return SimpleNamespace(
        temporal_window=1, temporal_min_hits=1,
        track_max_age_sec=43200.0, track_unconfirmed_max_age_sec=300.0,
        track_min_hits=2, track_iou_match_threshold=0.3,
        track_centroid_match_dist=50.0,
        clip_seconds=10.0, clip_fps=1.0,
        clip_retention=1000, frames_retention=1000,
        rtsp_transport="tcp", stream_open_timeout_ms=10000,
        stream_read_timeout_ms=10000,
    )


class TestBuildCameraRuntimes(unittest.TestCase):
    def test_builds_one_runtime_per_source_with_paths(self):
        with tempfile.TemporaryDirectory() as d:
            sources = [
                "rtsp://user:pw@host-a.example:5540/video1",
                "rtsp://user:pw@host-b.example:5541/video1",
            ]
            runtimes = build_camera_runtimes(
                _args(), sources, output_root=Path(d),
                processor=None, depth_estimator=None, yolo_model=None,
            )
            try:
                self.assertEqual(len(runtimes), 2)
                ids = {r.camera_id for r in runtimes}
                self.assertEqual(len(ids), 2)  # distinct
                for r in runtimes:
                    self.assertTrue(r.paths.tmp.is_dir())
                    self.assertTrue(r.paths.log.is_dir())
                    self.assertEqual(
                        r.cache_path, r.paths.road_masks / f"{r.camera_id}.npz"
                    )
                    self.assertEqual(r.processed, set())
            finally:
                for r in runtimes:
                    r.event_log.close()


if __name__ == "__main__":
    unittest.main()
