# test/test_clip_paths.py
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from task2_road_hazard_lib.clip_paths import clip_filename, clip_stem, camera_paths


class TestClipPaths(unittest.TestCase):
    def test_clip_filename_millis(self):
        dt = datetime(2026, 5, 31, 14, 6, 21, 967000)
        self.assertEqual(clip_filename(dt), "20260531_140621_967.mp4")

    def test_clip_filename_pads_millis(self):
        dt = datetime(2026, 1, 2, 3, 4, 5, 7000)  # 7 ms
        self.assertEqual(clip_filename(dt), "20260102_030405_007.mp4")

    def test_clip_stem(self):
        self.assertEqual(
            clip_stem(Path("/a/b/20260531_140621_967.mp4")), "20260531_140621_967"
        )

    def test_camera_paths_layout_and_mkdirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = camera_paths(tmp, "cam1")
            self.assertEqual(cp.tmp, Path(tmp) / "cam1" / "tmp")
            self.assertEqual(cp.processed, Path(tmp) / "cam1" / "processed")
            self.assertEqual(cp.events, Path(tmp) / "cam1" / "events")
            self.assertEqual(cp.depth, Path(tmp) / "cam1" / "depth")
            self.assertEqual(cp.road_masks, Path(tmp) / "cam1" / "road_masks")
            self.assertEqual(cp.log, Path(tmp) / "cam1" / "log")
            cp.mkdirs()
            for d in (cp.tmp, cp.processed, cp.events, cp.depth,
                      cp.road_masks, cp.log):
                self.assertTrue(d.is_dir())

    def test_namespace_nests_outputs_but_not_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp = camera_paths(tmp, "cam1", namespace="sam3")
            cam = Path(tmp) / "cam1"
            # tmp/ (shared input) stays at <cam>/tmp -- NOT namespaced
            self.assertEqual(cp.tmp, cam / "tmp")
            # the five outputs nest under <cam>/sam3/
            self.assertEqual(cp.processed, cam / "sam3" / "processed")
            self.assertEqual(cp.events, cam / "sam3" / "events")
            self.assertEqual(cp.depth, cam / "sam3" / "depth")
            self.assertEqual(cp.road_masks, cam / "sam3" / "road_masks")
            self.assertEqual(cp.log, cam / "sam3" / "log")
            cp.mkdirs()
            for d in (cp.tmp, cp.processed, cp.events, cp.depth,
                      cp.road_masks, cp.log):
                self.assertTrue(d.is_dir())


if __name__ == "__main__":
    unittest.main()
