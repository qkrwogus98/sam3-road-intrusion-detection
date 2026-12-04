# test/test_clip_extract.py
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_extract import extract_frames, _sample_step


def _make_video(path, n_frames, fps, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "VideoWriter failed to open (codec missing?)"
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 11) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class TestClipExtract(unittest.TestCase):
    def test_sample_step(self):
        self.assertEqual(_sample_step(30.0, 1.0), 30)
        self.assertEqual(_sample_step(10.0, 2.0), 5)
        self.assertEqual(_sample_step(0.0, 1.0), 1)
        self.assertEqual(_sample_step(5.0, 0.0), 1)

    def test_extract_1fps_from_10fps_clip(self):
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d) / "clip.mp4"
            _make_video(clip, n_frames=20, fps=10)  # 2 seconds
            out = Path(d) / "frames"
            saved = extract_frames(clip, out, target_fps=1.0)
            self.assertEqual([p.name for p in saved],
                             ["frame_00.jpg", "frame_01.jpg"])
            self.assertTrue(all(p.exists() for p in saved))

    def test_invalid_clip_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "nope.mp4"
            self.assertEqual(extract_frames(bad, Path(d) / "f", target_fps=1.0), [])


if __name__ == "__main__":
    unittest.main()
