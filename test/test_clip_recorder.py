# test/test_clip_recorder.py
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_paths import camera_paths
from task2_road_hazard_lib.clip_recorder import ClipRecorder


def _make_source_video(path, n_frames, fps, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((h, w, 3), (i * 7) % 255, dtype=np.uint8))
    writer.release()


class TestClipRecorder(unittest.TestCase):
    def test_record_one_clip_creates_final_mp4(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            _make_source_video(src, n_frames=60, fps=10)  # 6s of source
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            rec = ClipRecorder(str(src), cp, clip_seconds=2.0,
                               retention=1000, fps_hint=10.0)
            dt = datetime(2026, 5, 31, 14, 6, 21, 967000)
            out = rec.record_one_clip(now=dt)
            self.assertIsNotNone(out)
            self.assertEqual(out.name, "20260531_140621_967.mp4")
            self.assertTrue(out.exists() and out.stat().st_size > 0)
            # no leftover .part file
            self.assertEqual(list(cp.tmp.glob("*.part")), [])

    def test_retention_prunes_old_clips(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            _make_source_video(src, n_frames=40, fps=10)
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            rec = ClipRecorder(str(src), cp, clip_seconds=1.0,
                               retention=2, fps_hint=10.0)
            for sec in (1, 2, 3):
                rec.record_one_clip(now=datetime(2026, 5, 31, 14, 0, sec, 0))
            clips = sorted(p.name for p in cp.tmp.glob("*.mp4"))
            self.assertEqual(len(clips), 2)
            self.assertEqual(clips, ["20260531_140002_000.mp4",
                                     "20260531_140003_000.mp4"])

    def test_record_clears_stale_partial_files(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            _make_source_video(src, n_frames=20, fps=10)
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            staging = cp.tmp / ".partial"
            staging.mkdir(parents=True, exist_ok=True)
            stale = staging / "20260101_000000_000.mp4"  # leftover from a prior crash
            stale.write_text("garbage")
            rec = ClipRecorder(str(src), cp, clip_seconds=1.0,
                               retention=1000, fps_hint=10.0)
            out = rec.record_one_clip(now=datetime(2026, 5, 31, 14, 6, 21, 967000))
            self.assertIsNotNone(out)
            self.assertFalse(stale.exists())  # stale partial swept
            self.assertEqual(list(staging.glob("*.mp4")), [])  # nothing left after promote

    def test_truncated_clip_is_discarded(self):
        # A capture much shorter than clip_seconds (e.g. an RTSP drop early in the
        # clip) must be dropped, not surfaced to consumers as a stunted clip.
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            _make_source_video(src, n_frames=10, fps=10)  # only ~1s of source
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            rec = ClipRecorder(str(src), cp, clip_seconds=3.0,
                               retention=1000, fps_hint=10.0)
            out = rec.record_one_clip(now=datetime(2026, 5, 31, 14, 6, 21, 967000))
            # ~1s capture < 0.8 * 3s = 2.4s -> treated as truncated, discarded
            self.assertIsNone(out)
            self.assertEqual(list(cp.tmp.glob("*.mp4")), [])
            self.assertEqual(list((cp.tmp / ".partial").glob("*.mp4")), [])

    def test_min_duration_gate_disabled_keeps_short_clip(self):
        # min_duration_frac=0 disables the gate (fail-open opt-out).
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.mp4"
            _make_source_video(src, n_frames=10, fps=10)  # ~1s of source
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            rec = ClipRecorder(str(src), cp, clip_seconds=3.0, retention=1000,
                               fps_hint=10.0, min_duration_frac=0.0)
            out = rec.record_one_clip(now=datetime(2026, 5, 31, 14, 6, 21, 967000))
            self.assertIsNotNone(out)
            self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_ffmpeg_cmd_rtsp_and_file(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            rec = ClipRecorder("rtsp://x/y", cp, clip_seconds=10.0, rtsp_transport="tcp")
            cmd = rec._ffmpeg_cmd(cp.tmp / "o.mp4")
            self.assertEqual(cmd[0], "ffmpeg")
            self.assertIn("-rtsp_transport", cmd)
            self.assertIn("tcp", cmd)
            self.assertIn("-t", cmd)
            self.assertIn("10.0", cmd)
            self.assertIn("copy", cmd)
            self.assertIn("rtsp://x/y", cmd)
            # 'auto' transport falls back to tcp
            rec_auto = ClipRecorder("rtsp://x/y", cp, rtsp_transport="auto")
            self.assertIn("tcp", rec_auto._ffmpeg_cmd(cp.tmp / "o.mp4"))
            # file source must NOT include -rtsp_transport
            rec_file = ClipRecorder("/path/clip.mp4", cp)
            self.assertNotIn("-rtsp_transport", rec_file._ffmpeg_cmd(cp.tmp / "o.mp4"))


if __name__ == "__main__":
    unittest.main()
