# test/test_clip_consumer_process.py
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_paths import camera_paths
from task2_road_hazard_lib.event_log import EventLog
from task2_road_hazard_lib.clip_consumer import process_clip, _ClipSaveError


def _make_video(path, n_frames, fps, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((h, w, 3), (i * 11) % 255, dtype=np.uint8))
    writer.release()


def _fake_clip_processor(frame_inputs):
    """Hazard only on frame_index 1; mimics process_clip_frames() clip-level signature.

    Receives [(image, frame_index, timestamp_sec, depth_path), ...] and returns
    [(result_data, road_mask, hazard_results), ...] aligned in capture order.
    """
    out = []
    for image, frame_index, timestamp_sec, depth_path in frame_inputs:
        if frame_index == 1:
            hazard_results = {"road_rock": [
                {"mask": None, "box": [1, 2, 3, 4], "score": 0.9, "track_id": 7}]}
            result_data = {"frame_index": 1, "new_hazard_track_ids": [7],
                           "active_tracks": [{"track_id": 7, "dwell_sec": 0.0}]}
        else:
            hazard_results = {"road_rock": []}
            result_data = {"frame_index": frame_index,
                           "new_hazard_track_ids": [], "active_tracks": []}
        out.append((result_data, None, hazard_results))
    return out


def _fake_render(image, road_mask, hazard_results, label):
    return image  # PIL passthrough; routing test does not need real masks


class _FakeEvents:
    """Records add_frame()/flush_ready() calls; flags a written event per hazard frame."""
    def __init__(self):
        self.calls = []        # (timestamp_sec, is_hazard)
        self.ready_calls = []  # now_ts passed to flush_ready
        self.flushed = []      # Path stand-ins, to exercise summary["events"]

    def add_frame(self, timestamp_sec, bgr, is_hazard):
        self.calls.append((timestamp_sec, is_hazard))
        if is_hazard:
            self.flushed.append(Path(f"event_{len(self.flushed)}"))

    def flush_ready(self):
        self.ready_calls.append(True)

    def close(self):
        pass


class TestProcessClip(unittest.TestCase):
    def test_saves_only_hazard_frames_and_leaves_marker(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            stem = "20260531_140621_967"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip, n_frames=20, fps=10)  # -> 2 frames at 1fps
            event_log = EventLog(cp.log)

            summary = process_clip(
                clip, cp, target_fps=1.0, frames_retention=1000,
                clip_processor=_fake_clip_processor, render_fn=_fake_render,
                event_log=event_log,
            )
            event_log.close()

            self.assertFalse((cp.root / "frames").exists())   # in-memory decode
            self.assertFalse((cp.processed / stem).exists())  # FLAT, no sub-folder
            self.assertEqual(
                sorted(p.name for p in cp.processed.glob("*.jpg")),
                [f"{stem}_frame_01.jpg"],
            )
            self.assertTrue((cp.processed / f"{stem}.done").is_file())
            self.assertTrue((cp.depth / f"{stem}.done").is_file())
            self.assertIn("track_id=7 NEW", (cp.log / "events.log").read_text())
            self.assertEqual(summary["hazard_frames"], 1)
            self.assertEqual(summary["frames"], 2)
            self.assertEqual(summary["saved_frames"], 1)
            # no EventRecorder wired -> no events reported by process_clip
            self.assertEqual(summary["events"], [])

    def test_clean_clip_saves_no_frames_but_keeps_marker(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam2")
            cp.mkdirs()
            stem = "20260531_150000_000"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip, n_frames=10, fps=10)  # -> 1 frame, never hazardous

            render_calls = []

            def _no_hazard(frame_inputs):
                return [({"frame_index": fi, "new_hazard_track_ids": [],
                          "active_tracks": []}, None, {"road_rock": []})
                        for (_img, fi, _ts, _dp) in frame_inputs]

            def _counting_render(image, road_mask, hazard_results, label):
                render_calls.append(label)
                return image

            summary = process_clip(
                clip, cp, target_fps=1.0, frames_retention=1000,
                clip_processor=_no_hazard, render_fn=_counting_render,
                event_log=None,
            )
            # a clean clip renders + saves no JPEG (only hazard frames are rendered now)
            self.assertEqual(list(cp.processed.glob("*.jpg")), [])
            self.assertEqual(len(render_calls), 0)
            self.assertTrue((cp.processed / f"{stem}.done").is_file())
            self.assertTrue((cp.depth / f"{stem}.done").is_file())
            self.assertEqual(list(cp.depth.glob("*.png")), [])
            self.assertFalse((cp.processed / stem).exists())
            self.assertEqual(summary["hazard_frames"], 0)
            self.assertEqual(summary["saved_frames"], 0)
            self.assertEqual(summary["events"], [])

    def test_feeds_only_hazard_frames_to_events_and_finalizes(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam3")
            cp.mkdirs()
            stem = "20260531_140621_967"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip, n_frames=20, fps=10)  # -> 2 frames at 1fps
            events = _FakeEvents()

            summary = process_clip(
                clip, cp, target_fps=1.0, frames_retention=1000,
                clip_processor=_fake_clip_processor, render_fn=_fake_render,
                event_log=None, events=events,
            )

            # ONLY the hazard frame is rendered + fed now (clean frames skipped)
            self.assertEqual([h for _ts, h in events.calls], [True])
            # flush_ready was called to finalize events whose window is covered
            self.assertTrue(events.ready_calls)
            # only the hazard frame is written flat to processed/
            self.assertEqual(
                sorted(p.name for p in cp.processed.glob("*.jpg")),
                [f"{stem}_frame_01.jpg"])
            self.assertEqual(summary["saved_frames"], 1)
            # the event written for the hazard burst is reported back in the summary
            self.assertEqual(summary["events"], ["event_0"])

    def test_save_failure_midloop_leaves_no_marker_and_no_event(self):
        """A render/save error must NOT drop a completion marker (clip stays retryable)
        NOR advance the EventRecorder (the buffer is fed only after the atomic commit)."""
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam4")
            cp.mkdirs()
            stem = "20260531_160000_000"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip, n_frames=20, fps=10)  # -> 2 frames at 1fps
            events = _FakeEvents()

            calls = {"n": 0}

            def _boom_render(image, road_mask, hazard_results, label):
                calls["n"] += 1
                raise OSError("disk full")  # only the hazard frame is rendered -> boom

            with self.assertRaises(_ClipSaveError):
                process_clip(
                    clip, cp, target_fps=1.0, frames_retention=1000,
                    clip_processor=_fake_clip_processor, render_fn=_boom_render,
                    event_log=None, events=events,
                )
            self.assertFalse((cp.processed / f"{stem}.done").exists())
            self.assertFalse((cp.depth / f"{stem}.done").exists())
            self.assertEqual(list(cp.processed.glob("*.jpg")), [])
            self.assertFalse((cp.processed / f".staging_{stem}").exists())
            # EventRecorder never advanced (fed only after the atomic commit)
            self.assertEqual(events.calls, [])
            self.assertEqual(events.ready_calls, [])


if __name__ == "__main__":
    unittest.main()
