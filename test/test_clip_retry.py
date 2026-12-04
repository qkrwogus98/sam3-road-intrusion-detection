# test/test_clip_retry.py
"""_drain_camera bounded-retry: a transient clip failure is un-claimed and retried
up to MAX_CLIP_RETRIES, then given up (not retried forever, not skipped after one)."""
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_paths import camera_paths
import task2_road_hazard_lib.clip_consumer as cc
from task2_road_hazard_lib.clip_consumer import (
    _drain_camera, CameraRuntime, MAX_CLIP_RETRIES, _ClipSaveError,
)
from task2_road_hazard_lib.hazards import TemporalConfirmation
from task2_road_hazard_lib.road import RoadMaskState


def _make_video(path, n_frames=10, fps=10, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        writer.write(np.full((h, w, 3), (i * 11) % 255, dtype=np.uint8))
    writer.release()


def _args():
    return types.SimpleNamespace(
        clip_fps=1.0, frames_retention=1000, clip_retention=1000, quiet=True)


def _runtime(cp, clip_processor):
    return CameraRuntime(
        source="c", label="c", camera_id="c", paths=cp,
        road_state=RoadMaskState(), temporal=TemporalConfirmation(3, 1),
        tracker=None, cache_path=cp.road_masks / "c.npz",
        event_log=None, clip_processor=clip_processor, events=None,
    )


class TestDrainRetry(unittest.TestCase):
    def test_transient_failure_retried_then_given_up(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "c")
            cp.mkdirs()
            stem = "20260531_140621_967"
            _make_video(cp.tmp / f"{stem}.mp4")

            def _boom(_frame_inputs):
                raise ValueError("gpu OOM")

            rt = _runtime(cp, _boom)
            args = _args()

            # MAX_CLIP_RETRIES failing passes un-claim the clip (retry) ...
            for attempt in range(1, MAX_CLIP_RETRIES + 1):
                self.assertTrue(_drain_camera(rt, args))
                self.assertEqual(rt.failures[stem], attempt)
                self.assertNotIn(stem, rt.processed)         # un-claimed -> retryable
                self.assertFalse((cp.processed / f"{stem}.done").exists())

            # ... the (MAX+1)-th failure gives up: clip stays claimed, not retried again
            self.assertTrue(_drain_camera(rt, args))
            self.assertEqual(rt.failures[stem], MAX_CLIP_RETRIES + 1)
            self.assertIn(stem, rt.processed)                # given up -> claimed
            self.assertFalse(_drain_camera(rt, args))        # nothing left to pick

    def test_save_failure_gives_up_without_reinfer(self):
        # A _ClipSaveError (post-inference) must NOT be retried -- re-inferring would
        # double-update tracker/temporal/road. The clip is given up, stays claimed.
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "c")
            cp.mkdirs()
            stem = "20260531_160000_000"
            _make_video(cp.tmp / f"{stem}.mp4")
            rt = _runtime(cp, lambda fi: [])

            orig = cc.process_clip
            cc.process_clip = lambda *a, **k: (_ for _ in ()).throw(_ClipSaveError("disk full"))
            try:
                self.assertTrue(_drain_camera(rt, _args()))
            finally:
                cc.process_clip = orig

            self.assertIn(stem, rt.given_up)        # abandoned
            self.assertIn(stem, rt.processed)        # stays claimed (not re-inferred)
            self.assertNotIn(stem, rt.failures)      # not counted as a retryable failure
            self.assertFalse(_drain_camera(rt, _args()))  # not retried

    def test_success_clears_failure_count(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "c")
            cp.mkdirs()
            stem = "20260531_150000_000"
            _make_video(cp.tmp / f"{stem}.mp4")

            def _ok(frame_inputs):
                return [({"frame_index": fi, "new_hazard_track_ids": [],
                          "active_tracks": []}, None, {"road_rock": []})
                        for (_img, fi, _ts, _dp) in frame_inputs]

            rt = _runtime(cp, _ok)
            self.assertTrue(_drain_camera(rt, _args()))
            self.assertNotIn(stem, rt.failures)              # success -> no failure entry
            self.assertTrue((cp.processed / f"{stem}.done").is_file())


if __name__ == "__main__":
    unittest.main()
