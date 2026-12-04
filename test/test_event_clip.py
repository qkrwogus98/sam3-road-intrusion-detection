# test/test_event_clip.py
"""EventRecorder + gather_event_frames: per-event folder (detection still + ±window
1fps ORIGINAL-footage clip gathered from raw tmp/ clips), replacing the videos/ buffer.
"""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_paths import clip_filename
from task2_road_hazard_lib.event_clip import (
    EventRecorder, gather_event_frames, _event_stem,
)

E = 1_000_000_000.0  # fixed event epoch


def make_clip_at(tmp_dir, start_ts, secs=3.0, fps=15):
    name = clip_filename(datetime.fromtimestamp(start_ts))  # YYYYMMDD_HHMMSS_mmm.mp4
    path = Path(tmp_dir) / name
    w, h = 64, 48
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(round(secs * fps))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 5) % 256, np.uint8))
    vw.release()
    return path


def build_window(tmp_dir):
    # contiguous 3s clips covering [E-12, E+12)
    for k in range(-4, 4):
        make_clip_at(tmp_dir, E + 3 * k)


class TestGatherEventFrames(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        build_window(self.tmp)

    def test_full_window_gives_20_frames_at_1fps(self):
        fr = gather_event_frames(self.tmp, E, 10, 10, 1.0)
        self.assertEqual(len(fr), 20)
        ts = [round(t, 3) for _, _, t in fr]
        self.assertEqual(ts, [float(E - 10 + k) for k in range(20)])  # E-10 .. E+9

    def test_missing_span_skipped_best_effort(self):
        (self.tmp / clip_filename(datetime.fromtimestamp(E + 6))).unlink()  # [E+6,E+9)
        ts = [round(t, 3) for _, _, t in gather_event_frames(self.tmp, E, 10, 10, 1.0)]
        self.assertNotIn(float(E + 6), ts)
        self.assertNotIn(float(E + 8), ts)
        self.assertEqual(len(ts), 17)

    def test_empty_tmp_returns_empty(self):
        self.assertEqual(gather_event_frames(Path(tempfile.mkdtemp()), E, 10, 10, 1.0), [])


class TestEventRecorder(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.tmp = self.d / "tmp"; self.tmp.mkdir()
        self.events = self.d / "events"
        build_window(self.tmp)
        self.img = np.full((48, 64, 3), 200, np.uint8)

    def test_one_event_per_burst(self):
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)
        rec.add_frame(E + 5, self.img, True)    # sustained inside window -> same event
        self.assertEqual(len(rec._pending), 1)
        rec.add_frame(E + 20, self.img, True)   # past window -> a new event
        self.assertEqual(len(rec._pending), 2)

    def test_flush_only_when_post_window_covered(self):
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)
        rec.flush_ready()                         # newest tmp clip = E+9 -> E+10 uncovered
        self.assertEqual(len(rec._pending), 1)
        make_clip_at(self.tmp, E + 12)            # newest now E+12 -> covers E+10
        rec.flush_ready()
        self.assertEqual(len(rec._pending), 0)
        stem = _event_stem(E)
        self.assertTrue((self.events / stem / f"{stem}.jpg").is_file())
        self.assertTrue((self.events / stem / f"{stem}.mp4").is_file())
        self.assertEqual(len(rec.flushed), 1)

    def test_close_flushes_pending(self):
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)
        rec.close()
        stem = _event_stem(E)
        self.assertTrue((self.events / stem / f"{stem}.mp4").is_file())

    def test_clean_frames_ignored(self):
        rec = EventRecorder(self.events, self.tmp)
        rec.add_frame(E, self.img, False)
        self.assertEqual(len(rec._pending), 0)


class TestEventRecorderFixes(unittest.TestCase):
    """Review fixes: window-extend (one event/burst), fps=0 guard, events/ pruning,
    still-only visibility when footage is missing."""
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.tmp = self.d / "tmp"; self.tmp.mkdir()
        self.events = self.d / "events"
        self.img = np.full((48, 64, 3), 200, np.uint8)

    def test_sustained_hazard_is_one_event_until_gap(self):
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)         # opens; window -> E+10
        rec.add_frame(E + 9, self.img, True)     # within -> extend to E+19
        rec.add_frame(E + 15, self.img, True)    # within -> extend to E+25
        self.assertEqual(len(rec._pending), 1)   # ONE event for the sustained burst
        rec.add_frame(E + 40, self.img, True)    # gap > window -> a new event
        self.assertEqual(len(rec._pending), 2)

    def test_event_clip_fps_zero_does_not_crash(self):
        rec = EventRecorder(self.events, self.tmp, fps=0)
        self.assertEqual(rec.fps, 1.0)                                   # clamped
        self.assertEqual(gather_event_frames(self.tmp, E, 10, 10, 0), [])  # no ZeroDivision

    def test_retention_prunes_old_event_folders(self):
        rec = EventRecorder(self.events, self.tmp, post_sec=10, retention=2)
        for k in range(4):
            rec.add_frame(E + 100 * k, self.img, True)   # 4 distinct events (still each)
        self.assertEqual(len(rec._pending), 4)
        rec.close()                                       # assemble (empty tmp) + prune
        dirs = sorted(p.name for p in self.events.iterdir() if p.is_dir())
        self.assertEqual(len(dirs), 2)                    # only newest 2 kept
        self.assertIn(_event_stem(E + 300), dirs)
        self.assertIn(_event_stem(E + 200), dirs)
        self.assertNotIn(_event_stem(E), dirs)

    def test_still_written_at_detection_recorded_even_without_footage(self):
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)         # still written IMMEDIATELY at detection
        stem = _event_stem(E)
        self.assertTrue((self.events / stem / f"{stem}.jpg").is_file())
        rec._write_event(E)                       # empty tmp -> no mp4
        self.assertFalse((self.events / stem / f"{stem}.mp4").is_file())
        self.assertEqual(len(rec.flushed), 1)    # event recorded (visible in summary)

    def test_sustained_hazard_after_early_flush_reopens_event(self):
        # Capturer-ahead consume mode: tmp/ already holds footage past the post-window,
        # so an event finalizes in the SAME step it opens. A later hazard inside that
        # now-finalized window must REOPEN a new event, not be silently dropped (the
        # flush_ready/close window-reset fix). Without the fix _window_end stays put and
        # add_frame's else-branch swallows the hazard: no _pending entry, no still.
        make_clip_at(self.tmp, E + 12)            # newest clip start E+12 -> covers E+10
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)          # opens E1, window -> E+10
        rec.flush_ready()                          # newest E+12 >= E+10 -> E1 finalized
        self.assertEqual(len(rec._pending), 0)
        self.assertEqual(rec._window_end, float("-inf"))  # window dropped with the flush
        rec.add_frame(E + 5, self.img, True)      # inside the OLD window -> a NEW event
        self.assertEqual(len(rec._pending), 1)     # not dropped
        stem = _event_stem(E + 5)
        self.assertTrue((self.events / stem / f"{stem}.jpg").is_file())  # still written

    def test_close_resets_window_so_next_burst_reopens(self):
        # close() empties _pending; it must also drop _window_end so a recorder reused
        # after a flush (or a late add_frame) reopens rather than swallowing the hazard.
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        rec.add_frame(E, self.img, True)
        rec.close()
        self.assertEqual(rec._window_end, float("-inf"))
        rec.add_frame(E + 3, self.img, True)      # inside old window, post-close -> new event
        self.assertEqual(len(rec._pending), 1)

    def test_add_frame_serializes_on_lock(self):
        # Real lock check (fix 3 / shutdown race). flush_ready/close take _lock for their
        # _pending snapshot+reassign; add_frame must take the SAME lock so it cannot
        # interleave a lost-update. Hold the lock and assert add_frame BLOCKS until it is
        # released -> proves serialization. (A "no exception" stress test is worthless
        # here: CPython lists never raise on concurrent append, so it would pass with or
        # without a lock -- it is the LOST-UPDATE, not a crash, that the lock prevents.)
        import threading
        rec = EventRecorder(self.events, self.tmp, pre_sec=10, post_sec=10, fps=1.0)
        landed = threading.Event()
        rec._lock.acquire()
        threading.Thread(
            target=lambda: (rec.add_frame(E, self.img, True), landed.set()),
            daemon=True,
        ).start()
        self.assertFalse(landed.wait(0.2))     # lock held -> add_frame blocked
        self.assertEqual(len(rec._pending), 0)  # nothing appended while blocked
        rec._lock.release()
        self.assertTrue(landed.wait(1.0))      # released -> add_frame proceeds
        self.assertEqual(len(rec._pending), 1)


if __name__ == "__main__":
    unittest.main()
