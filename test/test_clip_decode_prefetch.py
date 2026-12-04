# test/test_clip_decode_prefetch.py
"""Async decode prefetch: cache holds decoded frames so process_clip skips inline
decode, and the prefetch loop fills each camera's next clip without claiming it."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

import task2_road_hazard_lib.clip_consumer as cc
from task2_road_hazard_lib.clip_consumer import (
    FrameDecodeCache, process_clip, select_next_clip, _prefetch_loop,
)
from task2_road_hazard_lib.clip_paths import camera_paths


def _make_video(path, n_frames=20, fps=10, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((h, w, 3), (i * 11) % 255, dtype=np.uint8))
    writer.release()


def _clean_processor(frame_inputs):
    return [({"frame_index": fi, "new_hazard_track_ids": [], "active_tracks": []},
             None, {"road_rock": []}) for (_img, fi, _ts, _dp) in frame_inputs]


class TestFrameDecodeCache(unittest.TestCase):
    def test_put_pop_consumes_once(self):
        c = FrameDecodeCache()
        c.put("a", [("frame_00", 1)])
        self.assertTrue(c.has("a"))
        self.assertEqual(c.pop("a"), [("frame_00", 1)])
        self.assertIsNone(c.pop("a"))          # consumed -> gone
        self.assertFalse(c.has("a"))

    def test_evicts_oldest_over_maxsize(self):
        c = FrameDecodeCache(maxsize=2)
        c.put("a", [1]); c.put("b", [2]); c.put("c", [3])  # "a" evicted
        self.assertIsNone(c.pop("a"))
        self.assertEqual(c.pop("b"), [2])
        self.assertEqual(c.pop("c"), [3])

    def test_put_ignores_duplicate_key(self):
        c = FrameDecodeCache()
        c.put("a", [1]); c.put("a", [2])
        self.assertEqual(c.pop("a"), [1])      # first wins, no clobber


class TestProcessClipUsesCache(unittest.TestCase):
    def test_cache_hit_skips_inline_decode(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam1")
            cp.mkdirs()
            stem = "20260531_140621_967"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip)

            # pre-decode into the cache as (frames, used_phase, new_phase), forbid inline
            cache = FrameDecodeCache()
            frames, new_phase = cc.decode_frames_strided(
                clip, cc.parse_clip_dt(stem).timestamp(), 0, 1.0)
            cache.put(str(clip), (frames, 0, new_phase))

            orig = cc.decode_frames_strided
            calls = {"n": 0}

            def _boom(*a, **k):
                calls["n"] += 1
                raise AssertionError("inline decode_frames_strided called on a cache hit")

            cc.decode_frames_strided = _boom
            try:
                summary = process_clip(
                    clip, cp, target_fps=1.0, frames_retention=1000,
                    clip_processor=_clean_processor, frame_cache=cache, sample_phase=0,
                )
            finally:
                cc.decode_frames_strided = orig

            self.assertEqual(calls["n"], 0)                # never decoded inline
            self.assertEqual(summary["frames"], len(frames))  # used the cached frames
            self.assertIsNone(cache.pop(str(clip)))        # consumed from cache
            self.assertTrue((cp.processed / f"{stem}.done").is_file())

    def test_cache_miss_falls_back_to_inline_decode(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam2")
            cp.mkdirs()
            stem = "20260531_150000_000"
            clip = cp.tmp / f"{stem}.mp4"
            _make_video(clip, n_frames=10)
            summary = process_clip(                       # empty cache -> inline path
                clip, cp, target_fps=1.0, frames_retention=1000,
                clip_processor=_clean_processor, frame_cache=FrameDecodeCache(),
            )
            self.assertEqual(summary["frames"], 1)
            self.assertTrue((cp.processed / f"{stem}.done").is_file())


class _RT:
    """Minimal stand-in for CameraRuntime with just what the prefetch loop reads."""
    def __init__(self, paths):
        self.paths = paths
        self.processed = set()
        self.proc_lock = threading.Lock()
        self.sample_phase = 0  # carried frame-stride phase (read by the prefetch loop)


class TestPrefetchLoop(unittest.TestCase):
    def test_prefetches_next_clip_without_claiming(self):
        with tempfile.TemporaryDirectory() as d:
            cp = camera_paths(d, "cam3")
            cp.mkdirs()
            for stem in ("20260531_140000_000", "20260531_140003_000"):
                _make_video(cp.tmp / f"{stem}.mp4")
            rt = _RT(cp)
            cache = FrameDecodeCache()
            stop = threading.Event()
            t = threading.Thread(target=_prefetch_loop,
                                 args=(lambda: [rt], 1.0, cache, stop), daemon=True)
            t.start()
            oldest = select_next_clip(cp.tmp, rt.processed, done_dir=cp.processed)
            deadline = time.time() + 3.0
            while time.time() < deadline and not cache.has(str(oldest)):
                time.sleep(0.02)
            stop.set(); t.join(timeout=2.0)
            # oldest clip got prefetched, and the loop never claimed it (peek-only)
            self.assertTrue(cache.has(str(oldest)))
            self.assertEqual(rt.processed, set())


if __name__ == "__main__":
    unittest.main()
