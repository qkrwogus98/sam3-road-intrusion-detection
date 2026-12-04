# test/test_clip_stride_sample.py
"""Cross-clip frame-stride sampling (decode_frames_strided).

clip_fps defines a frame stride (step = round(src_fps / clip_fps)) over a CONTINUOUS
frame stream; `phase` (frames mod step) carries across clips so sub-step short clips
are sampled EVENLY by FRAME COUNT (from the clip's own fps, not wall-clock), no clip
dropped, not always frame_0. Generalises to any clip_fps. Per-camera serial -> the
carried phase is single-writer.
"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_extract import decode_frames_strided


def make_clip(path, secs, fps=15):
    w, h = 160, 120
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(round(secs * fps))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 5) % 256, np.uint8))  # encode frame idx in pixel
    vw.release()
    return n


def idxs(frames):
    # recover each sampled frame's source index (pixel = idx*5, idx<51 -> no 8-bit wrap)
    return [round(int(f[0, 0, 0]) / 5) for _, f, _ in frames]


def near(x, targets, tol=1):
    return min(abs(x - t) for t in targets) <= tol


class TestStrideSample(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_single_short_clip_one_frame(self):
        c = self.d / "c.mp4"; make_clip(c, 3.0, 15)   # 45 frames @15fps
        # clip_fps 0.2 -> step 75; phase 0 -> first frame only; new_phase 45
        frames, phase = decode_frames_strided(c, 1000.0, 0, 0.2)
        self.assertEqual(len(frames), 1)
        self.assertEqual(phase, 45)
        self.assertTrue(near(idxs(frames)[0], [0]))

    def test_phase_carry_five_short_clips_even(self):
        # five 3s clips @ clip_fps 0.2 -> 3 frames total, evenly by FRAME stride, no drop.
        # Start times are arbitrary (frame-based, NOT wall-clock): they only set abs_ts.
        phase = 0
        counts, all_idx = [], []
        for k in range(5):
            c = self.d / f"c{k}.mp4"; make_clip(c, 3.0, 15)
            frames, phase = decode_frames_strided(c, 1000.0 + 3 * k, phase, 0.2)
            counts.append(len(frames)); all_idx += idxs(frames)
        self.assertEqual(sum(counts), 3)            # 5*45=225 / step75 = 3
        self.assertEqual(counts, [1, 1, 0, 1, 0])   # clips 1,2,4 sample (NOT all frame_0)
        self.assertEqual(phase, 0)                  # 225 % 75 == 0
        self.assertTrue(all(near(x, [0, 30, 15]) for x in all_idx))  # spread positions

    def test_high_fps_multiple_frames_per_clip(self):
        c = self.d / "c.mp4"; make_clip(c, 3.0, 15)   # step round(15/1)=15
        frames, phase = decode_frames_strided(c, 1000.0, 0, 1.0)
        self.assertEqual(len(frames), 3)              # idx 0,15,30
        self.assertEqual(phase, 0)                    # 45 % 15 == 0

    def test_generalises_to_other_clip_fps(self):
        c = self.d / "c.mp4"; make_clip(c, 3.0, 15)   # clip_fps 0.5 -> step 30
        frames, phase = decode_frames_strided(c, 1000.0, 0, 0.5)
        self.assertEqual(len(frames), 2)              # idx 0,30
        self.assertEqual(phase, 15)                   # 45 % 30 == 15

    def test_not_always_frame0_with_carried_phase(self):
        c = self.d / "c.mp4"; make_clip(c, 3.0, 15)   # step 75, phase 45 -> first idx 30
        frames, _ = decode_frames_strided(c, 1000.0, 45, 0.2)
        self.assertEqual(len(frames), 1)
        self.assertTrue(near(idxs(frames)[0], [30]))

    def test_clip_fps_nonpositive_takes_every_frame(self):
        c = self.d / "c.mp4"; n = make_clip(c, 1.0, 15)   # step 1
        frames, _ = decode_frames_strided(c, 1000.0, 0, 0.0)
        self.assertEqual(len(frames), n)

    def test_unreadable_clip_returns_phase_unchanged(self):
        bad = self.d / "x.mp4"; bad.write_bytes(b"not a video")
        self.assertEqual(decode_frames_strided(bad, 1000.0, 7, 0.2), ([], 7))

    def test_idempotent(self):
        c = self.d / "c.mp4"; make_clip(c, 3.0, 15)
        a = decode_frames_strided(c, 1000.0, 0, 0.2)
        b = decode_frames_strided(c, 1000.0, 0, 0.2)
        self.assertEqual(idxs(a[0]), idxs(b[0]))
        self.assertEqual(a[1], b[1])


if __name__ == "__main__":
    unittest.main()
