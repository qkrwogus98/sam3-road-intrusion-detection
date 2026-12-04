# test/test_clip_consumer_select.py
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from task2_road_hazard_lib.clip_consumer import (
    select_next_clip,
    assemble_clip_video,
    parse_clip_dt,
)


class TestClipSelect(unittest.TestCase):
    def test_select_oldest_unprocessed_fifo(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for name in ("20260531_140600_000.mp4",
                         "20260531_140610_000.mp4",
                         "20260531_140620_000.mp4"):
                (tmp / name).write_text("x")
            # FIFO: oldest unprocessed wins (the newest one being processed
            # must NOT make the consumer skip the older backlog).
            chosen = select_next_clip(tmp, processed={"20260531_140620_000"})
            self.assertEqual(chosen.name, "20260531_140600_000.mp4")

    def test_select_skips_clip_with_existing_done_marker(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            done = Path(d) / "detected"
            done.mkdir()
            (tmp / "20260531_140600_000.mp4").write_text("x")
            (tmp / "20260531_140610_000.mp4").write_text("x")
            # The oldest clip already has a .done marker (processed in a prior run);
            # FIFO must skip it and pick the next genuinely-new clip.
            (done / "20260531_140600_000.done").write_text("")
            chosen = select_next_clip(tmp, processed=set(), done_dir=done)
            self.assertEqual(chosen.name, "20260531_140610_000.mp4")

    def test_select_none_when_all_done_via_done_marker(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            done = Path(d) / "detected"
            done.mkdir()
            (tmp / "20260531_140600_000.mp4").write_text("x")
            (done / "20260531_140600_000.done").write_text("")
            self.assertIsNone(
                select_next_clip(tmp, processed=set(), done_dir=done)
            )

    def test_select_none_when_all_processed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "20260531_140600_000.mp4").write_text("x")
            self.assertIsNone(
                select_next_clip(tmp, processed={"20260531_140600_000"})
            )

    def test_select_ignores_partial_staging(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            staging = tmp / ".partial"
            staging.mkdir()
            # In-flight clip staged under .partial/ must not be selected.
            (staging / "20260531_140630_000.mp4").write_text("x")
            self.assertIsNone(select_next_clip(tmp, processed=set()))

    def test_parse_clip_dt(self):
        dt = parse_clip_dt("20260531_140621_967")
        self.assertEqual(dt, datetime(2026, 5, 31, 14, 6, 21, 967000))

    def test_parse_clip_dt_epoch_float(self):
        # Collaborator blackbox names: f"{time.time():.3f}.mp4" -> stem '<epoch>'.
        # Must round-trip back to the same epoch the event ±window uses.
        epoch = 1780984732.328
        dt = parse_clip_dt("1780984732.328")
        self.assertAlmostEqual(dt.timestamp(), epoch, places=3)
        self.assertEqual(dt, datetime.fromtimestamp(epoch))

    def test_parse_clip_dt_epoch_select_order(self):
        # Epoch-float filenames sort chronologically, so FIFO still picks oldest.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for name in ("1780984740.000.mp4", "1780984732.328.mp4",
                         "1780984735.500.mp4"):
                (tmp / name).write_text("x")
            self.assertEqual(
                select_next_clip(tmp, processed=set()).name,
                "1780984732.328.mp4",
            )

    def test_assemble_clip_video(self):
        with tempfile.TemporaryDirectory() as d:
            frames = [np.full((48, 64, 3), v, dtype=np.uint8) for v in (10, 20, 30)]
            out = Path(d) / "clip.mp4"
            result = assemble_clip_video(frames, out, fps=1.0)
            self.assertEqual(result, out)
            self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_assemble_empty_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(assemble_clip_video([], Path(d) / "x.mp4", fps=1.0))


if __name__ == "__main__":
    unittest.main()
