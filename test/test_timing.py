# test/test_timing.py
import csv
import tempfile
import threading
import time
import unittest
from pathlib import Path

from task2_road_hazard_lib.timing import (
    append_timing_row, get_timing, reset_timing, stage,
)


class TestTiming(unittest.TestCase):
    def test_stage_accumulates_per_name_after_reset(self):
        reset_timing()
        with stage("a"):
            time.sleep(0.01)
        with stage("a"):          # same name -> accumulates
            time.sleep(0.01)
        with stage("b"):
            pass
        t = get_timing()
        self.assertIn("a", t)
        self.assertIn("b", t)
        self.assertGreaterEqual(t["a"], 15.0)   # ~2 x 10ms
        self.assertGreater(t["a"], t["b"])       # b ~ 0

    def test_stage_is_inert_without_reset(self):
        # A thread that never called reset_timing() must record nothing (no crash).
        out = {}

        def worker():
            with stage("x"):
                pass
            out["t"] = get_timing()

        th = threading.Thread(target=worker)
        th.start()
        th.join()
        self.assertEqual(out["t"], {})

    def test_append_writes_header_once_then_rows(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "log" / "timing.csv"   # parent auto-created
            row = {"clip": "c1", "frames": 3, "hazard_frames": 1, "total_ms": 100.0,
                   "decode_ms": 10.0, "sam3_ms": 50.0, "depth_ms": 30.0,
                   "render_ms": 5.0, "other_ms": 5.0}
            append_timing_row(csv_path, row)
            append_timing_row(csv_path, {**row, "clip": "c2"})
            rows = list(csv.DictReader(csv_path.open()))
            self.assertEqual([r["clip"] for r in rows], ["c1", "c2"])
            self.assertEqual(rows[0]["sam3_ms"], "50.0")
            # header written exactly once
            self.assertEqual(csv_path.read_text().count("clip,frames"), 1)


if __name__ == "__main__":
    unittest.main()
