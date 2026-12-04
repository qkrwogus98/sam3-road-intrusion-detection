# test/test_retention.py
import tempfile
import unittest
from pathlib import Path

from task2_road_hazard_lib.retention import prune_to_recent


class TestRetention(unittest.TestCase):
    def _touch(self, d, name):
        p = Path(d) / name
        p.write_text("x")
        return p

    def test_keeps_recent_files_deletes_oldest(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(5):
                self._touch(d, f"2026010{i}_000000_000.mp4")
            deleted = prune_to_recent(Path(d), keep=2, suffix=".mp4")
            remaining = sorted(p.name for p in Path(d).iterdir())
            self.assertEqual(
                remaining,
                ["20260103_000000_000.mp4", "20260104_000000_000.mp4"],
            )
            self.assertEqual(len(deleted), 3)

    def test_keep_zero_disables(self):
        with tempfile.TemporaryDirectory() as d:
            self._touch(d, "a.mp4")
            self.assertEqual(prune_to_recent(Path(d), keep=0, suffix=".mp4"), [])

    def test_prune_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(3):
                (Path(d) / f"clip{i}").mkdir()
            prune_to_recent(Path(d), keep=1, dirs=True)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["clip2"])

    def test_suffix_filter_ignores_others(self):
        with tempfile.TemporaryDirectory() as d:
            self._touch(d, "a.mp4")
            self._touch(d, "b.mp4")
            self._touch(d, "keep.txt")
            prune_to_recent(Path(d), keep=1, suffix=".mp4")
            names = sorted(p.name for p in Path(d).iterdir())
            self.assertIn("keep.txt", names)
            self.assertIn("b.mp4", names)
            self.assertNotIn("a.mp4", names)


if __name__ == "__main__":
    unittest.main()
