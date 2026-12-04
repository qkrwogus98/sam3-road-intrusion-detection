# test/test_clip_constants.py
import unittest


class TestClipConstants(unittest.TestCase):
    def test_defaults_present_and_sane(self):
        from task2_road_hazard_lib import constants as c
        self.assertEqual(c.DEFAULT_CLIP_SECONDS, 3.0)
        self.assertEqual(c.DEFAULT_CLIP_FPS, 1.0)
        self.assertEqual(c.DEFAULT_CLIP_RETENTION, 500)
        self.assertEqual(c.DEFAULT_FRAMES_RETENTION, 500)
        self.assertEqual(c.MIN_CLIP_DURATION_FRAC, 0.8)
        self.assertEqual(c.DEFAULT_EVENT_WINDOW_SEC, 10.0)


if __name__ == "__main__":
    unittest.main()
