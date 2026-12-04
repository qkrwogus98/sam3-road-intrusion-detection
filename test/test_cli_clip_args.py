# test/test_cli_clip_args.py
import sys
import unittest
from unittest import mock

from task2_road_hazard_lib.cli import parse_args


class TestCliClipArgs(unittest.TestCase):
    def test_clip_args_defaults(self):
        argv = ["prog", "--ip-file", "ip"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(args.clip_seconds, 3.0)
        self.assertEqual(args.clip_fps, 1.0)
        self.assertEqual(args.clip_retention, 500)
        self.assertEqual(args.frames_retention, 500)
        self.assertEqual(args.event_window_sec, 10.0)
        self.assertEqual(args.output_namespace, "")
        self.assertEqual(args.depth_backend, "hf")
        self.assertIsNone(args.da3_root)
        self.assertIsNone(args.da3_weights)

    def test_clip_args_override(self):
        argv = ["prog", "--ip-file", "ip", "--clip-seconds", "5",
                "--clip-fps", "2", "--clip-retention", "200",
                "--frames-retention", "300"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(args.clip_seconds, 5.0)
        self.assertEqual(args.clip_fps, 2.0)
        self.assertEqual(args.clip_retention, 200)
        self.assertEqual(args.frames_retention, 300)

    def test_compile_flag_defaults_off(self):
        argv = ["prog", "--ip-file", "ip"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertFalse(args.compile_model)
        self.assertEqual(args.compile_mode, "default")

    def test_compile_flag_enabled(self):
        argv = ["prog", "--ip-file", "ip", "--compile",
                "--compile-mode", "reduce-overhead"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertTrue(args.compile_model)
        self.assertEqual(args.compile_mode, "reduce-overhead")


if __name__ == "__main__":
    unittest.main()
