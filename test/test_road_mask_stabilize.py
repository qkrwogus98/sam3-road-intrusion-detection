from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from scripts.task2_road_hazard_lib.road import (
    road_observation_too_large,
    stabilize_road_mask,
)


def make_args(mode="replace", close_pixels=0, min_overlap=0.25):
    return SimpleNamespace(
        road_mask_mode=mode,
        road_temporal_fill_close_pixels=close_pixels,
        road_temporal_fill_min_overlap=min_overlap,
    )


def band(width_cols, height=100, total_cols=100, start_col=0):
    """A solid vertical band — one contiguous run per row, so fill_scanline_gaps
    is a no-op and areas are predictable."""
    m = np.zeros((height, total_cols), dtype=bool)
    m[:, start_col : start_col + width_cols] = True
    return m


class TestStabilizeReplaceMode(unittest.TestCase):
    def test_first_frame_returns_fresh(self):
        fresh = band(40)
        mask, mode, overlap = stabilize_road_mask(fresh, None, make_args())
        self.assertEqual(mode, "fresh")
        self.assertIsNone(overlap)
        self.assertEqual(int(mask.sum()), 4000)

    def test_replace_does_not_union_with_previous(self):
        # The core P-002 bug: a small fresh observation must NOT be unioned into a
        # large previous mask. Replace mode tracks the fresh observation only.
        previous = np.ones((100, 100), dtype=bool)  # bloated full-frame mask
        fresh = band(40)
        mask, mode, _ = stabilize_road_mask(fresh, previous, make_args())
        self.assertEqual(mode, "fresh_replace")
        self.assertEqual(int(mask.sum()), 4000)  # == fresh, not 10000 (union)

    def test_replace_follows_pan_tilt(self):
        # Camera panned: previous road on the left, fresh road on the right with
        # zero overlap. The mask must move to the new view, not keep the old one.
        previous = band(40, start_col=0)
        fresh = band(40, start_col=60)
        mask, mode, _ = stabilize_road_mask(fresh, previous, make_args())
        self.assertEqual(mode, "fresh_replace")
        self.assertEqual(int(mask[:, :40].sum()), 0)      # old left region cleared
        self.assertEqual(int(mask[:, 60:].sum()), 4000)   # tracks new right region

    def test_replace_never_bloats_over_many_refreshes(self):
        # Slide a same-size band across the frame for many refreshes; the mask must
        # stay at single-observation size, never accumulating.
        args = make_args()
        prev = None
        areas = []
        for offset in [0, 20, 40, 60, 40, 20, 0, 30, 60, 10] * 2:
            fresh = band(40, start_col=offset)
            prev, mode, _ = stabilize_road_mask(fresh, prev, args)
            areas.append(int(prev.sum()))
        self.assertTrue(all(a == 4000 for a in areas), areas)
        self.assertEqual(max(areas), 4000)  # no growth


class TestStabilizeAccumulateMode(unittest.TestCase):
    def test_accumulate_unions_and_grows(self):
        # Legacy behaviour preserved: overlapping fresh ROI is unioned in.
        previous = band(50, start_col=0)        # cols 0-49
        fresh = band(50, start_col=30)          # cols 30-79, overlap ratio 0.4 >= 0.25
        mask, mode, overlap = stabilize_road_mask(
            fresh, previous, make_args(mode="accumulate")
        )
        self.assertIn("temporal_fill", mode)
        self.assertEqual(int(mask.sum()), 8000)            # cols 0-79 unioned
        self.assertGreater(int(mask.sum()), int(previous.sum()))

    def test_accumulate_keep_previous_on_low_overlap(self):
        # Legacy guard: a fresh ROI with too little overlap is rejected, previous kept.
        previous = band(40, start_col=0)
        fresh = band(40, start_col=60)          # zero overlap
        mask, mode, overlap = stabilize_road_mask(
            fresh, previous, make_args(mode="accumulate")
        )
        self.assertEqual(mode, "keep_previous")
        self.assertEqual(int(mask[:, :40].sum()), 4000)    # previous (left) kept
        self.assertEqual(int(mask[:, 60:].sum()), 0)


class TestRoadObservationTooLarge(unittest.TestCase):
    def test_gate_thresholds(self):
        self.assertTrue(road_observation_too_large(6000, 10000, 0.5))
        self.assertFalse(road_observation_too_large(4000, 10000, 0.5))
        self.assertFalse(road_observation_too_large(5000, 10000, 0.5))   # strict >
        self.assertFalse(road_observation_too_large(9999, 10000, 0.0))   # disabled
        self.assertFalse(road_observation_too_large(100, 0, 0.5))        # no frame


if __name__ == "__main__":
    unittest.main()
