# test/test_person_on_road.py
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from task2_road_hazard_lib.person import feet_on_road, persons_on_road
from task2_road_hazard_lib.processing import process_frame
from task2_road_hazard_lib.road import RoadMaskState
from task2_road_hazard_lib.hazards import TemporalConfirmation


def _person_bar(shape, rows, cols):
    """Vertical person-shaped mask occupying [rows] x [cols]."""
    m = np.zeros(shape, dtype=bool)
    r0, r1 = rows
    c0, c1 = cols
    m[r0:r1 + 1, c0:c1 + 1] = True
    return m


def _road_band(shape, rows):
    m = np.zeros(shape, dtype=bool)
    r0, r1 = rows
    m[r0:r1 + 1, :] = True
    return m


class TestFeetOnRoad(unittest.TestCase):
    shape = (20, 20)

    def test_feet_on_road_true(self):
        # Person standing with feet inside the bottom road band.
        person = _person_bar(self.shape, rows=(4, 17), cols=(8, 11))
        road = _road_band(self.shape, rows=(14, 19))
        self.assertTrue(feet_on_road(person, road, band_ratio=0.2,
                                     min_foot_overlap_pixels=3))

    def test_feet_above_road_false(self):
        # Person is higher up; feet (row ~12) never reach the road (rows 17-19).
        person = _person_bar(self.shape, rows=(2, 12), cols=(8, 11))
        road = _road_band(self.shape, rows=(17, 19))
        self.assertFalse(feet_on_road(person, road, band_ratio=0.2,
                                      min_foot_overlap_pixels=3))

    def test_body_crosses_road_but_feet_offroad_false(self):
        # Road is a mid band (8-11). The person's BODY crosses it, but the feet
        # band (bottom of rows 4-18) is below the road -> must be False. This is
        # what distinguishes the feet rule from a full-mask overlap rule.
        person = _person_bar(self.shape, rows=(4, 18), cols=(8, 11))
        road = _road_band(self.shape, rows=(8, 11))
        self.assertFalse(feet_on_road(person, road, band_ratio=0.2,
                                      min_foot_overlap_pixels=3))

    def test_empty_mask_false(self):
        road = _road_band(self.shape, rows=(14, 19))
        self.assertFalse(feet_on_road(np.zeros(self.shape, bool), road))
        self.assertFalse(feet_on_road(None, road))
        self.assertFalse(feet_on_road(_person_bar(self.shape, (4, 17), (8, 11)), None))


class TestPersonsOnRoad(unittest.TestCase):
    shape = (20, 20)

    def test_keeps_only_feet_on_road(self):
        road = _road_band(self.shape, rows=(14, 19))
        on = {"mask": _person_bar(self.shape, (4, 17), (8, 11)),
              "box": [8, 4, 11, 17], "score": 0.8}
        off = {"mask": _person_bar(self.shape, (2, 10), (2, 4)),
               "box": [2, 2, 4, 10], "score": 0.9}
        args = types.SimpleNamespace(
            person_foot_band_ratio=0.2, road_expand_pixels=0,
            person_min_foot_overlap_pixels=3)
        kept = persons_on_road([on, off], road, args)
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0], on)

    def test_no_road_returns_empty(self):
        args = types.SimpleNamespace(
            person_foot_band_ratio=0.2, road_expand_pixels=0,
            person_min_foot_overlap_pixels=3)
        on = {"mask": _person_bar(self.shape, (4, 17), (8, 11)),
              "box": [8, 4, 11, 17], "score": 0.8}
        self.assertEqual(persons_on_road([on], None, args), [])


# NOTE: TestProcessFramePersonBypassesDepth removed -- road_person detection is
# disabled for now (no prompt + no process_frame routing). The person.py helpers
# (feet_on_road, persons_on_road) are kept and still tested above so the feature
# can be re-wired later.


if __name__ == "__main__":
    unittest.main()
