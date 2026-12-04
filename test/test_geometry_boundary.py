from __future__ import annotations

import unittest

import numpy as np

from scripts.task2_road_hazard_lib.geometry import boundary_pixels


class TestBoundaryPixels(unittest.TestCase):
    def test_empty_mask_returns_empty(self) -> None:
        mask = np.zeros((10, 10), dtype=bool)
        out = boundary_pixels(mask)
        self.assertEqual(out.dtype, np.bool_)
        self.assertEqual(out.sum(), 0)

    def test_single_pixel_is_its_own_boundary(self) -> None:
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        out = boundary_pixels(mask)
        self.assertTrue(out[2, 2])
        self.assertEqual(out.sum(), 1)

    def test_filled_square_returns_only_perimeter(self) -> None:
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 2:8] = True
        out = boundary_pixels(mask)
        # 6x6 filled, 4x4 interior eroded → 36 - 16 = 20 perimeter pixels
        self.assertEqual(out.sum(), 20)
        self.assertTrue(out[2, 2])
        self.assertFalse(out[5, 5])

    def test_output_subset_of_input(self) -> None:
        rng = np.random.default_rng(0)
        mask = rng.random((20, 20)) > 0.5
        out = boundary_pixels(mask)
        # Every boundary pixel must lie inside the original mask
        self.assertFalse(np.any(out & ~mask))


if __name__ == "__main__":
    unittest.main()
