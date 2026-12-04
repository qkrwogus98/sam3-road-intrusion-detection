from __future__ import annotations

import unittest

import numpy as np

from scripts.task2_road_hazard_lib.depth import filter_by_depth_consistency


def _make_road_mask(shape=(100, 100)) -> np.ndarray:
    """Trapezoidal road mask spanning the bottom ~60% of the frame."""
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    for y in range(40, h):
        width = int(((y - 40) / (h - 40)) * (w * 0.6) + w * 0.2)
        x0 = (w - width) // 2
        mask[y, x0 : x0 + width] = True
    return mask


def _make_hazard_det(mask: np.ndarray, score: float = 0.8) -> dict:
    return {
        "prompt": "puddle",
        "score": score,
        "box": [0.0, 0.0, float(mask.shape[1]), float(mask.shape[0])],
        "mask": mask,
        "area": int(mask.sum()),
    }


class TestFilterByDepthConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = (100, 100)
        self.road_mask = _make_road_mask(self.shape)
        # depth_map: vertical gradient — closer (larger) at the bottom, like real CCTV.
        ys = np.arange(self.shape[0]).reshape(-1, 1)
        self.depth_map = np.broadcast_to(ys, self.shape).astype(np.float32) + 100.0

    def test_accept_hazard_at_same_depth_as_neighboring_road(self) -> None:
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:70, 45:55] = True
        det = _make_hazard_det(hazard_mask)

        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=self.road_mask,
            depth_map=self.depth_map,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
        )
        self.assertEqual(len(kept["road_water"]), 1)
        meta = kept["road_water"][0]["depth_check"]
        self.assertTrue(meta["depth_accepted"])
        # contact line is at same depth as neighbor; rel_diff small
        self.assertIsNotNone(meta["depth_rel_diff_contact"])

    def test_reject_hazard_at_very_different_depth(self) -> None:
        # Hazard's 1-pixel perimeter is forced to a much smaller depth value than
        # the surrounding road → rel_diff much greater than τ.
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:70, 45:55] = True
        broken_depth = self.depth_map.copy()
        broken_depth[59:71, 44:56] = 10.0  # hazard region + 1-pixel halo
        det = _make_hazard_det(hazard_mask)

        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=self.road_mask,
            depth_map=broken_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
        )
        self.assertEqual(len(kept["road_water"]), 0)

    def test_small_contact_and_small_body_falls_back_to_accept(self) -> None:
        # 2x2 hazard fully on road → perimeter ≈ 4, off_road_body = 0 → both branches
        # lack samples → fallback ACCEPT regardless of depth.
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:62, 50:52] = True
        broken_depth = self.depth_map.copy()
        broken_depth[58:64, 48:54] = 10.0
        det = _make_hazard_det(hazard_mask)

        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=self.road_mask,
            depth_map=broken_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
        )
        self.assertEqual(len(kept["road_water"]), 1)
        meta = kept["road_water"][0]["depth_check"]
        self.assertTrue(meta["depth_accepted"])
        self.assertIsNone(meta["depth_rel_diff_contact"])
        self.assertIsNone(meta["depth_rel_diff_body"])

    def test_has_verifiable_detection_true_when_off_body_large(self) -> None:
        from scripts.task2_road_hazard_lib.depth import has_verifiable_detection
        # Phantom-like: most of mask off-road
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[15:55, 60:99] = True
        hazard_mask[55:62, 80:99] = True
        det = _make_hazard_det(hazard_mask)
        self.assertTrue(
            has_verifiable_detection(
                {"road_water": [det]}, road_mask=self.road_mask, min_samples=20
            )
        )

    def test_has_verifiable_detection_false_when_all_small(self) -> None:
        from scripts.task2_road_hazard_lib.depth import has_verifiable_detection
        # Tiny detection fully on road: 2x2 mask → no off-road, perimeter only 4 px
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:62, 50:52] = True
        det = _make_hazard_det(hazard_mask)
        self.assertFalse(
            has_verifiable_detection(
                {"road_water": [det]}, road_mask=self.road_mask, min_samples=20
            )
        )

    def test_has_verifiable_detection_false_when_road_mask_none(self) -> None:
        from scripts.task2_road_hazard_lib.depth import has_verifiable_detection
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:70, 45:55] = True
        det = _make_hazard_det(hazard_mask)
        self.assertFalse(
            has_verifiable_detection(
                {"road_water": [det]}, road_mask=None, min_samples=20
            )
        )

    def test_d12_phantom_mask_rejected_by_off_road_body(self) -> None:
        """D12 핵심 케이스: 마스크 본체는 도로 밖에 있고, 도로엔 살짝만 닿음.

        접지선만 보면 도로와 같은 깊이라 통과하지만, 마스크 본체(off-road)는
        완전히 다른 깊이 → D12로 REJECT.
        """
        # Hazard: 30x30, sitting MOSTLY off-road (only touches road at a thin edge)
        hazard_mask = np.zeros(self.shape, dtype=bool)
        # Place it on the upper-right where the road mask doesn't reach
        hazard_mask[15:55, 60:99] = True
        # But have a tiny part touching the road (extend a thin foot down)
        hazard_mask[55:62, 80:99] = True

        # Verify the geometry actually creates phantom-like overlap
        assert (hazard_mask & self.road_mask).sum() > 0, "test geometry: must touch road"
        assert (hazard_mask & ~self.road_mask).sum() > 500, "test geometry: most must be off-road"

        det = _make_hazard_det(hazard_mask)

        # Phantom-like depth: off-road body is at totally different depth (far background)
        phantom_depth = self.depth_map.copy()
        phantom_depth[15:55, 60:99] = 5.0   # off-road part: very different value

        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=self.road_mask,
            depth_map=phantom_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
        )
        self.assertEqual(len(kept["road_water"]), 0,
                         "Phantom mask with off-road body at different depth must be rejected")

    def test_substantial_road_overlap_does_not_reject_on_far_body(self) -> None:
        """Large true hazards can extend off-road while still meaningfully occupying road."""
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[50:80, 45:95] = True
        det = _make_hazard_det(hazard_mask)
        det["road_overlap_ratio"] = float((hazard_mask & self.road_mask).sum()) / float(
            hazard_mask.sum()
        )
        self.assertGreater(det["road_overlap_ratio"], 0.2)

        mixed_depth = self.depth_map.copy()
        mixed_depth[hazard_mask & ~self.road_mask] = 5.0

        kept = filter_by_depth_consistency(
            {"road_fallen_tree": [det]},
            road_mask=self.road_mask,
            depth_map=mixed_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
        )
        self.assertEqual(len(kept["road_fallen_tree"]), 1)
        meta = kept["road_fallen_tree"][0]["depth_check"]
        self.assertEqual(meta["depth_body_check_mode"], "phantom_only")
        self.assertFalse(meta["depth_body_reject_enabled"])
        self.assertGreater(meta["depth_body_road_overlap_ratio"], 0.2)
        self.assertGreater(meta["depth_rel_diff_body"], 0.15)

    def test_body_check_mode_always_rejects_far_body(self) -> None:
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[50:80, 45:95] = True
        det = _make_hazard_det(hazard_mask)
        det["road_overlap_ratio"] = float((hazard_mask & self.road_mask).sum()) / float(
            hazard_mask.sum()
        )

        mixed_depth = self.depth_map.copy()
        mixed_depth[hazard_mask & ~self.road_mask] = 5.0

        kept = filter_by_depth_consistency(
            {"road_fallen_tree": [det]},
            road_mask=self.road_mask,
            depth_map=mixed_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
            body_check_mode="always",
        )
        self.assertEqual(len(kept["road_fallen_tree"]), 0)

    def test_body_check_mode_off_ignores_far_body(self) -> None:
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[15:55, 60:99] = True
        hazard_mask[55:62, 80:99] = True
        det = _make_hazard_det(hazard_mask)

        mixed_depth = self.depth_map.copy()
        mixed_depth[15:55, 60:99] = 5.0

        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=self.road_mask,
            depth_map=mixed_depth,
            tau=0.15,
            neighbor_radius=24,
            min_samples=20,
            body_check_mode="off",
        )
        self.assertEqual(len(kept["road_water"]), 1)
        meta = kept["road_water"][0]["depth_check"]
        self.assertFalse(meta["depth_body_reject_enabled"])

    def test_empty_input_returns_empty_categories(self) -> None:
        kept = filter_by_depth_consistency(
            {"road_water": [], "road_rock": []},
            road_mask=self.road_mask,
            depth_map=self.depth_map,
        )
        self.assertEqual(kept["road_water"], [])
        self.assertEqual(kept["road_rock"], [])

    def test_passthrough_when_road_mask_none(self) -> None:
        hazard_mask = np.zeros(self.shape, dtype=bool)
        hazard_mask[60:70, 45:55] = True
        det = _make_hazard_det(hazard_mask)
        kept = filter_by_depth_consistency(
            {"road_water": [det]},
            road_mask=None,
            depth_map=self.depth_map,
        )
        self.assertEqual(len(kept["road_water"]), 1)
        self.assertIn("depth_check", kept["road_water"][0])
        self.assertTrue(kept["road_water"][0]["depth_check"]["depth_accepted"])


if __name__ == "__main__":
    unittest.main()
