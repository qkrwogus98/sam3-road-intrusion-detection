from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from scripts.task2_road_hazard_lib.tracking import HazardTracker, build_hazard_tracker


def square(top, left, size=20, h=100, w=100):
    """A solid square boolean mask on a fixed-size frame."""
    m = np.zeros((h, w), dtype=bool)
    m[top : top + size, left : left + size] = True
    return m


def det(mask, score=0.9):
    """Build a detection dict shaped like the pipeline's (mask + box + score + area)."""
    ys, xs = np.where(mask)
    box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    return {"mask": mask, "box": box, "score": score, "area": int(mask.sum())}


def tracker(max_age_sec=30.0, min_hits=2, iou=0.3, centroid=50.0):
    return HazardTracker(
        max_age_sec=max_age_sec,
        min_hits=min_hits,
        iou_match_threshold=iou,
        centroid_match_dist=centroid,
    )


class TestSameHazardKeepsId(unittest.TestCase):
    def test_same_hazard_same_id_and_dwell(self):
        t = tracker(min_hits=2)
        rock = square(40, 40)
        ids = []
        last_summary = None
        for ts in (0.0, 10.0, 20.0):
            d = det(rock)
            last_summary = t.update({"road_rock": [d]}, ts)
            ids.append(d["track_id"])
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[1], ids[2])           # same id across all three frames
        self.assertEqual(last_summary["unique_hazard_count"], 1)
        active = last_summary["active_tracks"]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["dwell_sec"], 20.0)   # 20s on road (0 -> 20)


class TestDisappearBeyondMaxAge(unittest.TestCase):
    def test_reappear_after_max_age_gets_new_id(self):
        t = tracker(max_age_sec=30.0, min_hits=1)
        rock = square(40, 40)
        d0 = det(rock)
        t.update({"road_rock": [d0]}, 0.0)
        t.update({"road_rock": []}, 100.0)          # gone for 100s > max_age -> retired
        d1 = det(rock)
        summary = t.update({"road_rock": [d1]}, 110.0)
        self.assertNotEqual(d0["track_id"], d1["track_id"])
        self.assertEqual(summary["unique_hazard_count"], 2)


class TestReappearWithinMaxAge(unittest.TestCase):
    def test_missed_one_sample_keeps_id(self):
        t = tracker(max_age_sec=30.0, min_hits=1)
        rock = square(40, 40)
        d0 = det(rock)
        t.update({"road_rock": [d0]}, 0.0)
        t.update({"road_rock": []}, 10.0)           # one missed sample (10s < 30s)
        d2 = det(rock)
        summary = t.update({"road_rock": [d2]}, 20.0)
        self.assertEqual(d0["track_id"], d2["track_id"])
        self.assertEqual(summary["unique_hazard_count"], 1)


class TestTwoDistinctHazards(unittest.TestCase):
    def test_two_same_category_get_distinct_stable_ids(self):
        t = tracker(min_hits=1)
        a, b = square(10, 10), square(10, 70)       # non-overlapping
        da, db = det(a), det(b)
        t.update({"road_water": [da, db]}, 0.0)
        self.assertNotEqual(da["track_id"], db["track_id"])
        # next frame: ids stay attached to the same masks
        da2, db2 = det(a), det(b)
        t.update({"road_water": [da2, db2]}, 10.0)
        self.assertEqual(da2["track_id"], da["track_id"])
        self.assertEqual(db2["track_id"], db["track_id"])


class TestMinHitsGating(unittest.TestCase):
    def test_min_hits_two_gates_count_and_alert(self):
        t = tracker(min_hits=2)
        rock = square(40, 40)
        s0 = t.update({"road_rock": [det(rock)]}, 0.0)
        self.assertEqual(s0["new_track_ids"], [])       # not yet confirmed
        self.assertEqual(s0["unique_hazard_count"], 0)
        s1 = t.update({"road_rock": [det(rock)]}, 10.0)
        self.assertEqual(len(s1["new_track_ids"]), 1)   # confirmed -> alert exactly once
        self.assertEqual(s1["unique_hazard_count"], 1)
        s2 = t.update({"road_rock": [det(rock)]}, 20.0)
        self.assertEqual(s2["new_track_ids"], [])       # already alerted (dedup)
        self.assertEqual(s2["unique_hazard_count"], 1)


class TestDwellTime(unittest.TestCase):
    def test_dwell_equals_last_minus_first(self):
        # max_age large enough that the 60s span does not retire the track
        # (in real 10s-sampling operation last_seen is refreshed each sample).
        t = tracker(min_hits=1, max_age_sec=120.0)
        rock = square(40, 40)
        t.update({"road_rock": [det(rock)]}, 5.0)
        summary = t.update({"road_rock": [det(rock)]}, 65.0)
        self.assertEqual(summary["active_tracks"][0]["dwell_sec"], 60.0)


class TestTrackIdAssignedInPlace(unittest.TestCase):
    def test_update_mutates_detection_dict(self):
        t = tracker(min_hits=1)
        d = det(square(40, 40))
        self.assertNotIn("track_id", d)
        t.update({"road_rock": [d]}, 0.0)
        self.assertIn("track_id", d)
        self.assertIsInstance(d["track_id"], int)


class TestCategoryIsolation(unittest.TestCase):
    def test_same_pixels_different_category_distinct_ids(self):
        t = tracker(min_hits=1)
        same = square(40, 40)
        d_rock, d_water = det(same), det(same)      # identical pixels, different category
        t.update({"road_rock": [d_rock], "road_water": [d_water]}, 0.0)
        self.assertNotEqual(d_rock["track_id"], d_water["track_id"])


class TestTrackerIsolation(unittest.TestCase):
    def test_two_instances_do_not_share_state(self):
        t1, t2 = tracker(min_hits=1), tracker(min_hits=1)
        rock = square(40, 40)
        d1, d2 = det(rock), det(rock)
        s1 = t1.update({"road_rock": [d1]}, 0.0)
        s2 = t2.update({"road_rock": [d2]}, 0.0)
        self.assertEqual(d1["track_id"], 1)
        self.assertEqual(d2["track_id"], 1)         # independent id counters
        self.assertEqual(s1["unique_hazard_count"], 1)
        self.assertEqual(s2["unique_hazard_count"], 1)


class TestCentroidFallback(unittest.TestCase):
    def test_centroid_links_when_iou_is_zero(self):
        # Non-overlapping masks (IoU=0) but centroids within centroid_match_dist
        # must re-link to the same track via the fallback, not spawn a new id.
        t = tracker(min_hits=1, iou=0.3, centroid=50.0)
        a = square(40, 40, size=20)          # box (40,40,60,60), centroid (50,50)
        b = square(40, 62, size=20)          # box (62,40,82,60), centroid (72,50); no overlap
        self.assertEqual(int(np.logical_and(a, b).sum()), 0)
        da = det(a)
        t.update({"road_rock": [da]}, 0.0)
        db = det(b)
        t.update({"road_rock": [db]}, 10.0)
        self.assertEqual(db["track_id"], da["track_id"])   # linked by centroid, not IoU


class TestSafeIouShapeGuard(unittest.TestCase):
    def test_safe_iou_shape_mismatch_and_none(self):
        t = tracker(min_hits=1)
        self.assertEqual(
            t._safe_iou(square(10, 10, h=100, w=100), square(10, 10, h=120, w=120)), 0.0
        )
        self.assertEqual(t._safe_iou(square(10, 10), None), 0.0)

    def test_resolution_change_does_not_link_via_centroid(self):
        # After a frame-size change the centroid fallback must NOT merge an old-res
        # track with a new-res detection even if pixel centroids coincide.
        t = tracker(min_hits=1, centroid=50.0)
        small = square(40, 40, size=20, h=100, w=100)   # centroid (50,50)
        big = square(40, 40, size=20, h=200, w=200)     # centroid (50,50), different shape
        d0 = det(small)
        t.update({"road_rock": [d0]}, 0.0)
        d1 = det(big)
        summary = t.update({"road_rock": [d1]}, 10.0)
        self.assertNotEqual(d1["track_id"], d0["track_id"])
        self.assertEqual(summary["unique_hazard_count"], 2)


class TestNoneTimestamp(unittest.TestCase):
    def test_image_batch_clock_is_frame_based_and_dwell_none(self):
        # Image-batch path passes timestamp_sec=None: the tracker still persists ids
        # via a frame counter, but dwell is reported as None (no wall-clock).
        t = tracker(min_hits=1)
        rock = square(40, 40)
        d0 = det(rock)
        t.update({"road_rock": [d0]}, None)
        d1 = det(rock)
        summary = t.update({"road_rock": [d1]}, None)
        self.assertEqual(d1["track_id"], d0["track_id"])
        self.assertIsNone(summary["active_tracks"][0]["dwell_sec"])


class TestNonMonotonicTimestamp(unittest.TestCase):
    def test_backward_timestamp_never_yields_negative_dwell(self):
        # cv2 CAP_PROP_POS_MSEC can step backwards on VFR/B-frame video; the clock is
        # clamped so the track survives, keeps its id, and dwell stays >= 0.
        t = tracker(min_hits=1, max_age_sec=30.0)
        rock = square(40, 40)
        t.update({"road_rock": [det(rock)]}, 10.0)
        summary = t.update({"road_rock": [det(rock)]}, 5.0)   # backward jump
        active = summary["active_tracks"]
        self.assertEqual(len(active), 1)                      # not retired
        self.assertGreaterEqual(active[0]["dwell_sec"], 0.0)  # never negative
        self.assertEqual(active[0]["dwell_sec"], 0.0)


class TestTieredAgeOut(unittest.TestCase):
    def test_unconfirmed_retires_fast_confirmed_persists_long(self):
        # Enables a long max_age (e.g. 12h) without accumulating noise tracks:
        # unconfirmed (single-hit) tracks retire at unconfirmed_max_age, while a
        # confirmed hazard survives gaps up to the full max_age.
        t = HazardTracker(
            max_age_sec=1000.0, min_hits=2,
            iou_match_threshold=0.3, centroid_match_dist=50.0,
            unconfirmed_max_age_sec=100.0,
        )
        rock = square(40, 40)
        # (a) one sighting -> unconfirmed; idle past 100s -> retired -> respawns new id
        d0 = det(rock)
        t.update({"road_rock": [d0]}, 0.0)
        t.update({"road_rock": []}, 200.0)            # 200 > 100 -> unconfirmed retires
        d1 = det(rock)
        t.update({"road_rock": [d1]}, 210.0)
        self.assertNotEqual(d1["track_id"], d0["track_id"])
        # (b) confirm it (2nd hit), then idle 400s (< max_age 1000) -> survives, same id
        t.update({"road_rock": [det(rock)]}, 220.0)   # hit 2 -> confirmed
        t.update({"road_rock": []}, 620.0)            # 400s gap, confirmed -> survive
        d2 = det(rock)
        t.update({"road_rock": [d2]}, 630.0)
        self.assertEqual(d2["track_id"], d1["track_id"])

    def test_unconfirmed_age_capped_at_max_age(self):
        # unconfirmed age can never exceed max_age (would invert the tiers).
        t = HazardTracker(max_age_sec=30.0, min_hits=2,
                          iou_match_threshold=0.3, centroid_match_dist=50.0,
                          unconfirmed_max_age_sec=300.0)
        self.assertEqual(t.unconfirmed_max_age_sec, 30.0)


class TestFactoryDistinctInstances(unittest.TestCase):
    def test_build_hazard_tracker_returns_independent_instances(self):
        args = SimpleNamespace(
            track_max_age_sec=30.0, track_min_hits=2,
            track_iou_match_threshold=0.3, track_centroid_match_dist=50.0,
        )
        t1, t2 = build_hazard_tracker(args), build_hazard_tracker(args)
        self.assertIsInstance(t1, HazardTracker)
        self.assertIsNot(t1, t2)                              # per-stream isolation
        self.assertEqual(t1.max_age_sec, 30.0)
        self.assertEqual(t1.min_hits, 2)


if __name__ == "__main__":
    unittest.main()
