# test/test_change_gate.py
"""Frame-change gating: a static road ROI skips GPU hazard grounding and reuses the
last grounded frame's detections; any real change (or the heartbeat) re-grounds. The
change test runs on EVERY frame so a mid-clip change is never gated away."""
import types
import unittest

import numpy as np
from PIL import Image

from task2_road_hazard_lib.change_gate import (
    ChangeGateState, frame_changed, remember_grounded,
)
from task2_road_hazard_lib.constants import (
    DEFAULT_CHANGE_GATE_DELTA, DEFAULT_CHANGE_GATE_DOWNSCALE,
    DEFAULT_CHANGE_GATE_MIN_CHANGED_PX, DEFAULT_CHANGE_GATE_RATIO, HAZARD_PROMPTS,
)
from task2_road_hazard_lib.hazards import TemporalConfirmation
from task2_road_hazard_lib.processing import _gate_clip, process_clip_frames
from task2_road_hazard_lib.road import RoadMaskState
from task2_road_hazard_lib.tracking import build_hazard_tracker

H, W = 120, 160


def _img(base=80, square=None):
    """Gray frame; ``square`` = (top, left, size, value) paints a bright block."""
    arr = np.full((H, W, 3), base, dtype=np.uint8)
    if square is not None:
        t, l, s, v = square
        arr[t:t + s, l:l + s] = v
    return Image.fromarray(arr, "RGB")


def _full_roi():
    return np.ones((H, W), dtype=bool)


def _gate_kwargs():
    return dict(
        delta=DEFAULT_CHANGE_GATE_DELTA, ratio=DEFAULT_CHANGE_GATE_RATIO,
        min_changed_px=DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
        downscale=DEFAULT_CHANGE_GATE_DOWNSCALE,
    )


class TestFrameChanged(unittest.TestCase):
    def test_no_baseline_fails_open(self):
        st = ChangeGateState()
        changed, frac = frame_changed(_img(), _full_roi(), st, **_gate_kwargs())
        self.assertTrue(changed)           # nothing to compare -> always ground
        self.assertEqual(frac, 1.0)

    def test_identical_frame_is_unchanged(self):
        st = ChangeGateState()
        remember_grounded(st, _img(80), _full_roi(), {}, 0.0)
        changed, frac = frame_changed(_img(80), _full_roi(), st, **_gate_kwargs())
        self.assertFalse(changed)
        self.assertEqual(frac, 0.0)

    def test_added_object_is_a_change(self):
        st = ChangeGateState()
        remember_grounded(st, _img(80), _full_roi(), {}, 0.0)
        # a big bright block well above delta covers far more than ratio of the ROI
        changed, frac = frame_changed(
            _img(80, square=(40, 40, 40, 255)), _full_roi(), st, **_gate_kwargs())
        self.assertTrue(changed)
        self.assertGreater(frac, DEFAULT_CHANGE_GATE_RATIO)

    def test_global_brightness_shift_is_gated(self):
        # zero-mean subtraction makes a uniform lighting change cancel out
        st = ChangeGateState()
        remember_grounded(st, _img(80), _full_roi(), {}, 0.0)
        changed, _ = frame_changed(_img(110), _full_roi(), st, **_gate_kwargs())
        self.assertFalse(changed)

    def test_small_object_floor_trips_below_ratio(self):
        # a tiny bright block: too few pixels for ratio, but the min-changed-px floor
        # still grounds it (distant-rock safety). Use a downscale that preserves it.
        st = ChangeGateState()
        kw = dict(_gate_kwargs())
        kw["downscale"] = 0  # no downscale -> the small block survives at full res
        kw["ratio"] = 0.99   # ratio effectively disabled; only the floor can trip
        remember_grounded(st, _img(80), _full_roi(), {}, 0.0, downscale=0)
        changed, _ = frame_changed(
            _img(80, square=(60, 80, 6, 255)), _full_roi(), st, **kw)  # 36 px > floor 4
        self.assertTrue(changed)

    def test_tiny_common_roi_fails_open(self):
        st = ChangeGateState()
        roi = np.zeros((H, W), dtype=bool)
        roi[0:2, 0:2] = True               # 4 px -> downscales below min_roi_px
        remember_grounded(st, _img(80), roi, {}, 0.0)
        changed, frac = frame_changed(_img(80), roi, st, **_gate_kwargs())
        self.assertTrue(changed)           # not enough ROI to judge -> ground
        self.assertEqual(frac, 1.0)


class TestGateClip(unittest.TestCase):
    """_gate_clip walks a clip's frames and decides ground/skip."""

    def _args(self, max_skip=20.0):
        return types.SimpleNamespace(
            change_gate_delta=DEFAULT_CHANGE_GATE_DELTA,
            change_gate_ratio=DEFAULT_CHANGE_GATE_RATIO,
            change_gate_min_changed_px=DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
            change_gate_downscale=DEFAULT_CHANGE_GATE_DOWNSCALE,
            change_gate_max_skip_sec=max_skip,
        )

    def _frames(self, images, t0=100.0):
        return [(im, i, t0 + i, None) for i, im in enumerate(images)]

    def test_static_clip_skips(self):
        rs = RoadMaskState(mask=_full_roi())
        gs = ChangeGateState()
        remember_grounded(gs, _img(80), rs.mask, {}, 100.0)
        ground, reason = _gate_clip(
            self._frames([_img(80), _img(80), _img(80)], t0=101.0), rs, gs, self._args())
        self.assertFalse(ground)
        self.assertEqual(reason, "static")

    def test_mid_clip_change_grounds(self):
        # frames 0,1 static but frame 2 changed -> the whole clip must ground
        rs = RoadMaskState(mask=_full_roi())
        gs = ChangeGateState()
        remember_grounded(gs, _img(80), rs.mask, {}, 100.0)
        frames = self._frames(
            [_img(80), _img(80), _img(80, square=(40, 40, 40, 255))], t0=101.0)
        ground, reason = _gate_clip(frames, rs, gs, self._args())
        self.assertTrue(ground)
        self.assertEqual(reason, "changed")

    def test_heartbeat_grounds_static_scene(self):
        rs = RoadMaskState(mask=_full_roi())
        gs = ChangeGateState()
        remember_grounded(gs, _img(80), rs.mask, {}, 100.0)
        # 30 s later, still static, but past the 20 s heartbeat
        ground, reason = _gate_clip(
            self._frames([_img(80)], t0=130.0), rs, gs, self._args(max_skip=20.0))
        self.assertTrue(ground)
        self.assertEqual(reason, "heartbeat")


class _Grounder:
    """Fake central grounder: records each (n_images, prompts) forward and returns
    empty per-image/per-prompt detections."""
    def __init__(self):
        self.calls = []

    def __call__(self, imgs, prompts):
        self.calls.append((len(imgs), tuple(prompts)))
        return [[[] for _ in prompts] for _ in imgs]


def _proc_args():
    return types.SimpleNamespace(
        quiet=True, camera_id="cam", tile_mode="off", clip_batch_size=1,
        max_detections_per_category=10, dedupe_iou=0.7, use_yolo=False,
        overlap=0.01, min_road_overlap_pixels=3, road_expand_pixels=0,
        absolute_overlap_max_area=5000, max_road_coverage=0.6, min_mask_area=10,
        refresh_road_each_sample=False, road_refresh_interval_seconds=1e9,
        road_max_mask_frame_ratio=0.5, road_polygon_points=None,
        change_gating=True, change_gate_delta=DEFAULT_CHANGE_GATE_DELTA,
        change_gate_ratio=DEFAULT_CHANGE_GATE_RATIO,
        change_gate_min_changed_px=DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
        change_gate_downscale=DEFAULT_CHANGE_GATE_DOWNSCALE,
        change_gate_max_skip_sec=20.0,
    )


class TestProcessClipFramesGating(unittest.TestCase):
    """End-to-end through process_clip_frames with a fake grounder: a static second
    clip never reaches the GPU, then a changed clip does."""

    def _run(self, gs, rs, grounder, args, images, t0):
        frames = [(im, i, t0 + i, None) for i, im in enumerate(images)]
        return process_clip_frames(
            frames, processor=None, args=args, road_state=rs,
            temporal=TemporalConfirmation(3, 1), tracker=None, cache_path=None,
            grounder=grounder, gate_state=gs,
        )

    def test_static_clip_does_not_ground_then_change_does(self):
        rs = RoadMaskState(mask=_full_roi(), prompt="road", updated_timestamp_sec=0.0)
        gs = ChangeGateState()
        g = _Grounder()
        args = _proc_args()

        # clip 1: warm path, no baseline yet -> grounds hazards (1 forward), sets baseline
        self._run(gs, rs, g, args, [_img(80), _img(80)], t0=100.0)
        self.assertEqual(len(g.calls), 1)
        self.assertEqual(gs.grounded_count, 2)            # 2 frames grounded (frame units)

        # clip 2: identical, within heartbeat -> GATED, grounder not called again
        out = self._run(gs, rs, g, args, [_img(80), _img(80)], t0=103.0)
        self.assertEqual(len(g.calls), 1)                 # no new forward
        self.assertEqual(gs.gated_count, 2)               # 2 frames reused
        self.assertTrue(all(o[0].get("hazard_reused") for o in out))

        # clip 3: a real change -> grounds again
        self._run(gs, rs, g, args, [_img(80, square=(40, 40, 40, 255))], t0=106.0)
        self.assertEqual(len(g.calls), 2)

    def test_reused_baseline_is_not_mutated_by_tracker(self):
        # Regression: tracker.update() stamps det["track_id"] in place. The gated
        # reuse path must copy each det dict so it cannot corrupt the gate baseline
        # stored in gate_state.last_hazard_results.
        rs = RoadMaskState(mask=_full_roi(), prompt="road", updated_timestamp_sec=0.0)
        gs = ChangeGateState()
        args = _proc_args()
        # seed a static baseline whose detection has NO track_id yet
        det = {"mask": _full_roi(), "box": [10, 10, 30, 30], "score": 0.9, "area": 400}
        baseline = {cat: [] for cat in HAZARD_PROMPTS}
        first_cat = next(iter(baseline))
        baseline[first_cat] = [det]
        remember_grounded(gs, _img(80), rs.mask, baseline, 100.0)

        frames = [(_img(80), 0, 101.0, None)]
        out = process_clip_frames(
            frames, processor=None, args=args, road_state=rs,
            temporal=TemporalConfirmation(3, 1), tracker=build_hazard_tracker(args),
            cache_path=None, grounder=_Grounder(), gate_state=gs,
        )
        self.assertTrue(out[0][0].get("hazard_reused"))            # gated as expected
        self.assertNotIn("track_id", det)                          # baseline dict untouched
        self.assertNotIn("track_id", gs.last_hazard_results[first_cat][0])

    def test_disabled_gating_always_grounds(self):
        rs = RoadMaskState(mask=_full_roi(), prompt="road", updated_timestamp_sec=0.0)
        gs = ChangeGateState()
        g = _Grounder()
        args = _proc_args()
        args.change_gating = False                        # off -> byte-identical to before

        self._run(gs, rs, g, args, [_img(80)], t0=100.0)
        self._run(gs, rs, g, args, [_img(80)], t0=103.0)  # identical, but gating off
        self.assertEqual(len(g.calls), 2)                 # grounded both times
        self.assertEqual(gs.grounded_count, 0)            # gate baseline never touched


if __name__ == "__main__":
    unittest.main()
