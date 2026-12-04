from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.task2_road_hazard_lib import processing
from scripts.task2_road_hazard_lib.constants import ROAD_PROMPTS
from scripts.task2_road_hazard_lib.hazards import flat_hazard_prompts
from scripts.task2_road_hazard_lib.road import RoadMaskState


class TestProcessClipFrames(unittest.TestCase):
    def test_chunks_by_batch_size_and_preserves_capture_order(self) -> None:
        n_road = len(ROAD_PROMPTS)
        n_haz = len(flat_hazard_prompts())
        expected_prompts = list(ROAD_PROMPTS) + [p for _, p in flat_hazard_prompts()]

        T = 5
        frames = [(f"img{i}", i, float(i), f"depth{i}") for i in range(T)]
        args = SimpleNamespace(
            tile_mode="off",
            clip_batch_size=2,
            max_detections_per_category=10,
            dedupe_iou=0.7,
        )

        chunk_sizes = []
        seen_prompts = []

        def fake_batch(processor, images, prompts):
            chunk_sizes.append(len(images))
            seen_prompts.append(list(prompts))
            # one detection list per prompt per image, tagged with the source image
            return [[[{"im": im, "p": prompts[j]}] for j in range(len(prompts))]
                    for im in images]

        grouped_lengths = []

        def fake_group(pairs, per_prompt, maxd, iou):
            grouped_lengths.append(len(per_prompt))
            return {"road_rock": per_prompt}

        road_obs = []

        def fake_get_road(processor, image, base_state, a, state, cache, *,
                          frame_index, timestamp_sec, road_observation):
            road_obs.append((frame_index, road_observation))
            return ("ROADMASK", "road")

        finalize_order = []

        def fake_finalize(image, hazard_results, road_mask, road_prompt, a, state,
                          temporal, **kw):
            finalize_order.append(kw["frame_index"])
            return ({"frame_index": kw["frame_index"]}, road_mask, hazard_results)

        with (
            patch.object(processing, "infer_image_batch", side_effect=fake_batch),
            patch.object(processing, "choose_best_road_mask_from_dets",
                         return_value=("ROADMASK", "road", [])),
            patch.object(processing, "get_road_mask_for_frame", side_effect=fake_get_road),
            patch.object(processing, "group_hazard_dets", side_effect=fake_group),
            patch.object(processing, "finalize_frame", side_effect=fake_finalize),
        ):
            out = processing.process_clip_frames(
                frames,
                processor=object(),
                args=args,
                road_state=RoadMaskState(),   # no ROI yet -> cold start (combined batch)
                temporal=object(),
                tracker=None,
                cache_path=None,
            )

        # VRAM-bounded sub-batching: 5 frames at batch_size 2 -> 2, 2, 1
        self.assertEqual(chunk_sizes, [2, 2, 1])
        # cold start decodes road prompts first, then the flattened hazard prompts
        for prompts in seen_prompts:
            self.assertEqual(prompts, expected_prompts)
        # finalize runs once per frame in capture order (stateful updates ordered)
        self.assertEqual(finalize_order, [0, 1, 2, 3, 4])
        # only the hazard slice (drop the n_road road prompts) is regrouped
        self.assertEqual(grouped_lengths, [n_haz] * T)
        # a road observation is offered for every frame; the gate inside
        # get_road_mask_for_frame decides whether to consume it
        self.assertEqual([r[0] for r in road_obs], [0, 1, 2, 3, 4])
        self.assertEqual(road_obs[0][1], ("ROADMASK", "road"))
        self.assertEqual(len(out), T)
        self.assertEqual(n_road, len(ROAD_PROMPTS))

    def test_steady_state_runs_hazard_only_when_no_refresh_due(self) -> None:
        # ROI already established + frames within the 60 s refresh window: "road"
        # must NOT be decoded (only the 8 hazard prompts), saving ~9% of grounding.
        hazard = [p for _, p in flat_hazard_prompts()]
        road_state = RoadMaskState(mask=object(), prompt="road",
                                   updated_timestamp_sec=1000.0)
        frames = [(f"img{i}", i, 1000.0 + i, f"d{i}") for i in range(4)]
        args = SimpleNamespace(tile_mode="off", clip_batch_size=8,
                               max_detections_per_category=10, dedupe_iou=0.7)

        seen_prompts = []

        def fake_batch(processor, images, prompts):
            seen_prompts.append(list(prompts))
            return [[[{"p": prompts[j]}] for j in range(len(prompts))] for _ in images]

        obs_seen = []

        def fake_get_road(processor, image, base_state, a, state, cache, *,
                          frame_index, timestamp_sec, road_observation):
            obs_seen.append(road_observation)
            return ("M", "road")

        with (
            patch.object(processing, "infer_image_batch", side_effect=fake_batch),
            patch.object(processing, "get_road_mask_for_frame", side_effect=fake_get_road),
            patch.object(processing, "group_hazard_dets", side_effect=lambda *a, **k: {}),
            patch.object(processing, "finalize_frame",
                         side_effect=lambda *a, **k: ({}, a[2], a[1])),
        ):
            processing.process_clip_frames(
                frames, processor=object(), args=args, road_state=road_state,
                temporal=object(), tracker=None, cache_path=None,
            )

        self.assertEqual(len(seen_prompts), 1)          # one batch call
        self.assertEqual(seen_prompts[0], hazard)       # hazard only, no "road"
        self.assertNotIn("road", seen_prompts[0])
        self.assertEqual(obs_seen, [None, None, None, None])  # cached ROI reused

    def test_steady_state_decodes_road_only_on_refresh_frame(self) -> None:
        hazard = [p for _, p in flat_hazard_prompts()]
        road_state = RoadMaskState(mask=object(), prompt="road",
                                   updated_timestamp_sec=1000.0)
        # frame 0 inside window; frame 1 is >60 s later -> refresh fires on frame 1
        frames = [("img0", 0, 1000.0, "d0"), ("img1", 1, 1070.0, "d1")]
        args = SimpleNamespace(tile_mode="off", clip_batch_size=8,
                               max_detections_per_category=10, dedupe_iou=0.7)

        calls = []

        def fake_batch(processor, images, prompts):
            calls.append((len(images), list(prompts)))
            return [[[{"p": prompts[j]}] for j in range(len(prompts))] for _ in images]

        obs_seen = []

        def fake_get_road(processor, image, base_state, a, state, cache, *,
                          frame_index, timestamp_sec, road_observation):
            obs_seen.append((frame_index, road_observation))
            return ("M", "road")

        with (
            patch.object(processing, "infer_image_batch", side_effect=fake_batch),
            patch.object(processing, "choose_best_road_mask_from_dets",
                         return_value=("RM", "road", [])),
            patch.object(processing, "get_road_mask_for_frame", side_effect=fake_get_road),
            patch.object(processing, "group_hazard_dets", side_effect=lambda *a, **k: {}),
            patch.object(processing, "finalize_frame",
                         side_effect=lambda *a, **k: ({}, "M", a[1])),
        ):
            processing.process_clip_frames(
                frames, processor=object(), args=args, road_state=road_state,
                temporal=object(), tracker=None, cache_path=None,
            )

        # hazard over all frames, then road over ONLY the single refresh frame
        self.assertEqual(calls[0], (2, hazard))
        self.assertEqual(calls[1], (1, list(ROAD_PROMPTS)))
        self.assertEqual(obs_seen[0][1], None)              # frame 0: cached ROI
        self.assertEqual(obs_seen[1][1], ("RM", "road"))    # frame 1: fresh decode

    def test_empty_frames_returns_empty(self) -> None:
        args = SimpleNamespace(tile_mode="off", clip_batch_size=4)
        self.assertEqual(
            processing.process_clip_frames(
                [], processor=object(), args=args, road_state=object(),
                temporal=object(),
            ),
            [],
        )

    def test_tile_roi_falls_back_to_per_frame(self) -> None:
        args = SimpleNamespace(tile_mode="roi", clip_batch_size=4)
        frames = [("img0", 0, 0.0, "d0"), ("img1", 1, 1.0, "d1")]
        seen = []

        def fake_process_frame(**kw):
            seen.append(kw["frame_index"])
            return ({"frame_index": kw["frame_index"]}, None, {})

        with (
            patch.object(processing, "process_frame", side_effect=fake_process_frame),
            patch.object(processing, "infer_image_batch") as batched,
        ):
            out = processing.process_clip_frames(
                frames, processor=object(), args=args, road_state=object(),
                temporal=object(), tracker=None,
            )

        # tiling needs a per-frame second GPU pass: no cross-frame batching
        batched.assert_not_called()
        self.assertEqual(seen, [0, 1])
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
