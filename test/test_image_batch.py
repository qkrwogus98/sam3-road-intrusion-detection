from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.task2_road_hazard_lib import runtime


class TestBuildBatchPairs(unittest.TestCase):
    def test_cross_product_ordering(self) -> None:
        # k -> (img = k // P, prompt = k % P): img repeated P times, prompts tiled N.
        img_ids, text_ids = runtime._build_batch_pairs(3, 2, "cpu")
        self.assertEqual(img_ids.tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(text_ids.tolist(), [0, 1, 0, 1, 0, 1])

    def test_single_image_matches_zeros(self) -> None:
        # N=1 collapses to the existing 1-image x P-prompt shape (img_ids all zero).
        img_ids, text_ids = runtime._build_batch_pairs(1, 4, "cpu")
        self.assertEqual(img_ids.tolist(), [0, 0, 0, 0])
        self.assertEqual(text_ids.tolist(), [0, 1, 2, 3])


class TestInferImageBatchGuards(unittest.TestCase):
    def test_no_images_returns_empty(self) -> None:
        self.assertEqual(runtime.infer_image_batch(object(), [], ["a"]), [])

    def test_no_prompts_returns_empty_per_image(self) -> None:
        self.assertEqual(
            runtime.infer_image_batch(object(), ["i0", "i1"], []),
            [[], []],
        )

    def test_falls_back_to_serial_per_image_on_error(self) -> None:
        images = ["i0", "i1"]
        prompts = ["a", "b"]

        def boom(*a, **k):
            raise RuntimeError("batched image path blew up")

        set_calls = []

        def fake_set_image(processor, image):
            set_calls.append(image)
            return {"backbone_out": {}}

        def fake_prompts_batched(processor, base_state, ps):
            # serial fallback reuses the existing 1-image x P-prompt batched path
            return [[{"prompt": p, "img": base_state["tag"]}] for p in ps]

        def tag_set_image(processor, image):
            set_calls.append(image)
            return {"backbone_out": {}, "tag": image}

        with (
            patch.object(runtime, "_infer_image_batch", side_effect=boom),
            patch.object(runtime, "set_image_once", side_effect=tag_set_image),
            patch.object(runtime, "infer_prompts_batched", side_effect=fake_prompts_batched),
            patch.object(runtime, "_free_backbone"),
        ):
            out = runtime.infer_image_batch(SimpleNamespace(), images, prompts)

        self.assertEqual(set_calls, images)  # one encode per image
        self.assertEqual(out[0][0][0]["img"], "i0")
        self.assertEqual(out[1][1][0]["prompt"], "b")


class _FakeBackbone:
    def forward_text(self, prompts, device):
        return {"language_features": prompts}


class _FakeModel:
    def __init__(self) -> None:
        self.backbone = _FakeBackbone()
        self.captured_find = None
        self.captured_dummy = None

    def _get_dummy_prompt(self, num_prompts=1):
        self.captured_dummy = num_prompts
        return ("dummy", num_prompts)

    def forward_grounding(self, backbone_out, find_input, geometric_prompt, find_target):
        self.captured_find = find_input
        return {"backbone_out": backbone_out}


class _FakeProcessor:
    def __init__(self) -> None:
        self.model = _FakeModel()
        self.device = "cpu"

    def set_image_batch(self, images):
        return {
            "backbone_out": {"backbone_fpn": ["feat"]},
            "original_heights": [10 * (i + 1) for i in range(len(images))],
            "original_widths": [20 * (i + 1) for i in range(len(images))],
        }


class TestInferImageBatchOrchestration(unittest.TestCase):
    def test_builds_cross_pairs_and_regroups_grid(self) -> None:
        proc = _FakeProcessor()
        images = ["i0", "i1"]
        prompts = ["a", "b", "c"]

        def fake_post(processor, outputs, index, prompt, img_h, img_w):
            # echo what the postprocessor was handed so we can assert mapping
            return [{"index": index, "prompt": prompt, "h": img_h, "w": img_w}]

        with (
            patch.object(runtime, "_postprocess_batched_prompt", side_effect=fake_post),
            patch.object(runtime, "processor_amp_context", return_value=__import__("contextlib").nullcontext()),
        ):
            grid = runtime.infer_image_batch(proc, images, prompts)

        # cross product img_ids / text_ids reached forward_grounding
        self.assertEqual(proc.model.captured_find.img_ids.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(proc.model.captured_find.text_ids.tolist(), [0, 1, 2, 0, 1, 2])
        self.assertEqual(proc.model.captured_dummy, 6)  # N*P pairs

        # grid[i][p] decoded from flat index i*P+p with image i's own size
        self.assertEqual(len(grid), 2)
        self.assertEqual(len(grid[0]), 3)
        self.assertEqual(grid[0][2][0]["index"], 2)
        self.assertEqual(grid[1][0][0]["index"], 3)
        self.assertEqual(grid[0][0][0]["prompt"], "a")
        self.assertEqual(grid[1][2][0]["prompt"], "c")
        # per-image original size used (image 1 -> h=20, w=40)
        self.assertEqual(grid[1][0][0]["h"], 20)
        self.assertEqual(grid[1][0][0]["w"], 40)


if __name__ == "__main__":
    unittest.main()
