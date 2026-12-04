from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.task2_road_hazard_lib.constants import HAZARD_PROMPTS
from scripts.task2_road_hazard_lib import hazards
from scripts.task2_road_hazard_lib import runtime


def _fake_det(prompt: str, idx: int):
    """One detection with a unique single-pixel mask (so dedupe keeps all)."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[idx % 8, idx // 8] = True
    return {"prompt": prompt, "score": 0.9, "box": [0.0, 0.0, 1.0, 1.0],
            "mask": mask, "area": 1}


class TestDetectHazardBatchedRegroup(unittest.TestCase):
    def test_regroups_batched_output_by_category(self) -> None:
        flat = [(c, p) for c, ps in HAZARD_PROMPTS.items() for p in ps]

        def fake_batched(processor, base_state, prompts):
            # caller passes the flattened prompt list, in HAZARD_PROMPTS order
            self.assertEqual(list(prompts), [p for _, p in flat])
            return [[_fake_det(p, i)] for i, p in enumerate(prompts)]

        with patch.object(hazards, "infer_prompts_batched", side_effect=fake_batched):
            results = hazards.detect_hazard_evidence(
                processor=object(), base_state={}, max_detections_per_category=5,
                dedupe_iou=0.9,
            )

        # every category gets exactly its own prompts' detections
        self.assertEqual(set(results), set(HAZARD_PROMPTS))
        for category, prompts in HAZARD_PROMPTS.items():
            got = sorted(d["prompt"] for d in results[category])
            self.assertEqual(got, sorted(prompts))


class TestInferPromptsBatchedGuards(unittest.TestCase):
    def test_empty_prompts_returns_empty(self) -> None:
        self.assertEqual(runtime.infer_prompts_batched(object(), {}, []), [])

    def test_falls_back_to_serial_on_error(self) -> None:
        prompts = ["a", "b"]

        def boom(*a, **k):
            raise RuntimeError("batched path blew up")

        serial_calls = []

        def fake_serial(processor, base_state, prompt):
            serial_calls.append(prompt)
            return [{"prompt": prompt}]

        with (
            patch.object(runtime, "_infer_prompts_batched", side_effect=boom),
            patch.object(runtime, "infer_prompt_from_state", side_effect=fake_serial),
        ):
            out = runtime.infer_prompts_batched(SimpleNamespace(), {}, prompts)

        self.assertEqual(serial_calls, prompts)  # serial path used for each prompt
        self.assertEqual(out, [[{"prompt": "a"}], [{"prompt": "b"}]])


if __name__ == "__main__":
    unittest.main()
