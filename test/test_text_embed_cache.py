from __future__ import annotations

import unittest

from scripts.task2_road_hazard_lib import runtime
from scripts.task2_road_hazard_lib.constants import ROAD_PROMPTS
from scripts.task2_road_hazard_lib.hazards import flat_hazard_prompts, known_prompt_lists


class _FakeLangBackbone:
    def __init__(self):
        self.moved_to = None

    def to(self, dev):
        self.moved_to = dev
        return self


class _FakeBackbone:
    def __init__(self):
        self.calls = []
        self.language_backbone = _FakeLangBackbone()

    def forward_text(self, captions, *args, **kwargs):
        self.calls.append(tuple(captions))
        return {"language_features": ("feat", tuple(captions))}


class _FakeModel:
    def __init__(self):
        self.backbone = _FakeBackbone()


class _FakeProc:
    def __init__(self):
        self.model = _FakeModel()
        self.device = "cpu"


class TestTextEmbedCache(unittest.TestCase):
    def test_memoizes_per_distinct_prompt_list(self) -> None:
        proc = _FakeProc()
        runtime.install_text_embed_cache(proc)
        bk = proc.model.backbone

        a1 = bk.forward_text(["road"])
        a2 = bk.forward_text(["road"])          # cache hit -> no new encode
        b1 = bk.forward_text(["rock", "mud"])

        self.assertIs(a1, a2)                    # same cached object reused
        self.assertEqual(bk.calls, [("road",), ("rock", "mud")])  # encoded once each
        self.assertEqual(b1["language_features"][1], ("rock", "mud"))

    def test_install_is_idempotent(self) -> None:
        proc = _FakeProc()
        c1 = runtime.install_text_embed_cache(proc)
        c2 = runtime.install_text_embed_cache(proc)
        self.assertIs(c1, c2)


class TestOffloadTextEncoder(unittest.TestCase):
    def test_precomputes_then_offloads_and_guards_miss(self) -> None:
        proc = _FakeProc()
        bk = proc.model.backbone
        lists = [["road"], ["rock", "mud"]]

        runtime.offload_text_encoder(proc, lists)

        # both prompt lists were pre-encoded before offload
        self.assertEqual(set(bk.calls), {("road",), ("rock", "mud")})
        # encoder weights moved off the GPU
        self.assertEqual(bk.language_backbone.moved_to, "cpu")

        # cached prompts still served with no further encode
        before = list(bk.calls)
        bk.forward_text(["road"])
        self.assertEqual(bk.calls, before)

        # an uncached prompt after offload raises (prompts must be fixed)
        with self.assertRaises(RuntimeError):
            bk.forward_text(["never-seen"])


class TestKnownPromptLists(unittest.TestCase):
    def test_covers_road_hazard_and_combined(self) -> None:
        lists = known_prompt_lists()
        road = list(ROAD_PROMPTS)
        hazard = [p for _, p in flat_hazard_prompts()]
        # single-road decode(s), the hazard flat list, and the combined clip list
        self.assertIn(hazard, lists)
        self.assertIn(road + hazard, lists)
        for p in road:
            self.assertIn([p], lists)


if __name__ == "__main__":
    unittest.main()
