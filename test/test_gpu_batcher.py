# test/test_gpu_batcher.py
"""GpuBatcher: cross-camera coalescing, prompt grouping, batch-size cap, ordering,
result correctness, and error propagation."""
import threading
import time
import unittest

from task2_road_hazard_lib.gpu_batcher import GpuBatcher


class TestGpuBatcher(unittest.TestCase):
    def test_single_request_results_aligned(self):
        # infer_fn echoes (image, prompts) per image so we can check alignment
        b = GpuBatcher(lambda imgs, pr: [(x, tuple(pr)) for x in imgs],
                       gpu_batch_size=4, wait_ms=0)
        try:
            out = b.infer(["a", "b", "c"], ["road"])
            self.assertEqual(out, [("a", ("road",)), ("b", ("road",)), ("c", ("road",))])
        finally:
            b.close()

    def test_batch_size_caps_forward_size(self):
        sizes = []
        lock = threading.Lock()

        def infer(imgs, pr):
            with lock:
                sizes.append(len(imgs))
            return [x for x in imgs]

        b = GpuBatcher(infer, gpu_batch_size=2, wait_ms=0)
        try:
            self.assertEqual(b.infer([1, 2, 3, 4, 5], ["h"]), [1, 2, 3, 4, 5])
        finally:
            b.close()
        self.assertTrue(all(s <= 2 for s in sizes))      # never exceeds cap
        self.assertEqual(sum(sizes), 5)                  # all frames processed once

    def test_coalesces_across_concurrent_callers(self):
        seen_batches = []
        lock = threading.Lock()

        def infer(imgs, pr):
            with lock:
                seen_batches.append(len(imgs))
            return list(imgs)

        # wait_ms long enough for both threads to enqueue before the batch runs
        b = GpuBatcher(infer, gpu_batch_size=8, wait_ms=60)
        results = {}

        def call(name, imgs):
            results[name] = b.infer(imgs, ["h"])

        t1 = threading.Thread(target=call, args=("A", ["a1", "a2"]))
        t2 = threading.Thread(target=call, args=("B", ["b1", "b2", "b3"]))
        t1.start(); t2.start(); t1.join(); t2.join()
        b.close()
        # the two callers' frames were coalesced into ONE forward of 5
        self.assertIn(5, seen_batches)
        self.assertEqual(results["A"], ["a1", "a2"])
        self.assertEqual(results["B"], ["b1", "b2", "b3"])

    def test_groups_by_prompts(self):
        calls = []
        lock = threading.Lock()

        def infer(imgs, pr):
            with lock:
                calls.append((tuple(pr), len(imgs)))
            return list(imgs)

        b = GpuBatcher(infer, gpu_batch_size=8, wait_ms=60)
        res = {}

        def call(name, imgs, prompts):
            res[name] = b.infer(imgs, prompts)

        t1 = threading.Thread(target=call, args=("road", ["r1"], ["road"]))
        t2 = threading.Thread(target=call, args=("haz", ["h1", "h2"], ["rock", "tree"]))
        t1.start(); t2.start(); t1.join(); t2.join()
        b.close()
        # different prompt-sets never share a forward
        prompt_keys = {pr for pr, _ in calls}
        self.assertEqual(prompt_keys, {("road",), ("rock", "tree")})

    def test_error_propagates_to_caller(self):
        def boom(imgs, pr):
            raise ValueError("gpu blew up")

        b = GpuBatcher(boom, gpu_batch_size=2, wait_ms=0)
        try:
            with self.assertRaises(ValueError):
                b.infer(["x"], ["h"])
        finally:
            b.close()

    def test_empty_infer_returns_empty(self):
        b = GpuBatcher(lambda imgs, pr: list(imgs), wait_ms=0)
        try:
            self.assertEqual(b.infer([], ["h"]), [])
        finally:
            b.close()

    def test_stats_report_coalescing(self):
        b = GpuBatcher(lambda imgs, pr: list(imgs), gpu_batch_size=4, wait_ms=0)
        try:
            b.infer([1, 2, 3, 4, 5], ["h"])    # 5 imgs, bs=4 -> forwards of 4 + 1
        finally:
            b.close()
        s = b.stats()
        self.assertEqual(s["images"], 5)
        self.assertEqual(s["forwards"], 2)
        self.assertEqual(s["max_batch"], 4)
        self.assertEqual(s["batch_hist"], {1: 1, 4: 1})
        self.assertAlmostEqual(s["mean_batch"], 2.5)


if __name__ == "__main__":
    unittest.main()
