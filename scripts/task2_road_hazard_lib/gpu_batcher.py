# scripts/task2_road_hazard_lib/gpu_batcher.py
"""Central dynamic-batching GPU grounder for the multi-camera consume pipeline.

N camera worker threads each call :meth:`GpuBatcher.infer(images, prompts)` (a
blocking call). A single batcher thread coalesces concurrent requests, groups them
by their ``prompts`` (only same-prompt frames can share one ``infer_image_batch``),
runs the GPU forward in chunks of at most ``gpu_batch_size`` images, then returns
each caller's slice. This pools frames *across cameras* to fill the GPU better than
per-clip micro-batches, while the GPU itself is fed a bounded chunk so VRAM stays
flat (gathering 12 cameras does NOT mean a batch of 12).

The single batcher thread is the only one calling the GPU forward, so grounding is
inherently serialized; a shared ``gpu_lock`` lets depth (run from the worker threads
in finalize) serialize against it on the one GPU.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


@dataclass
class _Req:
    images: list
    prompts: Tuple
    results: list
    remaining: int
    event: threading.Event
    enqueued: float = 0.0
    error: Optional[BaseException] = None


class GpuBatcher:
    """Coalesce per-camera grounding requests into bounded cross-camera GPU batches.

    ``infer_fn(images, prompts) -> [per-image result]`` is the raw GPU forward (e.g.
    ``infer_image_batch`` bound to the processor). ``gpu_batch_size`` caps images per
    forward (VRAM bound); ``wait_ms`` is how long to keep collecting more requests
    after the first arrives (latency vs batch-fill trade). ``gpu_lock`` is the shared
    one-GPU lock so depth can serialize against grounding.
    """

    def __init__(self, infer_fn: Callable[[list, list], list], *,
                 gpu_batch_size: int = 4, wait_ms: float = 30.0, gpu_lock=None):
        self._infer = infer_fn
        self._bs = max(1, int(gpu_batch_size))
        self._wait = max(0.0, float(wait_ms) / 1000.0)
        self.gpu_lock = gpu_lock or threading.Lock()
        self._q: List[_Req] = []
        self._cv = threading.Condition()
        self._stop = threading.Event()
        # observability: prove cross-camera batching actually coalesces
        self._stats_lock = threading.Lock()
        self._n_forwards = 0
        self._n_images = 0
        self._max_batch = 0
        self._fwd_time_s = 0.0           # pure GPU forward time (lock-wait excluded)
        self._queue_wait_s = 0.0         # enqueue -> forward-start, summed per request
        self._n_reqs = 0
        self._failed_forwards = 0
        self._batch_hist: dict = {}      # batch size -> count
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gpu-batcher")
        self._thread.start()

    def stats(self) -> dict:
        """Aggregate GPU-forward stats: forwards, images, mean/max batch size, time.
        mean_batch > 1 is the proof that frames coalesced across cameras."""
        with self._stats_lock:
            n = self._n_forwards
            nr = self._n_reqs
            return {
                "forwards": n,
                "images": self._n_images,
                "mean_batch": (self._n_images / n) if n else 0.0,
                "max_batch": self._max_batch,
                "fwd_total_s": self._fwd_time_s,
                "fwd_mean_ms": (1000.0 * self._fwd_time_s / n) if n else 0.0,
                "queue_wait_mean_ms": (1000.0 * self._queue_wait_s / nr) if nr else 0.0,
                "failed_forwards": self._failed_forwards,
                "batch_hist": dict(sorted(self._batch_hist.items())),
            }

    # -- producer side (camera worker threads) --------------------------------
    def infer(self, images, prompts) -> list:
        """Submit a frame batch and block until its grounding results are ready."""
        images = list(images)
        if not images:
            return []
        if self._stop.is_set():
            raise RuntimeError("GpuBatcher stopped")
        req = _Req(images=images, prompts=tuple(prompts),
                   results=[None] * len(images), remaining=len(images),
                   event=threading.Event(), enqueued=time.perf_counter())
        with self._cv:
            self._q.append(req)
            self._cv.notify()
        # Wait with a timeout so a caller blocked here at shutdown notices close()
        # (which sets _stop and drains the queue) instead of hanging forever -- even
        # if the request was enqueued in the tiny window after the loop's final drain.
        while not req.event.wait(timeout=0.5):
            if self._stop.is_set():
                raise RuntimeError("GpuBatcher stopped before request completed")
        if req.error is not None:
            raise req.error
        return req.results

    # -- consumer side (single batcher thread) --------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                while not self._q and not self._stop.is_set():
                    self._cv.wait(timeout=0.5)
                if self._stop.is_set():
                    break
            # brief coalescing window so peers' concurrent requests join this batch
            if self._wait:
                time.sleep(self._wait)
            with self._cv:
                reqs, self._q = self._q, []
            if reqs:
                self._run(reqs)
        # drain anything still queued at shutdown so callers don't hang forever
        with self._cv:
            reqs, self._q = self._q, []
        for r in reqs:
            r.error = r.error or RuntimeError("GpuBatcher stopped")
            r.event.set()

    def _run(self, reqs: List[_Req]) -> None:
        groups: dict = {}
        for r in reqs:
            groups.setdefault(r.prompts, []).append(r)
        for prompts, rs in groups.items():
            # one-time queue-wait accounting per request (enqueue -> group processed)
            gstart = time.perf_counter()
            with self._stats_lock:
                self._n_reqs += len(rs)
                self._queue_wait_s += sum(max(0.0, gstart - r.enqueued) for r in rs)
            # flatten to (req, local_index, image) so one group's frames pack chunks
            items = [(r, i, img) for r in rs for i, img in enumerate(r.images)]
            try:
                for start in range(0, len(items), self._bs):
                    chunk = items[start:start + self._bs]
                    imgs = [img for _, _, img in chunk]
                    with self.gpu_lock:
                        t0 = time.perf_counter()        # time the FORWARD only, not lock-wait
                        out = self._infer(imgs, list(prompts))
                        dt = time.perf_counter() - t0
                    if len(out) != len(imgs):           # else remaining never hits 0 -> hang
                        raise RuntimeError(
                            f"infer returned {len(out)} results for {len(imgs)} images")
                    with self._stats_lock:
                        self._n_forwards += 1
                        self._n_images += len(imgs)
                        self._max_batch = max(self._max_batch, len(imgs))
                        self._fwd_time_s += dt
                        self._batch_hist[len(imgs)] = self._batch_hist.get(len(imgs), 0) + 1
                    for (r, i, _img), res in zip(chunk, out):
                        r.results[i] = res
                        r.remaining -= 1
            except BaseException as exc:  # noqa: BLE001 - propagate to every caller
                with self._stats_lock:
                    self._failed_forwards += 1
                for r in rs:
                    r.error = exc
            for r in rs:
                if r.error is not None or r.remaining == 0:
                    r.event.set()

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=2.0)
