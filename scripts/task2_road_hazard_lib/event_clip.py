# scripts/task2_road_hazard_lib/event_clip.py
"""Per-camera EVENT recorder: on each hazard, save one folder per event holding the
detection still + a short ORIGINAL-footage clip around the event.

Replaces the old overlay HighlightBuffer (videos/). For every hazard burst it writes
``events/<event_ts>/``:
  * ``<event_ts>.jpg`` -- the detection overlay still at the event moment.
  * ``<event_ts>.mp4`` -- ORIGINAL (un-annotated) footage, 1 fps, ±``window`` seconds
    around the event (so 10 s before + 10 s after = a 20-frame, 20 s clip), gathered
    straight from the raw tmp/ clips.

Because the "after" footage is in the future at detection time, an event stays
``pending`` until tmp/ holds clips reaching ``event_ts + post_sec`` (checked via
``flush_ready`` as later clips are consumed) or ``close`` flushes it at shutdown.
This depends on tmp/ retention covering the window (e.g. a 60 s capturer buffer
easily covers ±10 s).
"""
from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

from .clip_paths import clip_filename, clip_stem


def _event_stem(ts: float) -> str:
    """Event id ``YYYYMMDD_HHMMSS_mmm`` (the capture-time clip stem, suffix dropped)."""
    return clip_stem(clip_filename(datetime.fromtimestamp(ts)))


def gather_event_frames(
    tmp_dir, center_ts: float, pre_sec: float, post_sec: float, fps: float
) -> List[Tuple[str, np.ndarray, float]]:
    """Collect ORIGINAL frames at ``fps`` over ``[center-pre, center+post)`` from the
    raw clips in ``tmp_dir``.

    For each target time (``fps`` points per second) the covering clip is opened and the
    nearest frame read. Best-effort: target times with no clip on disk are skipped (so a
    pruned/late span just yields fewer frames). Returns ``(name, bgr, abs_ts)`` in time
    order. ``abs_ts`` is the frame's real capture time.
    """
    from .clip_consumer import parse_clip_dt  # lazy: avoid import cycle

    tmp_dir = Path(tmp_dir)
    if fps <= 0:
        fps = 1.0  # guard: caller may pass 0; never divide by zero below
    count = max(1, int(round((pre_sec + post_sec) * fps)))
    targets = [center_ts - pre_sec + k / fps for k in range(count)]

    clips: List[Tuple[float, Path]] = []
    for p in sorted(tmp_dir.glob("*.mp4")):
        try:
            clips.append((parse_clip_dt(p.stem).timestamp(), p))
        except (ValueError, OSError):
            continue

    found: dict = {}  # target index -> (bgr, abs_ts)
    for start, p in clips:
        pending = [i for i, t in enumerate(targets) if i not in found and t >= start]
        if not pending:
            continue
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            continue
        try:
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if src_fps <= 0 or n <= 0:
                continue
            end = start + n / src_fps
            for i in pending:
                t = targets[i]
                if t >= end:
                    continue  # this target falls in a later clip
                fi = max(0, min(n - 1, int(round((t - start) * src_fps))))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if ok and frame is not None:
                    found[i] = (frame, t)
        finally:
            cap.release()

    out: List[Tuple[str, np.ndarray, float]] = []
    for k, i in enumerate(sorted(found)):
        frame, t = found[i]
        out.append((f"frame_{k:02d}", frame, t))
    return out


@dataclass
class EventRecorder:
    """Cut one ``events/<event_ts>/`` folder per hazard burst (still + ±window clip).

    ``add_frame`` is called once per RENDERED hazard frame (clean frames are not fed).
    A hazard whose timestamp is past the open window starts a new event; sustained
    hazards inside the window EXTEND it (one event per burst, no re-spawn). A new event
    only opens after a gap longer than ``post_sec``. The detection still is written
    IMMEDIATELY when an event opens (it needs no future footage and so survives a hard
    kill); only the ±window clip waits. ``flush_ready`` assembles clips whose post-window
    footage has landed on disk; ``close`` flushes the rest. ``events/`` is bounded to the
    newest ``retention`` event folders (0 = unbounded).
    """
    out_dir: Path                 # <camera>/<ns>/events/
    tmp_dir: Path                 # <camera>/tmp/  (raw footage source)
    pre_sec: float = 10.0
    post_sec: float = 10.0
    fps: float = 1.0
    retention: int = 0            # keep newest N event folders (0 = no pruning)
    assemble: Callable[[List[Any], Any, float], Optional[Path]] = None  # type: ignore[assignment]
    _pending: List[float] = field(default_factory=list)  # event_ts awaiting their clip
    _window_end: float = float("-inf")
    flushed: List[Path] = field(default_factory=list)
    # Guards _pending/_window_end: per-camera processing is serial, but at shutdown the
    # main thread runs close() while a worker may still be in add_frame/flush_ready.
    _lock: Any = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.tmp_dir = Path(self.tmp_dir)
        if self.fps <= 0:
            self.fps = 1.0  # fixed event-clip rate; guard against a 0/negative knob
        if self.assemble is None:
            from .clip_consumer import assemble_clip_video  # lazy: avoid import cycle
            self.assemble = assemble_clip_video

    def add_frame(self, timestamp_sec: float, overlay_bgr: Any, is_hazard: bool) -> None:
        if not is_hazard:
            return  # only hazard frames open events; clean frames are irrelevant here
        with self._lock:
            if timestamp_sec > self._window_end:  # gap since last hazard -> a new event
                self._pending.append(timestamp_sec)
                self._window_end = timestamp_sec + self.post_sec
                new_event = True
            else:  # sustained hazard inside the window -> extend it (same event, no re-spawn)
                self._window_end = max(self._window_end, timestamp_sec + self.post_sec)
                new_event = False
        if new_event:
            # Write the still NOW (outside the lock): no future footage needed, and it
            # survives a hard kill before the clip's post-window lands on disk.
            self._write_still(timestamp_sec, overlay_bgr)

    def flush_ready(self) -> None:
        """Finalize every pending event whose post-window footage is now ON DISK -- the
        newest tmp/ clip has reached ``event_ts + post_sec``. Keyed on what tmp/ actually
        holds (NOT the consume cursor), so events finalize even while the camera is idle
        or the consumer lags behind the capturer. Thread-safe vs add_frame at shutdown."""
        if not self._pending:
            return
        newest = self._newest_clip_ts()
        if newest is None:
            return
        with self._lock:
            ready = [ts for ts in self._pending if ts + self.post_sec <= newest]
            self._pending = [ts for ts in self._pending if ts + self.post_sec > newest]
            if not self._pending:
                # No event left open -> drop the burst window too. Otherwise a later
                # hazard landing inside this now-finalized window is mis-read as "same
                # event" (add_frame's else-branch), so it opens NO event and writes NO
                # still -- a silent loss. Capturer-ahead consume mode finalizes events
                # in the same step they open, so this is the common path, not an edge
                # case: a hazard sustained past one window would otherwise never re-fire.
                self._window_end = float("-inf")
        for event_ts in ready:  # I/O outside the lock
            self._write_event(event_ts)
        if ready:
            self._prune()

    def close(self) -> None:
        """Flush all still-pending events (best-effort; the post side may be short)."""
        with self._lock:
            pending, self._pending = self._pending, []
            self._window_end = float("-inf")  # no event left open -> drop the burst window
        for event_ts in pending:  # I/O outside the lock
            self._write_event(event_ts)
        if pending:
            self._prune()

    def _newest_clip_ts(self) -> Optional[float]:
        """Capture time of the newest clip currently in tmp/ (None if none/unparseable)."""
        from .clip_consumer import parse_clip_dt  # lazy: avoid import cycle
        newest: Optional[float] = None
        for p in self.tmp_dir.glob("*.mp4"):
            try:
                t = parse_clip_dt(p.stem).timestamp()
            except (ValueError, OSError):
                continue
            if newest is None or t > newest:
                newest = t
        return newest

    def _write_still(self, event_ts: float, overlay_bgr: Any) -> None:
        """Write the detection still for a newly opened event (needs no future footage)."""
        stem = _event_stem(event_ts)
        folder = self.out_dir / stem
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / f"{stem}.jpg"), overlay_bgr)

    def _write_event(self, event_ts: float) -> None:
        """Assemble the ±window original-footage clip for an event (still already on disk)."""
        stem = _event_stem(event_ts)
        folder = self.out_dir / stem
        folder.mkdir(parents=True, exist_ok=True)  # defensive: the still should exist already
        frames = gather_event_frames(self.tmp_dir, event_ts, self.pre_sec,
                                     self.post_sec, self.fps)
        if frames:
            self.assemble([f for _, f, _ in frames], folder / f"{stem}.mp4", self.fps)
        else:
            # tmp/ footage for the window was unavailable (pruned/late) -> still-only.
            print(f"[EVENT] {stem}: no tmp/ footage in window; saved detection still only",
                  flush=True)
        # Record the event (still at minimum) so it is visible in the summary even when
        # the clip could not be assembled.
        self.flushed.append(folder)

    def _prune(self) -> None:
        """Bound events/ growth: keep the newest ``retention`` event folders (folder
        names are capture-time, so they sort chronologically) and remove older ones
        whole. ``retention <= 0`` disables pruning."""
        if self.retention <= 0:
            return
        folders = sorted(p for p in self.out_dir.iterdir() if p.is_dir())
        for old in folders[: -self.retention]:
            shutil.rmtree(old, ignore_errors=True)
