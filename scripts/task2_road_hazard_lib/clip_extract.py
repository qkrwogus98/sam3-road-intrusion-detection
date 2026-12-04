# scripts/task2_road_hazard_lib/clip_extract.py
"""Decode a clip into sampled frames in memory (~1 fps default).

Frames are returned in-memory rather than written to a frames/ folder: the
consumer reads each frame once, so a disk round-trip (write JPG then read it
back) was pure overhead and added disk churn across many concurrent cameras.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def _sample_step(src_fps: float, target_fps: float) -> int:
    if src_fps <= 0 or target_fps <= 0:
        return 1
    return max(1, int(round(src_fps / target_fps)))


def decode_frames_strided(
    clip_path, clip_start_ts: float, phase: int, clip_fps: float
) -> Tuple[List[Tuple[str, np.ndarray, float]], int]:
    """Sample every ``step`` frames across a CONTINUOUS frame stream spanning clips.

    ``step = round(src_fps / clip_fps)`` -- derived from the SOURCE clip's own fps
    (``CAP_PROP_FPS``), NOT wall-clock seconds -- so e.g. src 15 fps + ``clip_fps``
    0.2 gives step 75 (~one frame per 5 s of video). ``phase`` (the running frame
    count modulo ``step``, carried from the previous clip) continues the stride across
    clip boundaries, so consecutive short sub-step clips are sampled EVENLY by frame
    count instead of every clip's first frame (a clip with no sample point returns
    ``[]``). Works for any ``clip_fps`` with no fixed clip-count assumption. The even
    stride holds across CONTIGUOUSLY processed clips; a clip the caller gives up on, or a
    gap in the source, leaves a phase discontinuity (the caller advances ``phase`` only
    for clips it actually processes).

    Returns ``((name, frame_bgr, abs_ts) list, new_phase)``. ``abs_ts`` =
    ``clip_start_ts + frame_idx / src_fps`` is the frame's capture time (used by the
    tracker/event log), not the sampling key. ``clip_fps <= 0`` -> every frame.

    Per-camera processing is serial (one worker thread per camera), so ``phase`` is
    single-writer and races are not possible.
    """
    clip_path = Path(clip_path)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [], phase
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = _sample_step(src_fps, clip_fps)
        if n <= 0:  # frame-count metadata unreadable -> robust read-through
            return _strided_readthrough(cap, clip_start_ts, phase, step, src_fps)
        phase %= step
        out: List[Tuple[str, np.ndarray, float]] = []
        sample_idx = 0
        i = (step - phase) % step  # first local index landing on the carried stride
        while i < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok and frame is not None:
                ts = clip_start_ts + (i / src_fps if src_fps > 0 else float(i))
                out.append((f"frame_{sample_idx:02d}", frame, ts))
                sample_idx += 1
            i += step
        return out, (phase + n) % step
    finally:
        cap.release()


def _strided_readthrough(cap, clip_start_ts: float, phase: int, step: int,
                         src_fps: float) -> Tuple[List[Tuple[str, np.ndarray, float]], int]:
    """Fallback when frame-count metadata is unreadable: read every frame in order and
    take every ``step``-th across the carried ``phase``."""
    phase %= step
    out: List[Tuple[str, np.ndarray, float]] = []
    sample_idx = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (phase + idx) % step == 0:
            ts = clip_start_ts + (idx / src_fps if src_fps > 0 else float(idx))
            out.append((f"frame_{sample_idx:02d}", frame, ts))
            sample_idx += 1
        idx += 1
    return out, (phase + idx) % step


def decode_frames(clip_path, target_fps: float = 1.0) -> List[Tuple[str, np.ndarray]]:
    """Decode `clip_path` and return sampled frames at ~`target_fps`.

    Returns ``(name, frame_bgr)`` pairs in capture order, where ``name`` is
    ``frame_00``, ``frame_01``, ... (used to name depth PNGs and video labels).
    An unreadable/empty clip yields an empty list. No files are written.
    """
    clip_path = Path(clip_path)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = _sample_step(src_fps, target_fps)

    frames: List[Tuple[str, np.ndarray]] = []
    frame_idx = 0
    sample_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step == 0:
                frames.append((f"frame_{sample_idx:02d}", frame))
                sample_idx += 1
            frame_idx += 1
    finally:
        cap.release()
    return frames


def extract_frames(clip_path, out_dir, target_fps: float = 1.0,
                   image_ext: str = ".jpg") -> List[Path]:
    """Decode `clip_path` to disk JPGs at ~`target_fps`; return saved paths.

    Retained for benchmarking/diagnostics. The live consumer uses
    :func:`decode_frames` (in-memory) so no frames/ folder is written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for name, frame in decode_frames(clip_path, target_fps):
        out_path = out_dir / f"{name}{image_ext}"
        cv2.imwrite(str(out_path), frame)
        saved.append(out_path)
    return saved
