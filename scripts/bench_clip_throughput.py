"""Throughput benchmark for the clip consumer's per-frame inference.

Measures real per-frame and per-clip processing time so we can size the
12-camera gap: production = 12 clips / clip_seconds; consumer must sustain
~12 frames/sec (clip_fps=1, 20 frames/clip). Runs compile off vs on.

Usage:
    python scripts/bench_clip_throughput.py <clip.mp4> [--frames N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_extract import extract_frames
from task2_road_hazard_lib.depth import prepare_depth_estimator
from task2_road_hazard_lib.processing import process_frame
from task2_road_hazard_lib.road import RoadMaskState, parse_road_polygon
from task2_road_hazard_lib.hazards import TemporalConfirmation
from task2_road_hazard_lib.tracking import build_hazard_tracker
from task2_road_hazard_lib.runtime import build_processor, load_image


def make_args(compile_model: bool):
    argv = ["prog", "--ip-file", "ip", "--device", "cuda", "--quiet"]
    if compile_model:
        argv += ["--compile", "--compile-mode", "default"]
    old = sys.argv
    sys.argv = argv
    try:
        args = cli_parse_args()
    finally:
        sys.argv = old
    args.camera_id = None
    args.source_id = "bench"
    args.road_polygon_points = parse_road_polygon(None)
    return args


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run(clip_path: Path, n_frames: int, compile_model: bool):
    label = "compile-on" if compile_model else "compile-off"
    print(f"\n===== {label} =====", flush=True)
    args = make_args(compile_model)

    t0 = time.time()
    processor = build_processor(device="cuda", confidence_threshold=args.confidence,
                                compile_model=compile_model, compile_mode=args.compile_mode)
    depth = prepare_depth_estimator(args)
    print(f"build_processor + depth load: {time.time()-t0:.1f}s", flush=True)

    frames_dir = Path("/tmp/bench_frames")
    raw_frames = extract_frames(clip_path, frames_dir, 1.0)[:n_frames]
    print(f"extracted {len(raw_frames)} frames", flush=True)

    road_state = RoadMaskState()
    temporal = TemporalConfirmation(args.temporal_window, args.temporal_min_hits)
    tracker = build_hazard_tracker(args)

    per_frame = []
    for i, raw in enumerate(raw_frames):
        image = load_image(str(raw))
        sync()
        s = time.time()
        process_frame(
            image=image, processor=processor, args=args,
            road_state=road_state, temporal=temporal, tracker=tracker,
            cache_path=None, yolo_model=None, depth_estimator=depth,
            depth_overlay_path=None, image_path=None, source="bench",
            frame_index=i, timestamp_sec=float(i),
        )
        sync()
        dt = time.time() - s
        per_frame.append(dt)
        tag = " (warmup/road-infer)" if i == 0 else ""
        print(f"  frame {i:2d}: {dt*1000:7.1f} ms{tag}", flush=True)

    steady = per_frame[1:] or per_frame  # drop warmup
    avg = sum(steady) / len(steady)
    fps = 1.0 / avg
    print(f"[{label}] steady avg: {avg*1000:.1f} ms/frame  -> {fps:.2f} frames/sec", flush=True)
    print(f"[{label}] 20-frame clip would take ~{avg*20:.1f}s "
          f"(clip_seconds=20, per-camera budget). 12-cam needs >=12 fps.", flush=True)
    return fps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args()
    clip = Path(a.clip)
    print(f"clip: {clip}  ({clip.stat().st_size/1e6:.1f} MB)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    off = run(clip, a.frames, compile_model=False)
    on = None
    if not a.no_compile:
        on = run(clip, a.frames, compile_model=True)

    print("\n===== SUMMARY =====")
    print(f"compile-off: {off:.2f} fps")
    if on is not None:
        print(f"compile-on : {on:.2f} fps")
    print("Target: 12 cameras @ 1 clip/20s = need >=12 frames/sec sustained.")


if __name__ == "__main__":
    main()
