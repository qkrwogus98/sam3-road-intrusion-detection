"""End-to-end process_clip throughput: includes frame extraction, GPU inference,
overlay render, PNG save, and video encode -- the REAL consumer cost per clip,
not just process_frame. Determines the safe clip_fps for zero-backlog coverage.

Usage: python scripts/bench_process_clip.py <clip.mp4> [--clip-fps 1.0]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_consumer import process_clip, _make_frame_processor
from task2_road_hazard_lib.clip_paths import camera_paths
from task2_road_hazard_lib.depth import prepare_depth_estimator
from task2_road_hazard_lib.road import RoadMaskState, parse_road_polygon
from task2_road_hazard_lib.hazards import TemporalConfirmation
from task2_road_hazard_lib.tracking import build_hazard_tracker
from task2_road_hazard_lib.runtime import build_processor


def make_args(clip_fps):
    argv = ["prog", "--ip-file", "ip", "--device", "cuda", "--quiet",
            "--clip-fps", str(clip_fps)]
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


def main():
    clip = Path(sys.argv[1])
    clip_fps = 1.0
    if "--clip-fps" in sys.argv:
        clip_fps = float(sys.argv[sys.argv.index("--clip-fps") + 1])
    args = make_args(clip_fps)

    processor = build_processor(device="cuda", confidence_threshold=args.confidence)
    depth = prepare_depth_estimator(args)

    out_root = Path("/tmp/bench_clip_out")
    paths = camera_paths(out_root, "benchcam")
    paths.mkdirs()
    state = {"road_state": RoadMaskState(),
             "temporal": TemporalConfirmation(args.temporal_window, args.temporal_min_hits),
             "tracker": build_hazard_tracker(args),
             "cache_path": paths.road_masks / "benchcam.npz"}
    fp = _make_frame_processor(processor, args, state, depth, None, "benchcam")

    # warm (one clip pass, not timed)
    process_clip(clip, paths, target_fps=clip_fps, frames_retention=500,
                 frame_processor=fp, video_fps=clip_fps)

    n = 3
    s = time.time()
    total_frames = 0
    for _ in range(n):
        summary = process_clip(clip, paths, target_fps=clip_fps, frames_retention=500,
                               frame_processor=fp, video_fps=clip_fps)
        total_frames += summary["frames"]
    dt = time.time() - s

    per_clip = dt / n
    fps = total_frames / dt
    print(f"\nclip_fps={clip_fps}  frames/clip={total_frames//n}")
    print(f"process_clip end-to-end: {per_clip:.2f}s/clip  -> {fps:.2f} frames/sec (incl IO)")
    print(f"12-cam zero-backlog needs clip_fps <= capacity/12 = {fps/12:.3f}")


if __name__ == "__main__":
    main()
