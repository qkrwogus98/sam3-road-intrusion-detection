"""Decompose process_clip into phases so we see where the non-GPU time goes:
extract (decode whole clip) | load PNG | GPU infer | render overlay | save PNG |
to-bgr | video encode. Tells us how much CPU IO can overlap with GPU.

Usage: python scripts/bench_clip_phases.py <clip.mp4> [--clip-fps 1.0]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_consumer import (
    _make_frame_processor, assemble_clip_video, parse_clip_dt,
)
from task2_road_hazard_lib.clip_paths import camera_paths, clip_stem
from task2_road_hazard_lib.clip_extract import extract_frames
from task2_road_hazard_lib.depth import prepare_depth_estimator
from task2_road_hazard_lib.road import RoadMaskState, parse_road_polygon
from task2_road_hazard_lib.hazards import TemporalConfirmation
from task2_road_hazard_lib.tracking import build_hazard_tracker
from task2_road_hazard_lib.runtime import build_processor, load_image, image_to_bgr
from task2_road_hazard_lib.visualization import render_overlay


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
    clip_fps = float(sys.argv[sys.argv.index("--clip-fps") + 1]) if "--clip-fps" in sys.argv else 1.0
    args = make_args(clip_fps)
    processor = build_processor(device="cuda", confidence_threshold=args.confidence)
    depth = prepare_depth_estimator(args)
    paths = camera_paths(Path("/tmp/bench_phases_out"), "benchcam")
    paths.mkdirs()
    state = {"road_state": RoadMaskState(),
             "temporal": TemporalConfirmation(args.temporal_window, args.temporal_min_hits),
             "tracker": build_hazard_tracker(args),
             "cache_path": paths.road_masks / "benchcam.npz"}
    fp = _make_frame_processor(processor, args, state, depth, None, "benchcam")

    stem = clip_stem(clip)
    clip_epoch = parse_clip_dt(stem).timestamp()

    acc = {k: 0.0 for k in ("extract", "load", "infer", "render", "save", "bgr", "encode")}

    # warm
    extract_frames(clip, paths.frames / stem, clip_fps)

    s = time.time(); raw_frames = extract_frames(clip, paths.frames / stem, clip_fps); acc["extract"] += time.time() - s

    overlay_bgr = []
    for i, raw in enumerate(raw_frames):
        s = time.time(); image = load_image(str(raw)); acc["load"] += time.time() - s
        depth_path = paths.depth / stem / f"{raw.stem}.png"
        s = time.time()
        _, road_mask, hazard_results = fp(image=image, frame_index=i,
                                          timestamp_sec=clip_epoch + i, depth_overlay_path=depth_path)
        acc["infer"] += time.time() - s
        s = time.time(); overlay = render_overlay(image, road_mask, hazard_results, f"{stem} {raw.stem}"); acc["render"] += time.time() - s
        det_path = paths.detected / stem / f"{raw.stem}.png"
        det_path.parent.mkdir(parents=True, exist_ok=True)
        s = time.time(); overlay.save(det_path); acc["save"] += time.time() - s
        s = time.time(); overlay_bgr.append(image_to_bgr(overlay)); acc["bgr"] += time.time() - s

    s = time.time(); assemble_clip_video(overlay_bgr, paths.videos / f"{stem}.mp4", clip_fps); acc["encode"] += time.time() - s

    n = len(raw_frames)
    total = sum(acc.values())
    print(f"\nclip_fps={clip_fps}  frames={n}  res={image.size}")
    print(f"{'phase':10s} {'total ms':>9s} {'per-frame ms':>13s} {'%':>6s}")
    for k in ("extract", "load", "infer", "render", "save", "bgr", "encode"):
        print(f"{k:10s} {acc[k]*1000:9.1f} {acc[k]/n*1000:13.1f} {acc[k]/total*100:6.1f}")
    print(f"{'TOTAL':10s} {total*1000:9.1f} {total/n*1000:13.1f}")
    gpu = acc["infer"]; nongpu = total - gpu
    print(f"\nGPU(infer)={gpu/total*100:.0f}%  non-GPU(overlappable)={nongpu/total*100:.0f}%")
    print(f"if non-GPU fully overlapped -> bound by max(GPU, nonGPU) "
          f"= {max(gpu, nongpu)/n*1000:.0f}ms/frame -> {n/max(gpu,nongpu):.2f} fps")


if __name__ == "__main__":
    main()
