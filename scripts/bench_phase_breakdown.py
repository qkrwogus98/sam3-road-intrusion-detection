"""Per-phase cost breakdown for one frame: backbone (set_image) vs road-mask
vs hazard grounding vs depth. Tells us which lever actually matters.

Usage: python scripts/bench_phase_breakdown.py <clip.mp4>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_extract import extract_frames
from task2_road_hazard_lib.depth import prepare_depth_estimator
from task2_road_hazard_lib.hazards import detect_hazard_evidence
from task2_road_hazard_lib.road import RoadMaskState, parse_road_polygon, get_road_mask_for_frame
from task2_road_hazard_lib.runtime import build_processor, load_image, set_image_once
from task2_road_hazard_lib.constants import HAZARD_PROMPTS


def make_args():
    argv = ["prog", "--ip-file", "ip", "--device", "cuda", "--quiet"]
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


def timed(fn):
    sync(); s = time.time(); out = fn(); sync(); return out, (time.time() - s)


def main():
    clip = Path(sys.argv[1])
    args = make_args()
    n_prompts = sum(len(v) for v in HAZARD_PROMPTS.values())
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"hazard prompts/frame: {n_prompts}  categories: {list(HAZARD_PROMPTS)}")

    processor = build_processor(device="cuda", confidence_threshold=args.confidence)
    depth = prepare_depth_estimator(args)
    raw_frames = extract_frames(clip, Path("/tmp/bench_frames2"), 1.0)[:6]

    road_state = RoadMaskState()

    for i, raw in enumerate(raw_frames):
        image = load_image(str(raw))
        # backbone
        base_state, t_bb = timed(lambda: set_image_once(processor, image))
        # road mask (cached after first)
        (road_mask, _), t_road = timed(lambda: get_road_mask_for_frame(
            processor, image, base_state, args, road_state, None,
            frame_index=i, timestamp_sec=float(i)))
        # hazard grounding (all prompts)
        _, t_haz = timed(lambda: detect_hazard_evidence(
            processor, base_state,
            max_detections_per_category=args.max_detections_per_category,
            dedupe_iou=args.dedupe_iou))
        # depth (forced, to measure cost)
        _, t_depth = timed(lambda: depth.infer(image))
        depth.release()

        if i == 0:
            print(f"frame {i} (warmup): bb={t_bb*1000:.0f} road={t_road*1000:.0f} "
                  f"haz={t_haz*1000:.0f} depth={t_depth*1000:.0f} ms")
            continue
        print(f"frame {i}: backbone={t_bb*1000:6.1f}  road={t_road*1000:6.1f}  "
              f"hazard={t_haz*1000:6.1f}  depth={t_depth*1000:6.1f} ms  "
              f"(per-prompt grounding ~{t_haz/ max(n_prompts,1)*1000:.1f}ms)")


if __name__ == "__main__":
    main()
