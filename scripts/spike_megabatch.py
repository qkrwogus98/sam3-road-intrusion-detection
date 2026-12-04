"""SPIKE 2: does batching FRAMES x PROMPTS in one grounding forward amortize
further than per-frame prompt batching? Consumer processes whole clips, so
batching B frames is natural. Measures effective fps at batch sizes B=1,2,4,8.

For B frames x P prompts: set_image_batch(B) for backbone, then ONE
forward_grounding with img_ids = [f]*P for f in range(B) (each frame's image
feats paired with all P texts), text_ids = [0..P-1] tiled across frames.

Usage: python scripts/spike_megabatch.py <clip.mp4>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from sam3.model.data_misc import FindStage
from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_extract import extract_frames
from task2_road_hazard_lib.runtime import (
    build_processor, load_image, processor_amp_context,
)
from task2_road_hazard_lib.constants import HAZARD_PROMPTS


def make_args():
    argv = ["prog", "--ip-file", "ip", "--device", "cuda", "--quiet"]
    old = sys.argv
    sys.argv = argv
    try:
        return cli_parse_args()
    finally:
        sys.argv = old


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    clip = Path(sys.argv[1])
    args = make_args()
    device = "cuda"
    prompts = [p for v in HAZARD_PROMPTS.values() for p in v]
    P = len(prompts)
    processor = build_processor(device=device, confidence_threshold=args.confidence)
    model = processor.model

    frames = extract_frames(clip, Path("/tmp/spike_mb"), 1.0)
    images = [load_image(str(f)) for f in frames[:8]]
    print(f"GPU: {torch.cuda.get_device_name(0)}  P={P} prompts  frames avail={len(images)}")

    # Pre-encode text once (shared across frames); reused each run.
    with torch.inference_mode(), processor_amp_context(processor):
        text_outputs = model.backbone.forward_text(prompts, device=device)

    def run(B):
        imgs = images[:B]
        with torch.inference_mode(), processor_amp_context(processor):
            state = processor.set_image_batch(imgs)  # backbone for B frames
            bo = dict(state["backbone_out"])
            bo.update(text_outputs)
            # img_ids: frame f repeated P times; text_ids: 0..P-1 tiled per frame
            img_ids = torch.arange(B, device=device).repeat_interleave(P)
            text_ids = torch.arange(P, device=device).repeat(B)
            find = FindStage(
                img_ids=img_ids.long(), text_ids=text_ids.long(),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            geo = model._get_dummy_prompt(num_prompts=B * P)
            out = model.forward_grounding(backbone_out=bo, find_input=find,
                                          geometric_prompt=geo, find_target=None)
        return out

    print(f"\n{'B frames':>9s} {'total ms':>9s} {'ms/frame':>9s} {'fps':>7s} {'note':>6s}")
    for B in (1, 2, 4, 8):
        if B > len(images):
            break
        try:
            run(B)  # warm
            sync(); s = time.time()
            run(B)
            sync(); dt = time.time() - s
            per_frame = dt / B
            print(f"{B:9d} {dt*1000:9.1f} {per_frame*1000:9.1f} {1/per_frame:7.2f}")
        except RuntimeError as e:
            print(f"{B:9d}   FAILED: {str(e)[:60]}")
            break

    print("\nNote: this is grounding-only (backbone in set_image_batch). "
          "Add ~56ms/frame backbone amortized separately if not batched.")
    print("Target: 12 cameras x clip_fps -> need >=12 fps (at clip_fps=1).")


if __name__ == "__main__":
    main()
