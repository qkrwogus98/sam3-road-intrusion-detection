"""SPIKE: can all hazard prompts run in ONE batched grounding forward,
producing the SAME per-prompt detections as the serial path -- and faster?

Serial   = current code: per prompt -> set_text_prompt -> _forward_grounding.
Batched  = forward_text([p1..pP]) once; one forward_grounding with
           img_ids=[0]*P (image feats replicated), text_ids=[0..P-1];
           then demux per prompt with the SAME threshold math.

Verifies correctness (box L1, score diff, mask IoU per prompt) and times both.

Usage: python scripts/spike_grounding_batch.py <clip.mp4>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from sam3.model.data_misc import FindStage
from sam3.model import box_ops
from sam3.model.data_misc import interpolate

from task2_road_hazard_lib.cli import parse_args as cli_parse_args
from task2_road_hazard_lib.clip_extract import extract_frames
from task2_road_hazard_lib.road import parse_road_polygon
from task2_road_hazard_lib.runtime import (
    build_processor, load_image, set_image_once, processor_amp_context,
)
from task2_road_hazard_lib.constants import HAZARD_PROMPTS


def make_args():
    argv = ["prog", "--ip-file", "ip", "--device", "cuda", "--quiet"]
    old = sys.argv
    sys.argv = argv
    try:
        args = cli_parse_args()
    finally:
        sys.argv = old
    return args


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def postprocess_one(out_logits, out_bbox, out_masks, presence, thr, img_h, img_w, device):
    """Replicates Sam3Processor._forward_grounding for a single batch element.
    Shapes: out_logits [Q,1], out_bbox [Q,4], out_masks [Q,h,w], presence scalar/[1]."""
    out_probs = out_logits.sigmoid()
    presence_score = presence.sigmoid().reshape(1, 1)
    out_probs = (out_probs * presence_score).squeeze(-1)  # [Q]
    keep = out_probs > thr
    probs = out_probs[keep]
    masks = out_masks[keep]
    bbox = out_bbox[keep]
    boxes = box_ops.box_cxcywh_to_xyxy(bbox)
    scale = torch.tensor([img_w, img_h, img_w, img_h], device=device)
    boxes = boxes * scale[None, :]
    masks = interpolate(masks.unsqueeze(1), (img_h, img_w),
                        mode="bilinear", align_corners=False).sigmoid()
    masks = (masks > 0.5)[:, 0]
    return probs.detach().float().cpu().numpy(), boxes.detach().float().cpu().numpy(), masks.detach().cpu().numpy()


def extract_serial(state, thr):
    """Pull the SAME quantities the serial _forward_grounding produced into the state."""
    masks = state["masks"]
    boxes = state["boxes"]
    scores = state["scores"]
    if masks is None or masks.numel() == 0:
        return np.empty((0,)), np.empty((0, 4)), np.empty((0, 0, 0), dtype=bool)
    m = masks.detach().cpu().numpy()
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    return (scores.detach().float().cpu().numpy().reshape(-1),
            boxes.detach().float().cpu().numpy(), m.astype(bool))


def mask_iou(a, b):
    if a.size == 0 or b.size == 0:
        return float("nan")
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union else 1.0


def main():
    clip = Path(sys.argv[1])
    args = make_args()
    # force detections for a meaningful correctness check: low thr + always-present prompts
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    device = "cuda"

    prompts = [p for v in HAZARD_PROMPTS.values() for p in v]
    prompts += ["road", "tree", "car", "building", "person", "sky"]
    P = len(prompts)
    print(f"GPU: {torch.cuda.get_device_name(0)}  prompts P={P}  thr={thr}")

    processor = build_processor(device=device, confidence_threshold=thr)
    model = processor.model
    raw = extract_frames(clip, Path("/tmp/spike_frames"), 1.0)[:3]
    image = load_image(str(raw[1]))  # a steady (non-warmup) frame

    # ---- SERIAL ---- (grounding runs under autocast like infer_prompt_from_state)
    serial = []
    base = set_image_once(processor, image)
    with torch.inference_mode(), processor_amp_context(processor):
        _ = processor.set_text_prompt(prompt=prompts[0], state=base.copy())  # warm
    sync(); s = time.time()
    with torch.inference_mode(), processor_amp_context(processor):
        for p in prompts:
            st = processor.set_text_prompt(prompt=p, state=base.copy())
            serial.append(extract_serial(st, thr))
    sync(); t_serial = time.time() - s

    # ---- BATCHED ----
    base2 = set_image_once(processor, image)
    img_h = base2["original_height"]; img_w = base2["original_width"]

    def run_batched(state):
        text_outputs = model.backbone.forward_text(prompts, device=device)
        bo = dict(state["backbone_out"])
        bo.update(text_outputs)
        find = FindStage(
            img_ids=torch.zeros(P, device=device, dtype=torch.long),
            text_ids=torch.arange(P, device=device, dtype=torch.long),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        geo = model._get_dummy_prompt(num_prompts=P)
        with torch.inference_mode(), processor_amp_context(processor):
            out = model.forward_grounding(backbone_out=bo, find_input=find,
                                          geometric_prompt=geo, find_target=None)
        return out

    # warm
    _ = run_batched(base2)
    sync(); s = time.time()
    out = run_batched(base2)
    pl = out["pred_logits"]; pb = out["pred_boxes"]; pm = out["pred_masks"]
    pres = out["presence_logit_dec"]
    batched = []
    for b in range(P):
        batched.append(postprocess_one(pl[b], pb[b], pm[b], pres[b], thr, img_h, img_w, device))
    sync(); t_batched = time.time() - s

    # ---- COMPARE ----
    print(f"\nserial  : {t_serial*1000:.1f} ms  ({t_serial/P*1000:.1f} ms/prompt)")
    print(f"batched : {t_batched*1000:.1f} ms  ({t_batched/P*1000:.1f} ms/prompt)")
    print(f"speedup : {t_serial/t_batched:.2f}x\n")

    print(f"{'prompt':22s} {'serial#':>7s} {'batch#':>7s} {'score_d':>8s} {'box_d':>8s} {'maskIoU':>8s}")
    all_ok = True
    for i, p in enumerate(prompts):
        ss, sb, sm = serial[i]
        bs_, bb, bm = batched[i]
        n_s, n_b = len(ss), len(bs_)
        score_d = box_d = iou = float("nan")
        if n_s == n_b and n_s > 0:
            order_s = np.argsort(-ss); order_b = np.argsort(-bs_)
            score_d = float(np.max(np.abs(ss[order_s] - bs_[order_b])))
            box_d = float(np.max(np.abs(sb[order_s] - bb[order_b])))
            iou = float(np.mean([mask_iou(sm[order_s][k], bm[order_b][k]) for k in range(n_s)]))
        ok = (n_s == n_b) and (np.isnan(score_d) or (score_d < 0.05 and (np.isnan(iou) or iou > 0.95)))
        all_ok = all_ok and ok
        print(f"{p:22s} {n_s:7d} {n_b:7d} {score_d:8.4f} {box_d:8.2f} {iou:8.4f} {'' if ok else '  <-- MISMATCH'}")

    print(f"\nVERDICT: {'MATCH (batched == serial)' if all_ok else 'MISMATCH -- batched differs'}")


if __name__ == "__main__":
    main()
