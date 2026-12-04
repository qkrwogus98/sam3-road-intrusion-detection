from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

from .change_gate import frame_changed, remember_grounded
from .constants import (
    DEFAULT_CHANGE_GATE_DELTA,
    DEFAULT_CHANGE_GATE_DOWNSCALE,
    DEFAULT_CHANGE_GATE_MAX_SKIP_SEC,
    DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
    DEFAULT_CHANGE_GATE_RATIO,
    DEFAULT_CLIP_BATCH_SIZE,
    DEPTH_BODY_CHECK_MODE,
    DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
    HAZARD_PROMPTS,
    IMAGE_SUFFIXES,
    ROAD_PROMPTS,
    VEHICLE_CLASSES,
)
from .depth import filter_by_depth_consistency, has_verifiable_detection, save_depth_png
from .hazards import (
    TemporalConfirmation,
    dedupe_detections,
    detect_hazard_evidence,
    filter_by_road_roi,
    filter_hazard_by_yolo,
    flat_hazard_prompts,
    group_hazard_dets,
    limit_hazard_detections,
    run_yolo,
)
from .results import serialize_results
from .road import (
    RoadMaskState,
    choose_best_road_mask_from_dets,
    get_road_mask_for_frame,
    resolve_road_mask_cache_path,
    load_road_mask_cache,
    road_mask_refresh_due,
)
from .runtime import infer_image_batch, load_image, set_image_once
from .timing import stage
from .tiling import compute_tile_bbox, crop_and_letterbox, remap_detections
from .tracking import build_hazard_tracker
from .visualization import overlay_masks


def _release_backbone(base_state):
    if base_state is None:
        return
    backbone_out = base_state.pop("backbone_out", None)
    del backbone_out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _merge_per_category(full_results, tile_results, prefilter_limit, dedupe_iou):
    merged = {}
    for category in HAZARD_PROMPTS:
        combined = list(full_results.get(category, [])) + list(tile_results.get(category, []))
        merged[category] = dedupe_detections(
            combined,
            max_detections=prefilter_limit,
            iou_threshold=dedupe_iou,
        )
    return merged


def finalize_frame(
    image: Image.Image,
    hazard_results,
    road_mask,
    road_prompt,
    args,
    road_state: RoadMaskState,
    temporal: TemporalConfirmation,
    tracker=None,
    yolo_model=None,
    depth_estimator=None,
    depth_overlay_path: Optional[Path] = None,
    image_path: Optional[Path] = None,
    source=None,
    frame_index: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
    *,
    hazard_skipped: bool = False,
    skip_reason: Optional[str] = None,
    reuse_filtered: bool = False,
):
    """CPU post-processing shared by the single-image and batched-clip paths.

    Takes the road mask and raw per-category hazard detections (already decoded on
    the GPU) and runs the road-ROI filter, lazy depth-consistency filter, detection
    cap, optional YOLO vehicle suppression, temporal confirmation, per-object
    tracking, and result serialization. No GPU grounding happens here, so a clip can
    batch all its frames' encode + hazard decode once and then call this per frame.
    When ``hazard_skipped`` (no road ROI), the hazard pipeline is bypassed and the
    skip flags are stamped onto the serialized record.

    ``reuse_filtered`` (frame-change gating) means ``hazard_results`` are ALREADY the
    filtered detections carried over from the last grounded frame, so the road/depth/
    YOLO filter block is bypassed (no GPU depth this frame) -- but temporal/tracker
    still advance so a static hazard keeps accruing dwell-time and is not dropped.
    """
    yolo_info = None
    if road_mask is not None and not hazard_skipped and not reuse_filtered:
        hazard_results = filter_by_road_roi(
            hazard_results,
            road_mask,
            overlap_ratio=args.overlap,
            min_road_overlap_pixels=args.min_road_overlap_pixels,
            road_expand_pixels=args.road_expand_pixels,
            absolute_overlap_max_area=args.absolute_overlap_max_area,
            max_road_coverage_ratio=args.max_road_coverage,
            min_mask_area=args.min_mask_area,
        )

        # Lazy depth filter: run only when contact or enabled body checks have samples.
        depth_body_check_mode = getattr(
            args,
            "depth_body_check_mode",
            DEPTH_BODY_CHECK_MODE,
        )
        depth_body_reject_max_road_overlap = getattr(
            args,
            "depth_body_reject_max_road_overlap",
            DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
        )
        depth_body_reject_min_offroad_ratio = getattr(
            args,
            "depth_body_reject_min_offroad_ratio",
            DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
        )

        if depth_estimator is not None and has_verifiable_detection(
            hazard_results,
            road_mask=road_mask,
            min_samples=args.depth_min_samples,
            neighbor_radius=args.depth_neighbor_radius,
            body_check_mode=depth_body_check_mode,
            body_reject_max_road_overlap_ratio=depth_body_reject_max_road_overlap,
            body_reject_min_offroad_ratio=depth_body_reject_min_offroad_ratio,
        ):
            if not args.quiet:
                print("Running depth consistency filter...")
            with stage("depth"):
                try:
                    depth_map = depth_estimator.infer(image)
                    if depth_overlay_path is not None:
                        save_depth_png(depth_map, depth_overlay_path)
                    hazard_results = filter_by_depth_consistency(
                        hazard_results,
                        road_mask=road_mask,
                        depth_map=depth_map,
                        tau=args.depth_consistency_tol,
                        neighbor_radius=args.depth_neighbor_radius,
                        min_samples=args.depth_min_samples,
                        body_check_mode=depth_body_check_mode,
                        body_reject_max_road_overlap_ratio=depth_body_reject_max_road_overlap,
                        body_reject_min_offroad_ratio=depth_body_reject_min_offroad_ratio,
                    )
                except Exception as exc:
                    # Degrade, don't abort: a depth failure (e.g. OOM) skips this frame's
                    # depth FILTER (hazards stay unfiltered) instead of killing the whole
                    # clip mid-finalize -- which would leave tracker/temporal/road half
                    # updated and unsafe to re-infer on retry.
                    if not args.quiet:
                        print(f"Warning: depth filter skipped "
                              f"({type(exc).__name__}: {exc})")
                finally:
                    depth_estimator.release()

        hazard_results = limit_hazard_detections(
            hazard_results,
            max_detections_per_category=args.max_detections_per_category,
        )

        if args.use_yolo and yolo_model is not None:
            if not args.quiet:
                print(f"Running YOLO model {args.yolo_model} for vehicle suppression...")
            vehicles = run_yolo(image, yolo_model, classes=VEHICLE_CLASSES, device=args.device)
            yolo_info = {"vehicle_detections": vehicles}
            vehicle_boxes = [det["box"] for det in vehicles]
            hazard_results = filter_hazard_by_yolo(hazard_results, vehicle_boxes)

    confirmed_categories = temporal.update(hazard_results)
    tracking_summary = (
        tracker.update(hazard_results, timestamp_sec) if tracker is not None else None
    )
    result_data = serialize_results(
        image_path=image_path,
        source=source,
        source_id=getattr(args, "source_id", None),
        camera_id=args.camera_id,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        wall_time_unix=time.time(),
        road_prompt=road_prompt,
        road_mask=road_mask,
        road_source=road_state.source,
        road_observed_area=road_state.observed_area,
        road_temporal_fill_mode=road_state.temporal_fill_mode,
        road_temporal_overlap_ratio=road_state.temporal_overlap_ratio,
        hazard_results=hazard_results,
        yolo_info=yolo_info,
        confirmed_categories=confirmed_categories,
        tracking_summary=tracking_summary,
    )
    if hazard_skipped:
        result_data["hazard_detection_skipped"] = True
        result_data["hazard_skip_reason"] = skip_reason or "no_road_mask"
    if reuse_filtered:
        result_data["hazard_reused"] = True
    return result_data, road_mask, hazard_results


def process_frame(
    image: Image.Image,
    processor: Sam3Processor,
    args,
    road_state: RoadMaskState,
    temporal: TemporalConfirmation,
    tracker=None,
    cache_path: Optional[Path] = None,
    yolo_model=None,
    depth_estimator=None,
    depth_overlay_path: Optional[Path] = None,
    image_path: Optional[Path] = None,
    source=None,
    frame_index: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
):
    base_state = set_image_once(processor, image)

    road_mask, road_prompt = get_road_mask_for_frame(
        processor,
        image,
        base_state,
        args,
        road_state,
        cache_path,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )

    if road_mask is None:
        if not args.quiet:
            print("Skipping hazard detection because no road ROI was found.")
        _release_backbone(base_state)
        return finalize_frame(
            image,
            {category: [] for category in HAZARD_PROMPTS},
            None,
            road_prompt,
            args,
            road_state,
            temporal,
            tracker=tracker,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
            depth_overlay_path=depth_overlay_path,
            image_path=image_path,
            source=source,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            hazard_skipped=True,
            skip_reason="no_road_mask",
        )

    if not args.quiet:
        print("Detecting road hazard evidence...")

    hazard_results = detect_hazard_evidence(
        processor,
        base_state,
        max_detections_per_category=args.max_detections_per_category,
        dedupe_iou=args.dedupe_iou,
    )

    if getattr(args, "tile_mode", "off") == "roi":
        _release_backbone(base_state)
        try:
            tile_bbox = compute_tile_bbox(
                road_mask,
                image.size,
                padding_ratio=args.tile_padding_ratio,
                min_bbox_pixels=args.tile_min_bbox_pixels,
                max_coverage_ratio=args.tile_max_coverage_ratio,
            )
            if tile_bbox is None:
                if not args.quiet:
                    print("Tile pass skipped (no usable road ROI bbox).")
            else:
                if not args.quiet:
                    print(f"Running tile pass on road ROI bbox {tile_bbox}...")
                tile_image, transform = crop_and_letterbox(
                    image,
                    tile_bbox,
                    target_resolution=processor.resolution,
                )
                tile_state = set_image_once(processor, tile_image)
                tile_local = detect_hazard_evidence(
                    processor,
                    tile_state,
                    max_detections_per_category=args.max_detections_per_category,
                    dedupe_iou=args.dedupe_iou,
                )
                _release_backbone(tile_state)
                tile_results = remap_detections(
                    tile_local,
                    transform,
                    (image.height, image.width),
                )
                prefilter_limit = max(20, int(args.max_detections_per_category) * 4)
                hazard_results = _merge_per_category(
                    hazard_results,
                    tile_results,
                    prefilter_limit=prefilter_limit,
                    dedupe_iou=args.dedupe_iou,
                )
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: tile pass failed ({exc}); using full-frame results only.")

    # NOTE: road_person detection is disabled for now. When re-enabled, pop
    # "road_person" out here (it bypasses the surface/depth filters) and re-merge
    # it after depth via persons_on_road() -- see git history / constants.py.

    return finalize_frame(
        image,
        hazard_results,
        road_mask,
        road_prompt,
        args,
        road_state,
        temporal,
        tracker=tracker,
        yolo_model=yolo_model,
        depth_estimator=depth_estimator,
        depth_overlay_path=depth_overlay_path,
        image_path=image_path,
        source=source,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )


def _road_due_indices(frames, road_state: RoadMaskState, args) -> List[int]:
    """Frame indices where the road-ROI refresh fires, simulating the state advance.

    A naive per-frame check against the (pre-clip) road_state would mark every frame
    past the interval as due. The real per-frame loop refreshes on the FIRST such
    frame, then resets the clock. This mirrors that by advancing a throwaway state as
    it walks, so it returns just the refresh frames (usually 0-1 per clip). Only used
    once a ROI exists; cold start decodes road on all frames via the combined batch.
    """
    sim = RoadMaskState(
        mask=road_state.mask,
        prompt=road_state.prompt,
        updated_timestamp_sec=road_state.updated_timestamp_sec,
    )
    due: List[int] = []
    for i, (_image, frame_index, timestamp_sec, _depth) in enumerate(frames):
        if road_mask_refresh_due(sim, args, frame_index, timestamp_sec):
            due.append(i)
            sim.updated_timestamp_sec = timestamp_sec
    return due


def _gate_clip(frames, road_state: RoadMaskState, gate_state, args) -> Tuple[bool, str]:
    """Decide whether a warm-path clip needs hazard grounding under change-gating.

    Returns ``(ground, reason)``. Grounds when the heartbeat (max_skip_sec) has
    elapsed, or ANY sampled frame's road-ROI region changed vs the last grounded
    frame. The per-frame check runs over every frame (short-circuiting on the first
    change) so a mid-clip hazard is never gated away. Only called once a ROI and a
    gate baseline both exist."""
    max_skip = float(
        getattr(args, "change_gate_max_skip_sec", DEFAULT_CHANGE_GATE_MAX_SKIP_SEC)
    )
    clip_ts = next((t for (_img, _fi, t, _dp) in frames if t is not None), None)
    last_ts = gate_state.last_grounded_ts
    if clip_ts is None or last_ts is None or (clip_ts - last_ts) >= max_skip:
        return True, "heartbeat"
    delta = float(getattr(args, "change_gate_delta", DEFAULT_CHANGE_GATE_DELTA))
    ratio = float(getattr(args, "change_gate_ratio", DEFAULT_CHANGE_GATE_RATIO))
    min_px = int(getattr(args, "change_gate_min_changed_px", DEFAULT_CHANGE_GATE_MIN_CHANGED_PX))
    downscale = int(getattr(args, "change_gate_downscale", DEFAULT_CHANGE_GATE_DOWNSCALE))
    for (image, _fi, _ts, _dp) in frames:
        changed, _frac = frame_changed(
            image, road_state.mask, gate_state,
            delta=delta, ratio=ratio, min_changed_px=min_px, downscale=downscale,
        )
        if changed:
            return True, "changed"
    return False, "static"


def process_clip_frames(
    frames: Sequence[Tuple[Image.Image, int, Optional[float], Optional[Path]]],
    *,
    processor: Sam3Processor,
    args,
    road_state: RoadMaskState,
    temporal: TemporalConfirmation,
    tracker=None,
    cache_path: Optional[Path] = None,
    yolo_model=None,
    depth_estimator=None,
    source=None,
    grounder=None,
    gate_state=None,
) -> List[Tuple[dict, Any, dict]]:
    """Run a clip's frames with the GPU work (encode + road/hazard decode) batched.

    ``frames`` is ``(image, frame_index, timestamp_sec, depth_overlay_path)`` in
    capture order. All frames are encoded and decoded in sub-batches of
    ``args.clip_batch_size`` so the GPU is fed many frames per forward instead of
    one (which starves it). The per-frame CPU tail -- road stabilization, ROI/depth
    filters, temporal confirmation, per-object tracking, serialization -- then runs
    in capture order via :func:`finalize_frame`, so the stateful road/tracker
    updates see frames in exactly the same order as the per-frame path. The result
    is identical to calling :func:`process_frame` per frame; only the GPU work is
    reordered to the front and amortized.

    Returns ``(result_data, road_mask, hazard_results)`` per frame, aligned with
    ``frames``. Falls back to the per-frame path when ROI tiling is enabled (it
    needs a second per-frame GPU pass that cross-frame batching can't express).
    """
    frames = list(frames)
    if not frames:
        return []

    if getattr(args, "tile_mode", "off") == "roi":
        return [
            process_frame(
                image=image,
                processor=processor,
                args=args,
                road_state=road_state,
                temporal=temporal,
                tracker=tracker,
                cache_path=cache_path,
                yolo_model=yolo_model,
                depth_estimator=depth_estimator,
                depth_overlay_path=depth_path,
                image_path=None,
                source=source,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
            )
            for image, frame_index, timestamp_sec, depth_path in frames
        ]

    images = [f[0] for f in frames]
    road_prompts = list(ROAD_PROMPTS)
    n_road = len(road_prompts)
    haz_pairs = flat_hazard_prompts()
    haz_prompts = [prompt for _, prompt in haz_pairs]
    batch_size = max(1, int(getattr(args, "clip_batch_size", DEFAULT_CLIP_BATCH_SIZE)))

    def _batched(imgs, prompts):
        # Multi-camera mode: route the GPU forward through the central batcher, which
        # coalesces this camera's frames with the other cameras' same-prompt frames
        # and chunks the GPU to gpu_batch_size. The road cold/warm/refresh prompt
        # selection below is unchanged -- only WHERE the forward runs differs.
        if grounder is not None:
            with stage("sam3"):
                return grounder(list(imgs), list(prompts))
        out: List[List[List[dict]]] = []
        for start in range(0, len(imgs), batch_size):
            with stage("sam3"):
                out.extend(infer_image_batch(
                    processor, imgs[start:start + batch_size], prompts))
        return out

    def _road_obs_from(grid_row):
        road_dets = {road_prompts[j]: grid_row[j] for j in range(n_road)}
        mask_obs, prompt_obs, _ = choose_best_road_mask_from_dets(road_dets)
        return (mask_obs, prompt_obs)

    # The road ROI refreshes only ~every 10 s, but hazards run every frame. Decoding
    # "road" on every frame wastes ~9% of grounding. So: until a ROI exists (cold
    # start) decode road+hazard together every frame; once it exists, decode hazards
    # every frame and "road" ONLY on the (usually 0-1) frames whose refresh fires.
    # road_obs maps a frame index -> its decoded (mask, prompt) observation.
    road_obs: Dict[int, Tuple[Any, Any]] = {}
    cold_start = road_state.mask is None or getattr(args, "refresh_road_each_sample", False)
    # Frame-change gating (warm path only): skip this clip's hazard grounding -- the
    # GPU bottleneck -- when its road-ROI region is unchanged vs the last grounded
    # frame and the heartbeat has not elapsed, then reuse that frame's detections.
    # Road refresh stays decoupled below: a static clip still refreshes its ROI on
    # due frames (cheap, one prompt), it just skips the per-frame hazard decode.
    gating_active = (
        getattr(args, "change_gating", False) and gate_state is not None and not cold_start
    )
    ground_haz = True
    if cold_start:
        grid = _batched(images, road_prompts + haz_prompts)
        haz_grid = [per_prompt[n_road:] for per_prompt in grid]
        road_obs = {i: _road_obs_from(per_prompt) for i, per_prompt in enumerate(grid)}
    else:
        if gating_active and gate_state.last_roi_gray is not None:
            ground_haz, _gate_reason = _gate_clip(frames, road_state, gate_state, args)
        haz_grid = _batched(images, haz_prompts) if ground_haz else None
        due = _road_due_indices(frames, road_state, args)
        if due:
            road_grid = _batched([images[i] for i in due], road_prompts)
            road_obs = {i: _road_obs_from(road_grid[k]) for k, i in enumerate(due)}

    outputs: List[Tuple[dict, Any, dict]] = []
    for idx, (image, frame_index, timestamp_sec, depth_path) in enumerate(frames):
        # road_observation is None for non-refresh frames -> get_road_mask_for_frame's
        # gate returns the cached ROI; supplied only on refresh frames.
        road_mask, road_prompt = get_road_mask_for_frame(
            processor, image, None, args, road_state, cache_path,
            frame_index=frame_index, timestamp_sec=timestamp_sec,
            road_observation=road_obs.get(idx),
        )

        if road_mask is None:
            outputs.append(
                finalize_frame(
                    image, {category: [] for category in HAZARD_PROMPTS}, None, road_prompt,
                    args, road_state, temporal, tracker=tracker, yolo_model=yolo_model,
                    depth_estimator=depth_estimator, depth_overlay_path=depth_path,
                    image_path=None, source=source, frame_index=frame_index,
                    timestamp_sec=timestamp_sec, hazard_skipped=True,
                    skip_reason="no_road_mask",
                )
            )
            continue

        if ground_haz:
            hazard_results = group_hazard_dets(
                haz_pairs, haz_grid[idx], args.max_detections_per_category, args.dedupe_iou
            )
            outputs.append(
                finalize_frame(
                    image, hazard_results, road_mask, road_prompt, args, road_state, temporal,
                    tracker=tracker, yolo_model=yolo_model, depth_estimator=depth_estimator,
                    depth_overlay_path=depth_path, image_path=None, source=source,
                    frame_index=frame_index, timestamp_sec=timestamp_sec,
                )
            )
        else:
            # Gated: reuse the last grounded frame's filtered detections; no GPU depth
            # here. Copy each det dict (not just the list) because tracker.update writes
            # det["track_id"] in place -- a shallow list copy would let it corrupt the
            # shared baseline. Mask arrays are shared by reference (read-only downstream).
            reuse = {
                category: [
                    dict(det)
                    for det in (gate_state.last_hazard_results or {}).get(category, [])
                ]
                for category in HAZARD_PROMPTS
            }
            outputs.append(
                finalize_frame(
                    image, reuse, road_mask, road_prompt, args, road_state, temporal,
                    tracker=tracker, yolo_model=yolo_model, depth_estimator=None,
                    depth_overlay_path=depth_path, image_path=None, source=source,
                    frame_index=frame_index, timestamp_sec=timestamp_sec,
                    reuse_filtered=True,
                )
            )

    # Refresh the gate baseline after any grounding (cold start or a warm re-ground)
    # from the LAST frame's grounded result, or tally the frames we gated away.
    if gate_state is not None and getattr(args, "change_gating", False):
        if ground_haz and outputs:
            last_image, _last_fi, last_ts, _last_dp = frames[-1]
            last_rd, last_road_mask, last_filtered = outputs[-1]
            remember_grounded(
                gate_state, last_image, last_road_mask, last_filtered, last_ts,
                road_prompt=last_rd.get("road_prompt") if isinstance(last_rd, dict) else None,
                downscale=int(
                    getattr(args, "change_gate_downscale", DEFAULT_CHANGE_GATE_DOWNSCALE)
                ),
            )
            gate_state.grounded_count += len(frames)
        elif not ground_haz:
            gate_state.gated_count += len(frames)
    return outputs


def write_image_outputs(
    image: Image.Image,
    image_path: Path,
    args,
    result_data,
    road_mask,
    hazard_results,
) -> None:
    image_name = image_path.stem
    output_json = args.output_dir / f"{image_name}_sam3_road_hazard.json"
    output_vis = args.output_dir / f"{image_name}_sam3_road_hazard.png"

    result_data["visual_path"] = str(output_vis)
    if not args.quiet:
        print(f"Saving results to {output_json}")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)

    if not args.quiet:
        print(f"Saving overlay visualization to {output_vis}")
    overlay_masks(image, road_mask, hazard_results, str(output_vis))

    if not args.quiet:
        print("Detected hazard categories:")
        for category, detections in hazard_results.items():
            print(f"  {category}: {len(detections)}")


def process_image_paths(
    image_paths: Sequence[Path],
    processor: Sam3Processor,
    args,
    yolo_model=None,
    depth_estimator=None,
) -> None:
    road_state = RoadMaskState()
    temporal = TemporalConfirmation(args.temporal_window, args.temporal_min_hits)
    tracker = build_hazard_tracker(args)
    cache_path = resolve_road_mask_cache_path(args)
    cache_loaded = False

    for frame_index, image_path in enumerate(image_paths):
        if not args.quiet:
            print(f"\nProcessing image: {image_path}")
        image = load_image(str(image_path))

        if not cache_loaded and not args.force_road_refresh:
            road_state = load_road_mask_cache(cache_path, image.size, frame_index, None)
            cache_loaded = True

        depth_overlay_path = (
            args.output_dir / "depth" / f"{image_path.stem}_sam3_road_hazard_depth.png"
        )
        result_data, road_mask, hazard_results = process_frame(
            image=image,
            processor=processor,
            args=args,
            road_state=road_state,
            temporal=temporal,
            tracker=tracker,
            cache_path=cache_path,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
            depth_overlay_path=depth_overlay_path,
            image_path=image_path,
            source=str(image_path),
            frame_index=frame_index if len(image_paths) > 1 else None,
            timestamp_sec=None,
        )
        if depth_overlay_path.exists():
            result_data["depth_visual_path"] = str(depth_overlay_path)
        write_image_outputs(
            image,
            image_path,
            args,
            result_data,
            road_mask,
            hazard_results,
        )
