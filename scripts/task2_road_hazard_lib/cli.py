from __future__ import annotations

import argparse
from pathlib import Path

from .constants import (
    DEFAULT_ABSOLUTE_OVERLAP_MAX_AREA,
    DEFAULT_CHANGE_GATE_DELTA,
    DEFAULT_CHANGE_GATE_DOWNSCALE,
    DEFAULT_CHANGE_GATE_MAX_SKIP_SEC,
    DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
    DEFAULT_CHANGE_GATE_RATIO,
    DEFAULT_CLIP_BATCH_SIZE,
    DEFAULT_CLIP_FPS,
    DEFAULT_CLIP_RETENTION,
    DEFAULT_CLIP_SECONDS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DEDUPE_IOU,
    DEFAULT_EVENT_CLIP_FPS,
    DEFAULT_EVENT_WINDOW_SEC,
    DEFAULT_FRAMES_RETENTION,
    DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
    DEFAULT_MAX_ROAD_COVERAGE_RATIO,
    DEFAULT_MIN_MASK_AREA,
    DEFAULT_MIN_ROAD_OVERLAP_PIXELS,
    DEFAULT_PROCESS_EVERY_SECONDS,
    DEFAULT_ROAD_EXPAND_PIXELS,
    DEFAULT_ROAD_OVERLAP_RATIO,
    DEFAULT_ROAD_REFRESH_INTERVAL_SECONDS,
    DEFAULT_ROAD_TEMPORAL_FILL_CLOSE_PIXELS,
    DEFAULT_ROAD_TEMPORAL_FILL_MIN_OVERLAP_RATIO,
    DEFAULT_STREAM_FRESH_TIMEOUT,
    DEFAULT_STREAM_MAX_RECONNECT,
    DEFAULT_STREAM_OPEN_TIMEOUT_MS,
    DEFAULT_STREAM_READ_TIMEOUT_MS,
    DEFAULT_STREAM_WARMUP_FRAMES,
    DEFAULT_TILE_MAX_COVERAGE_RATIO,
    DEFAULT_TILE_MIN_BBOX_PIXELS,
    DEFAULT_TILE_MODE,
    DEFAULT_TILE_PADDING_RATIO,
    DEFAULT_TRACK_CENTROID_MATCH_DIST,
    DEFAULT_TRACK_IOU_MATCH_THRESHOLD,
    DEFAULT_TRACK_MAX_AGE_SEC,
    DEFAULT_TRACK_MIN_HITS,
    DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC,
    DEPTH_BODY_CHECK_MODE,
    DEPTH_BODY_CHECK_MODES,
    DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
    DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
    DEPTH_CONSISTENCY_TOL,
    DEPTH_MIN_SAMPLES,
    DEPTH_MODEL_ID,
    DEPTH_NEIGHBOR_RADIUS,
    IMAGE_SUFFIXES,
)
from .depth import prepare_depth_estimator
from .hazards import known_prompt_lists, prepare_optional_yolo
from .processing import process_image_paths
from .road import parse_road_polygon
from .runtime import build_processor, offload_text_encoder, validate_device
from .source_utils import derive_source_id
from .video import preflight_stream_source, process_video_or_stream


def parse_args():
    parser = argparse.ArgumentParser(description="SAM3 Task2 Road Hazard Detection")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image frame")
    group.add_argument("--image-dir", type=str, help="Path to a directory of image frames")
    group.add_argument("--video", type=str, help="Path to a video file")
    group.add_argument(
        "--stream",
        type=str,
        help="Realtime stream source: webcam index such as 0, RTSP URL, or video device path",
    )
    group.add_argument("--ip", type=str, help="IP camera RTSP URL; alias of --stream")
    group.add_argument(
        "--ip-file",
        type=str,
        help="Text file containing one IP camera RTSP URL per line",
    )
    group.add_argument(
        "--consume-clips",
        action="store_true",
        help=(
            "Consume mode: do NOT record. Process short clips already in "
            "<output>/<camera_id>/tmp/ that an external capturer drops there "
            "(e.g. on Jetson Thor). Cameras are auto-discovered by scanning "
            "<output> for folders containing a tmp/; the consumer runs the same "
            "FIFO inference + ±window event-clip pipeline as live mode."
        ),
    )

    parser.add_argument(
        "--output",
        type=str,
        default="./road_hazard",
        help="Output directory",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="SAM3 confidence threshold",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_ROAD_OVERLAP_RATIO,
        help=(
            "Required hazard overlap ratio with road ROI for all categories. "
            "Lower default favors recall for water, rocks, soil/mud, and fallen trees."
        ),
    )
    parser.add_argument(
        "--min-road-overlap-pixels",
        type=int,
        default=DEFAULT_MIN_ROAD_OVERLAP_PIXELS,
        help=(
            "Accept any hazard category when at least this many mask pixels "
            "touch the actual road ROI. For expanded near-road ROI, this "
            "absolute-pixel shortcut is limited by --absolute-overlap-max-area."
        ),
    )
    parser.add_argument(
        "--absolute-overlap-max-area",
        type=int,
        default=DEFAULT_ABSOLUTE_OVERLAP_MAX_AREA,
        help=(
            "Maximum hazard mask area allowed to pass by absolute overlap "
            "pixels on expanded near-road ROI when the overlap ratio threshold "
            "is missed. Direct road ROI touches are accepted regardless of "
            "mask size. Use 0 to allow the expanded-ROI shortcut for any mask size."
        ),
    )
    parser.add_argument(
        "--max-road-coverage",
        type=float,
        default=DEFAULT_MAX_ROAD_COVERAGE_RATIO,
        help=(
            "False-positive guard for rock, soil/mud, and fallen-tree masks: "
            "reject candidate masks that cover this fraction of the road ROI "
            "and look like the road surface. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--road-expand-pixels",
        type=int,
        default=DEFAULT_ROAD_EXPAND_PIXELS,
        help=(
            "Pixels to expand the road ROI for all hazard categories before "
            "near-road overlap filtering. Default 0 keeps detections on the "
            "actual road ROI."
        ),
    )
    parser.add_argument(
        "--min-mask-area",
        type=int,
        default=DEFAULT_MIN_MASK_AREA,
        help="Minimum hazard mask area in pixels",
    )
    parser.add_argument(
        "--max-detections-per-category",
        type=int,
        default=DEFAULT_MAX_DETECTIONS_PER_CATEGORY,
        help="Maximum de-duplicated SAM3 detections to keep per hazard category after ROI filtering.",
    )
    parser.add_argument(
        "--dedupe-iou",
        type=float,
        default=DEFAULT_DEDUPE_IOU,
        help="Mask IoU threshold for collapsing duplicate detections within a hazard category.",
    )
    parser.add_argument(
        "--use-yolo",
        action="store_true",
        help="Use YOLO as an optional post-filter for vehicle overlap",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="yolov8n.pt",
        help="YOLO model name or local model path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="CUDA device for SAM3. Defaults to cuda.",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Optional source label override for output naming and road-mask cache reuse",
    )
    parser.add_argument(
        "--road-mask-cache",
        type=str,
        default=None,
        help=(
            "Optional .npz cache path for a camera-wise road mask. "
            "By default, video/stream runs reuse the first valid or cached "
            "road ROI instead of refreshing it on every frame. Temporal-fill "
            "updates can safely grow the cached stable road ROI."
        ),
    )
    parser.add_argument(
        "--force-road-refresh",
        action="store_true",
        help="Ignore an existing road-mask cache and infer/save a fresh road mask",
    )
    parser.add_argument(
        "--refresh-road-each-sample",
        action="store_true",
        help=(
            "Infer a fresh road ROI for every sampled video/stream frame. "
            "Use only for moving cameras or diagnostics; fixed CCTV should "
            "prefer a cached or polygon road ROI. Temporal-fill updates can "
            "grow the stable cache without overwriting it with raw later-frame ROIs."
        ),
    )
    parser.add_argument(
        "--road-refresh-interval-seconds",
        type=float,
        default=DEFAULT_ROAD_REFRESH_INTERVAL_SECONDS,
        help=(
            "Seconds between periodic road ROI refreshes for video/stream runs. "
            "Default 10 refreshes on the next sampled frame at/after each 10s of "
            "content time. Use 0 to disable periodic refresh; "
            "--refresh-road-each-sample overrides this."
        ),
    )
    parser.add_argument(
        "--road-temporal-fill-min-overlap",
        type=float,
        default=DEFAULT_ROAD_TEMPORAL_FILL_MIN_OVERLAP_RATIO,
        help=(
            "Minimum overlap ratio between a fresh road ROI and the previous "
            "stable ROI before temporal filling is allowed. Lower values allow "
            "more aggressive filling; higher values reject more sudden changes."
        ),
    )
    parser.add_argument(
        "--road-temporal-fill-close-pixels",
        type=int,
        default=DEFAULT_ROAD_TEMPORAL_FILL_CLOSE_PIXELS,
        help=(
            "Optional morphology-close radius applied after temporal road "
            "filling. Default 0 leaves the union unchanged."
        ),
    )
    parser.add_argument(
        "--road-polygon",
        type=str,
        default=None,
        help="Fallback road ROI polygon: 'x1,y1;x2,y2;x3,y3'",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=0,
        help="Process every Nth frame for video/stream. Overrides --process-every-seconds.",
    )
    parser.add_argument(
        "--process-every-seconds",
        type=float,
        default=DEFAULT_PROCESS_EVERY_SECONDS,
        help=(
            "Video/stream sampling cadence in seconds. Default 1 saves one "
            "sampled overlay per video second; use 0 to process every frame."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum source frames to read for video/stream; 0 means unlimited",
    )
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=1,
        help="Number of sampled frames used for category-level temporal confirmation",
    )
    parser.add_argument(
        "--temporal-min-hits",
        type=int,
        default=1,
        help="Minimum hits inside temporal window for confirmation",
    )
    parser.add_argument(
        "--track-max-age-sec",
        type=float,
        default=DEFAULT_TRACK_MAX_AGE_SEC,
        help="Retire a CONFIRMED hazard track after this many seconds without a sighting "
        "(raise for long shifts, e.g. 43200 for 12h)",
    )
    parser.add_argument(
        "--track-unconfirmed-max-age-sec",
        type=float,
        default=DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC,
        help="Retire UNCONFIRMED (single-sighting noise) tracks this fast, so a long "
        "--track-max-age-sec does not accumulate masks; capped at --track-max-age-sec",
    )
    parser.add_argument(
        "--track-min-hits",
        type=int,
        default=DEFAULT_TRACK_MIN_HITS,
        help="Sightings required before a hazard track is confirmed/counted/alerted",
    )
    parser.add_argument(
        "--track-iou-match-threshold",
        type=float,
        default=DEFAULT_TRACK_IOU_MATCH_THRESHOLD,
        help="Minimum mask IoU to associate a detection with an existing track",
    )
    parser.add_argument(
        "--track-centroid-match-dist",
        type=float,
        default=DEFAULT_TRACK_CENTROID_MATCH_DIST,
        help="Fallback centroid distance (px) to associate when mask IoU is below threshold",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default=None,
        help="Optional annotated sampled-frame video output path. Disabled by default.",
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=0.0,
        help="FPS for annotated sampled-frame video; 0 derives it from sampling cadence",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display video/stream preview. Press q or Esc to quit.",
    )
    parser.add_argument(
        "--latest-frame-reader",
        action="store_true",
        help=(
            "Use a background reader thread for --stream and keep only the newest "
            "frame. Disabled by default to keep the runtime single-flow and lower memory."
        ),
    )
    parser.add_argument(
        "--no-latest-frame-reader",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--stream-warmup-frames",
        type=int,
        default=DEFAULT_STREAM_WARMUP_FRAMES,
        help="Frames to grab before using an IP stream connection with --latest-frame-reader.",
    )
    parser.add_argument(
        "--stream-max-reconnect",
        type=int,
        default=DEFAULT_STREAM_MAX_RECONNECT,
        help="Reconnect attempts when --latest-frame-reader stops receiving fresh frames.",
    )
    parser.add_argument(
        "--stream-fresh-timeout",
        type=float,
        default=DEFAULT_STREAM_FRESH_TIMEOUT,
        help="Seconds to wait for a new latest frame before reconnecting with --latest-frame-reader.",
    )
    parser.add_argument(
        "--stream-open-timeout-ms",
        type=int,
        default=DEFAULT_STREAM_OPEN_TIMEOUT_MS,
        help="Open timeout for RTSP/OpenCV streams in milliseconds.",
    )
    parser.add_argument(
        "--stream-read-timeout-ms",
        type=int,
        default=DEFAULT_STREAM_READ_TIMEOUT_MS,
        help="Read timeout for RTSP/OpenCV streams in milliseconds.",
    )
    parser.add_argument(
        "--rtsp-transport",
        choices=("auto", "tcp", "udp"),
        default="auto",
        help="RTSP transport for FFmpeg. auto tries TCP then UDP.",
    )
    parser.add_argument(
        "--no-default-backend-fallback",
        action="store_true",
        help="Do not retry stream open with OpenCV's default backend after FFmpeg.",
    )
    parser.add_argument(
        "--skip-stream-preflight",
        action="store_true",
        help="Skip the stream open check before loading SAM3.",
    )
    parser.add_argument(
        "--tile-mode",
        choices=("off", "roi"),
        default=DEFAULT_TILE_MODE,
        help=(
            "Road ROI tiling pass for small hazard recall. 'off' (default) runs "
            "only the full-frame pass. 'roi' adds a second SAM3 pass over the "
            "road ROI crop (letterboxed to the model resolution) and merges the "
            "detections with the full-frame ones. Roughly doubles per-frame "
            "inference cost."
        ),
    )
    parser.add_argument(
        "--tile-padding-ratio",
        type=float,
        default=DEFAULT_TILE_PADDING_RATIO,
        help=(
            "Padding fraction applied to the road ROI bbox before tiling. "
            "Ignored when --tile-mode off."
        ),
    )
    parser.add_argument(
        "--tile-min-bbox-pixels",
        type=int,
        default=DEFAULT_TILE_MIN_BBOX_PIXELS,
        help=(
            "Skip the tile pass when either side of the (padded) road ROI bbox "
            "is below this size. Guards against over-magnification of tiny ROIs. "
            "Ignored when --tile-mode off."
        ),
    )
    parser.add_argument(
        "--tile-max-coverage-ratio",
        type=float,
        default=DEFAULT_TILE_MAX_COVERAGE_RATIO,
        help=(
            "Skip the tile pass when the road ROI bbox already covers this "
            "fraction of the frame (tile crop would gain little). "
            "Ignored when --tile-mode off."
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging")
    parser.add_argument(
        "--depth-model",
        type=str,
        default=DEPTH_MODEL_ID,
        help=(
            "HuggingFace model id for the depth consistency filter (hf backend). "
            f"Default: {DEPTH_MODEL_ID}."
        ),
    )
    parser.add_argument(
        "--depth-backend",
        choices=("hf", "da3"),
        default="hf",
        help="Depth estimator backend. 'hf' = HuggingFace Depth-Anything-V2 "
             "(--depth-model). 'da3' = reuse a deployed Depth-Anything-3 metric repo "
             "(--da3-root + --da3-weights), e.g. on Jetson Thor. Default: hf.",
    )
    parser.add_argument(
        "--da3-root",
        type=str,
        default=None,
        help="Path to the Depth-Anything-3 repo (its src/ is added to sys.path). "
             "Required when --depth-backend da3.",
    )
    parser.add_argument(
        "--da3-weights",
        type=str,
        default=None,
        help="Path to the DA3 metric weights dir containing model.safetensors "
             "(e.g. .../depth-anything_DA3METRIC-LARGE). Required for --depth-backend da3.",
    )
    parser.add_argument(
        "--sam3-weights",
        type=str,
        default=None,
        help="Path to a local SAM3 checkpoint file (sam3.pt). When set, weights load "
             "from this file and HuggingFace is skipped entirely (no hub access, no "
             "cache needed). Default None = download/resolve from the HF cache "
             "(facebook/sam3). Use this to read from e.g. models/sam3/sam3.pt offline.",
    )
    parser.add_argument(
        "--depth-consistency-tol",
        type=float,
        default=DEPTH_CONSISTENCY_TOL,
        help=(
            "Relative depth-difference threshold (tau) at the contact line vs. "
            "nearby road. Detections exceeding this are rejected. Default 0.15."
        ),
    )
    parser.add_argument(
        "--depth-neighbor-radius",
        type=int,
        default=DEPTH_NEIGHBOR_RADIUS,
        help=(
            "Dilation radius in pixels for the neighbor road band around the "
            "hazard contact line. Default 24."
        ),
    )
    parser.add_argument(
        "--depth-min-samples",
        type=int,
        default=DEPTH_MIN_SAMPLES,
        help=(
            "Minimum pixel count required in both contact line and neighbor band "
            "before depth verification runs; below this the detection is accepted "
            "(fallback to 2D filter decision). Default 20."
        ),
    )
    parser.add_argument(
        "--depth-body-check-mode",
        choices=DEPTH_BODY_CHECK_MODES,
        default=DEPTH_BODY_CHECK_MODE,
        help=(
            "Policy for off-road body depth rejection: 'phantom_only' applies it "
            "only to masks with weak road support, 'always' applies the original "
            "strict check, and 'off' disables body rejection."
        ),
    )
    parser.add_argument(
        "--depth-body-reject-max-road-overlap",
        type=float,
        default=DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO,
        help=(
            "In phantom_only mode, only masks below this road-overlap ratio can "
            "be rejected by off-road body depth. Default 0.20."
        ),
    )
    parser.add_argument(
        "--depth-body-reject-min-offroad-ratio",
        type=float,
        default=DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO,
        help=(
            "In phantom_only mode, only masks with at least this off-road body "
            "ratio can be rejected by off-road body depth. Default 0.50."
        ),
    )
    parser.add_argument(
        "--clip-seconds", type=float, default=DEFAULT_CLIP_SECONDS,
        help="Length in seconds of each recorded tmp/ clip (clip mode).",
    )
    parser.add_argument(
        "--clip-fps", type=float, default=DEFAULT_CLIP_FPS,
        help="Frame extraction + inference rate within each clip (clip mode).",
    )
    parser.add_argument(
        "--clip-retention", type=int, default=DEFAULT_CLIP_RETENTION,
        help="Max clips kept in tmp/ (rolling, clip mode).",
    )
    parser.add_argument(
        "--frames-retention", type=int, default=DEFAULT_FRAMES_RETENTION,
        help="Max per-clip outputs kept in processed/ (rolling, clip mode).",
    )
    parser.add_argument(
        "--event-window-sec", type=float, default=DEFAULT_EVENT_WINDOW_SEC,
        help="Seconds of ORIGINAL footage saved before AND after each hazard event "
             "(10 => a 20 s clip) into events/<event_ts>/ (clip mode). Default 10.",
    )
    parser.add_argument(
        "--event-clip-fps", type=float, default=DEFAULT_EVENT_CLIP_FPS,
        help="Frame rate of the saved event clip, INDEPENDENT of --clip-fps so a low "
             "inference rate does not thin the saved footage (clip mode). Default 1.",
    )
    parser.add_argument(
        "--output-namespace",
        type=str,
        default="",
        help="Sub-directory under each <output>/<camera>/ that the FIVE output "
             "folders (processed/videos/depth/road_masks/log) nest in, so they never "
             "collide with a co-located capturer's own folders (e.g. on Jetson Thor "
             "use 'grounding_watch'). tmp/ (shared input) is never namespaced. "
             "Default: '' (outputs directly under <output>/<camera>/).",
    )
    parser.add_argument(
        "--clip-batch-size", type=int, default=DEFAULT_CLIP_BATCH_SIZE,
        help="Frames per batched GPU forward within a clip (clip mode). Higher "
             "fills the GPU and raises throughput; lower bounds VRAM (try 4 on "
             "OOM). 1 = per-frame (no batching).",
    )
    parser.add_argument(
        "--change-gating", action=argparse.BooleanOptionalAction, default=False,
        help="Clip mode: skip a clip's hazard grounding (SAM3 + depth) when its road-"
             "ROI region is unchanged vs the last grounded frame, reusing that frame's "
             "detections (tracker/temporal still advance). Cuts the GPU bottleneck on "
             "static CCTV for real-time throughput. The change test runs on EVERY "
             "sampled frame (a mid-clip change is never skipped) and a heartbeat "
             "re-grounds periodically. Default off = current behaviour, byte-identical.",
    )
    parser.add_argument(
        "--change-gate-delta", type=float, default=DEFAULT_CHANGE_GATE_DELTA,
        help="Change gating: per-pixel grayscale step (0-255) counted as 'changed'. "
             "Lower = more sensitive (grounds more often).",
    )
    parser.add_argument(
        "--change-gate-ratio", type=float, default=DEFAULT_CHANGE_GATE_RATIO,
        help="Change gating: ground the clip when >= this fraction of road-ROI pixels "
             "changed.",
    )
    parser.add_argument(
        "--change-gate-min-changed-px", type=int, default=DEFAULT_CHANGE_GATE_MIN_CHANGED_PX,
        help="Change gating: small-object floor -- ground when at least this many ROI "
             "pixels changed even if below --change-gate-ratio (catches distant rocks).",
    )
    parser.add_argument(
        "--change-gate-downscale", type=int, default=DEFAULT_CHANGE_GATE_DOWNSCALE,
        help="Change gating: long-edge pixels the road ROI is downscaled to before the "
             "diff (smaller = faster + noise-robust, larger = sees smaller objects).",
    )
    parser.add_argument(
        "--change-gate-max-skip-sec", type=float, default=DEFAULT_CHANGE_GATE_MAX_SKIP_SEC,
        help="Change gating: heartbeat -- force a re-ground after this many seconds of "
             "a fully static scene, bounding worst-case detection latency.",
    )
    parser.add_argument(
        "--decode-prefetch", action=argparse.BooleanOptionalAction, default=True,
        help="Consume mode: decode each camera's next clip on a background thread "
             "while the GPU works on the current one, so the decode stage is a cache "
             "hit instead of a serial stall. --no-decode-prefetch reverts to inline "
             "decode.",
    )
    parser.add_argument(
        "--camera-workers", type=int, default=1,
        help="Consume mode: >1 runs one worker thread PER camera (concurrent), with a "
             "central GpuBatcher coalescing same-prompt frames across cameras into GPU "
             "forwards. 1 (default) keeps the serial round-robin. The value is a "
             "concurrency hint; actual worker count = number of discovered cameras.",
    )
    parser.add_argument(
        "--gpu-batch-size", type=int, default=4,
        help="Concurrent mode: max images per GPU forward in the central batcher "
             "(VRAM bound). Pooling N cameras does NOT mean a batch of N -- frames are "
             "gathered from all cameras but fed to the GPU in chunks this big (try 2-4 "
             "on tight VRAM; batch 12 OOM'd on a 32GB dev card).",
    )
    parser.add_argument(
        "--gpu-batch-wait-ms", type=float, default=30.0,
        help="Concurrent mode: how long the batcher keeps collecting peer requests "
             "after the first arrives before running the forward (latency vs "
             "batch-fill trade-off).",
    )
    parser.add_argument(
        "--stats-interval-sec", type=float, default=15.0,
        help="Concurrent mode: how often to print the live [STATS] batcher/throughput "
             "heartbeat (mean batch size, forward/queue latency). 0 disables it.",
    )
    parser.add_argument(
        "--offload-text-encoder", action="store_true",
        help="Pre-encode the fixed prompt set once, then move the SAM3 text "
             "encoder off the GPU. Frees VRAM with no accuracy change "
             "(prompts are fixed); recommended on memory-tight devices (Jetson "
             "Thor). Also saves a small per-frame text-encode (~3%%).",
    )
    parser.add_argument(
        "--compile", dest="compile_model", action="store_true",
        help="torch.compile the SAM3 image backbone for faster inference. "
             "The first frame compiles (slow, tens of seconds); steady-state is "
             "faster. Falls back to eager if compilation fails.",
    )
    parser.add_argument(
        "--compile-mode", type=str, default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile mode. 'reduce-overhead' uses CUDA graphs (best when "
             "kernel-launch overhead dominates); 'max-autotune' tunes kernels "
             "(longest compile). Only used with --compile.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.source_id = derive_source_id(args)
    args.output_dir = Path(args.output)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.road_polygon_points = parse_road_polygon(args.road_polygon)

    preflight_stream_source(args)
    validate_device(args.device)

    print(f"Building SAM3 processor on device={args.device}")
    processor = build_processor(
        device=args.device,
        confidence_threshold=args.confidence,
        compile_model=getattr(args, "compile_model", False),
        compile_mode=getattr(args, "compile_mode", "default"),
        checkpoint_path=getattr(args, "sam3_weights", None),
    )
    if getattr(args, "offload_text_encoder", False):
        print("Caching prompt embeddings + offloading SAM3 text encoder (~1.4GB)...")
        offload_text_encoder(processor, known_prompt_lists())

    yolo_model = prepare_optional_yolo(args)

    print(f"Loading depth estimator: {args.depth_model}")
    depth_estimator = prepare_depth_estimator(args)

    if args.image:
        process_image_paths(
            [Path(args.image)],
            processor,
            args,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
        )
    elif args.image_dir:
        image_dir = Path(args.image_dir)
        image_paths = sorted(
            p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not image_paths:
            raise ValueError(f"No images found in directory {image_dir}")
        process_image_paths(
            image_paths,
            processor,
            args,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
        )
    else:
        process_video_or_stream(
            processor,
            args,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
        )
