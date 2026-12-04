from __future__ import annotations

import os

# Match the deployed CCTV runtime: prefer RTSP-over-TCP for FFmpeg captures.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

ROAD_PROMPTS = [
    "road",
]

HAZARD_PROMPTS = {
    "road_water": [
        "water",
    ],
    "road_rock": [
        "rock",
    ],
    "road_soil_or_mud": [
        "mud",
    ],
    # Trimmed 5->2 to cut grounding cost: "uprooted tree" (whole tree down, root
    # ball exposed) + "fallen branch" (distinct branch/limb mode). RECALL WATCH:
    # on real footage (out_0605_day) the synonym that actually fired was "toppled
    # tree" (59 dets / 40 frames), NOT "uprooted tree" -- so monitor live logs; if
    # downed-tree recall looks weak, add/swap back "toppled tree". broken tree and
    # broken branch dropped. Bare "tree" is deliberately avoided: it fires on every
    # standing roadside tree (false positives), losing the fallen-state specificity.
    "road_fallen_tree": [
        "fallen branch",
    ],
    # NOTE: road_person detection is disabled for now. To re-enable, restore the
    # entry below plus the person pop/merge in processing.process_frame. Persons
    # stand ABOVE the road plane, so they bypass the depth filter and use a "feet
    # on road" overlap test (see person.py).
    #   "road_person": ["pedestrian"],
}

# Vehicle classes for the optional YOLO vehicle-suppression post-filter
# (--use-yolo): hazard masks contained in a vehicle box are dropped.
VEHICLE_CLASSES = ["car", "truck", "bus", "vehicle", "motorcycle", "bicycle"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_CONFIDENCE_THRESHOLD = 0.3
DEFAULT_ROAD_OVERLAP_RATIO = 0.01
DEFAULT_MIN_ROAD_OVERLAP_PIXELS = 3
DEFAULT_ROAD_EXPAND_PIXELS = 0
DEFAULT_ABSOLUTE_OVERLAP_MAX_AREA = 5000
DEFAULT_MAX_ROAD_COVERAGE_RATIO = 0.60
DEFAULT_MIN_MASK_AREA = 10
DEFAULT_MAX_DETECTIONS_PER_CATEGORY = 10
DEFAULT_DEDUPE_IOU = 0.7
# road_person "feet on road" test (person.py): the bottom band_ratio of a person
# mask's bounding box must overlap the (optionally expanded) road mask by at least
# this many pixels to count as standing on the road.
DEFAULT_PERSON_FOOT_BAND_RATIO = 0.2
DEFAULT_PERSON_MIN_FOOT_OVERLAP_PIXELS = 3
DEFAULT_ROAD_TEMPORAL_FILL_MIN_OVERLAP_RATIO = 0.25
DEFAULT_ROAD_TEMPORAL_FILL_CLOSE_PIXELS = 0
DEFAULT_ROAD_REFRESH_INTERVAL_SECONDS = 10.0
DEFAULT_ROAD_GAP_FILL_PIXELS = 96
DEFAULT_ROAD_GAP_FILL_MIN_RUN_PIXELS = 16
# How the stable road ROI is maintained across periodic refreshes.
#   "replace"    : track the latest good observation (follows camera pan/tilt; never bloats) — default
#   "accumulate" : legacy behaviour — union the fresh ROI into the previous mask (can grow unboundedly)
DEFAULT_ROAD_MASK_MODE = "replace"
# Reject a fresh road observation that covers more than this fraction of the frame
# (almost always SAM3 over-segmenting grass/sky/forest as road). 0 disables the gate.
DEFAULT_ROAD_MAX_MASK_FRAME_RATIO = 0.5
DEFAULT_PROCESS_EVERY_SECONDS = 1.0

# --- Per-object hazard tracking (tracking.py::HazardTracker) ---
# Sampling is time-based (set by --clip-fps for clips, --process-every-seconds
# for files); track lifetime is keyed on elapsed SECONDS, not frame count, so it
# is independent of the sampling interval and feeds dwell-time directly. Defaults
# tuned for a fixed CCTV + static hazards.
# Night SAM3 hazard detection flickers: a static hazard can drop out for 40-150s
# between sightings (verified on out_night_3 cams 03/04). max_age must bridge those
# gaps or one physical hazard re-spawns a new id each time and over-counts unique.
# 300s (5 min) bridged all observed dropouts (replay: cam03 6->1, cam04 over-count->2)
# while a real road hazard persists far longer; staleness is observable via last_seen_ts.
DEFAULT_TRACK_MAX_AGE_SEC = 43200.0         # retire a CONFIRMED hazard track unseen for 12 hours
# Unconfirmed (single-sighting noise) tracks retire much faster so they cannot
# accumulate full-frame masks (~2MB each) over a long run. This lets max_age_sec be
# raised arbitrarily (e.g. 12h) while live-track memory stays bounded by the number
# of REAL confirmed hazards. Effective value is min(this, max_age_sec).
DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC = 300.0
DEFAULT_TRACK_MIN_HITS = 2                # confirm/alert/count a hazard after 2 sightings
DEFAULT_TRACK_IOU_MATCH_THRESHOLD = 0.3   # below within-frame dedupe (0.7): cross-time masks jitter
DEFAULT_TRACK_CENTROID_MATCH_DIST = 50.0  # px fallback link when mask IoU collapses

DEFAULT_STREAM_BUFFER_SIZE = 1
DEFAULT_STREAM_WARMUP_FRAMES = 30
DEFAULT_STREAM_MAX_RECONNECT = 3
DEFAULT_STREAM_FRESH_TIMEOUT = 1.0
DEFAULT_STREAM_OPEN_TIMEOUT_MS = 10000
DEFAULT_STREAM_READ_TIMEOUT_MS = 10000
STREAM_READER_FAILURE_LIMIT = 30

DEFAULT_TILE_MODE = "off"
DEFAULT_TILE_PADDING_RATIO = 0.05
DEFAULT_TILE_MIN_BBOX_PIXELS = 256
DEFAULT_TILE_MAX_COVERAGE_RATIO = 0.65

ROAD_SURFACE_CONFUSION_CATEGORIES = {
    "road_rock",
    "road_soil_or_mud",
    "road_fallen_tree",
}

# Depth consistency filter (spec: docs/superpowers/specs/2026-05-28-depth-consistency-filter-design.md)
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_CONSISTENCY_TOL = 0.15       # 15% relative depth diff at the contact line
DEPTH_NEIGHBOR_RADIUS = 24         # pixels — dilation radius for the neighbor road band
DEPTH_MIN_SAMPLES = 20             # 표본 부족 fallback 기준 (각 영역의 픽셀 수)
DEPTH_BODY_CHECK_MODES = ("always", "phantom_only", "off")
DEPTH_BODY_CHECK_MODE = "phantom_only"
# Off-road body depth is a phantom-mask guard in phantom_only mode.
DEPTH_BODY_REJECT_MAX_ROAD_OVERLAP_RATIO = 0.20
DEPTH_BODY_REJECT_MIN_OFFROAD_RATIO = 0.50

# --- Clip-based realtime pipeline ---
DEFAULT_CLIP_SECONDS = 3.0        # length of each recorded tmp/ clip
DEFAULT_CLIP_FPS = 1.0            # frame extraction + inference rate within a clip
# tmp/ retention is a backlog cushion, NOT a target depth. The consumer is serial
# (~2.6 clip-fps) while 12 cams produce ~12 clip-fps, so a backlog builds and the
# recorder prunes the OLDEST clips once tmp/ exceeds this many -- and an unprocessed
# clip can be pruned before inference. 500 x 3 s = 25 min cushion absorbs bursts;
# under sustained overload clips are still dropped (the real fix is throughput, not a
# bigger cushion). Keep this in the hundreds; small values (e.g. 20 = 60 s) drop
# hazards almost immediately.
DEFAULT_CLIP_RETENTION = 500      # max clips kept in tmp/ (rolling)
DEFAULT_FRAMES_RETENTION = 500   # max per-clip outputs kept in processed/ (rolling)
# A recorded clip shorter than this fraction of clip_seconds is treated as a failed
# (truncated) capture and discarded -- e.g. an RTSP drop a second into a 3 s clip.
MIN_CLIP_DURATION_FRAC = 0.8
# Event clip: seconds of ORIGINAL footage kept before AND after each hazard event (10
# + 10 = a 20 s window), plus its sampling fps -- FIXED, independent of the inference
# clip_fps, so a low clip_fps does not thin out the saved event footage.
DEFAULT_EVENT_WINDOW_SEC = 10.0
DEFAULT_EVENT_CLIP_FPS = 1.0
# How many of a clip's sampled frames are encoded + hazard-decoded in one batched
# GPU forward. Default 1 (per-frame) = the lightest, simplest footprint. Profiling
# showed the image encode is only ~22-30% of per-frame cost; the grounding decode
# dominates (~70-76%) and scales with frames x prompts, so cross-frame batching
# barely moves throughput while multiplying peak VRAM. Measured (9-prompt set,
# truck.jpg; ~3.58 GB of the peak is fixed model weights):
#   B=1 : 195 ms/frame, peak  7.2 GB  <- default (low VRAM, simple)
#   B=6 : 177 ms/frame, peak 25.4 GB  (1.08x for 3.5x VRAM -- not worth it)
#   B=12: OOM on a 32 GB card -> per-frame fallback
# Raising this >1 is opt-in for throughput experiments via --clip-batch-size;
# infer_image_batch falls back to the per-frame path on OOM. The real throughput
# lever is grounding cost (fewer prompts / lower clip_fps), not image batching.
DEFAULT_CLIP_BATCH_SIZE = 1

# --- Frame-change gating (change_gate.py) ---
# Real-time lever for mostly-static CCTV. With --change-gating on, a clip's hazard
# grounding (SAM3 + depth, the ~70-76% GPU bottleneck) is SKIPPED when the road-ROI
# region is unchanged vs the last GROUNDED frame; that frame's filtered detections
# are reused so tracker/temporal still advance (dwell-time keeps counting). The
# change test is a cheap CPU abs-diff on a downscaled, zero-meaned grayscale crop of
# the road ROI -- run on EVERY sampled frame, so a hazard appearing mid-clip is never
# gated away (the GPU is skipped only when ALL the clip's frames are static).
# Defaults are deliberately conservative (err toward grounding) for a hazard system.
DEFAULT_CHANGE_GATE_DELTA = 18           # per-pixel intensity step (0-255) counted as changed
DEFAULT_CHANGE_GATE_RATIO = 0.02         # ground if >= this fraction of ROI pixels changed
DEFAULT_CHANGE_GATE_MIN_CHANGED_PX = 4   # ...OR >= this many ROI px changed (small-object floor)
DEFAULT_CHANGE_GATE_DOWNSCALE = 256      # long-edge px the ROI is shrunk to before diffing
# Heartbeat: force a re-ground after this many seconds fully static, so a slow-onset
# hazard the coarse diff misses is still caught within this bound (worst-case latency).
DEFAULT_CHANGE_GATE_MAX_SKIP_SEC = 20.0
DEFAULT_CHANGE_GATE_MIN_ROI_PX = 32      # common ROI smaller than this -> fail open (ground)
