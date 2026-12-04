# scripts/task2_road_hazard_lib/clip_consumer.py
"""Consumer side of the clip pipeline: select clips, process them, emit outputs."""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import os
import shutil
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .video import open_video_writer
from .clip_paths import clip_stem, CameraPaths, camera_paths
from .clip_extract import decode_frames_strided
from .clip_recorder import ClipRecorder
from .event_log import EventLog
from .hazards import TemporalConfirmation
from .event_clip import EventRecorder
from .gpu_batcher import GpuBatcher
from .change_gate import ChangeGateState
from .processing import process_clip_frames
from .retention import prune_to_recent
from .road import RoadMaskState
from .timing import append_timing_row, get_timing, reset_timing, stage
from .runtime import frame_to_image, image_to_bgr, infer_image_batch
from .source_utils import mask_stream_label, sanitize_id, stream_source_id
from .tracking import build_hazard_tracker
from .visualization import render_overlay


MAX_CLIP_RETRIES = 3  # transient PRE-inference failures (grounding/batcher) get
                      # retried this many times before a clip is given up.

_KST = timezone(timedelta(hours=9))  # Korea Standard Time (UTC+9, no DST)


def _kst_now() -> str:
    """Wall-clock start time stamped in KST regardless of the host's timezone."""
    return datetime.now(_KST).strftime("%Y-%m-%d %H:%M:%S KST")


class _ClipSaveError(Exception):
    """Raised when a clip's render/save/commit fails AFTER inference already mutated
    per-camera state (tracker/temporal/road). Such a clip must NOT be re-inferred (it
    would double-update state); the drain loop gives up on it instead of retrying."""


def parse_clip_dt(stem: str) -> datetime:
    """Parse a clip stem into a datetime.

    Two on-disk naming schemes are accepted, because tmp/ may be filled either by
    our own recorder or by a co-located collaborator's blackbox:
      * our recorder      -> 'YYYYMMDD_HHMMSS_mmm'  (mmm = milliseconds)
      * collaborator tmp/ -> '<unix_epoch>'         e.g. '1780984732.328'
        (blackbox chunk start time, written as f"{time.time():.3f}.mp4")

    Both shapes sort chronologically by filename, so FIFO select_next_clip is
    unaffected; only this parse needs to understand each. An unparseable stem
    raises ValueError, which the drain loop catches and skips.
    """
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S_%f")
    except ValueError:
        # Epoch-float fallback. localtime to mirror the collaborator's _format_ts;
        # the only consumer of this is a relative ±window, so tz is immaterial.
        return datetime.fromtimestamp(float(stem))


def select_next_clip(tmp_dir, processed: Iterable[str],
                     done_dir=None) -> Optional[Path]:
    """Return the oldest unprocessed completed *.mp4 in tmp_dir (FIFO).

    Oldest = lowest (lexicographically first) filename, since capture-time names
    sort chronologically. FIFO drains the backlog in capture order so no clip is
    skipped -- the opposite of the old newest-first policy, which stayed fresh by
    abandoning the backlog (and thus only ever covered a fraction of clips).

    A clip counts as already done when its stem is in ``processed`` (the in-run
    guard) OR a ``done_dir/<stem>.done`` marker file already exists. The latter is
    durable across restarts, so a resumed run never re-infers a clip it already
    finished -- only genuinely new clips get picked up.

    Half-written clips staged under a hidden ``tmp/.partial/`` sub-directory are
    excluded because ``glob("*.mp4")`` is non-recursive.
    """
    tmp_dir = Path(tmp_dir)
    if not tmp_dir.is_dir():
        return None
    processed = set(processed)
    done_dir = Path(done_dir) if done_dir is not None else None

    def is_done(stem: str) -> bool:
        if stem in processed:
            return True
        return done_dir is not None and (done_dir / f"{stem}.done").exists()

    candidates = sorted(
        p for p in tmp_dir.glob("*.mp4") if not is_done(p.stem)
    )
    return candidates[0] if candidates else None


def assemble_clip_video(bgr_frames: List[np.ndarray], out_path, fps: float) -> Optional[Path]:
    """Write the given BGR frames to an mp4 at out_path. Returns None if no frames."""
    if not bgr_frames:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = bgr_frames[0].shape[:2]
    writer = open_video_writer(out_path, (w, h), fps)
    try:
        for frame in bgr_frames:
            writer.write(frame)
    finally:
        writer.release()
    return out_path


class FrameDecodeCache:
    """Thread-safe pop-on-consume cache of decoded clip frames.

    A background prefetch thread decodes each camera's next-up clip into this cache
    while the GPU is busy on the current clip, so ``process_clip``'s decode stage is
    a hit (instant) instead of a serial CPU/IO stall before every GPU forward. Keyed
    by the clip's path string; ``pop`` removes on consume so memory stays bounded.
    """

    def __init__(self, maxsize: int = 32):
        self._d: "OrderedDict[str, list]" = OrderedDict()
        self._lock = threading.Lock()
        self._max = max(1, int(maxsize))

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._d

    def put(self, key: str, frames: list) -> None:
        with self._lock:
            if key in self._d:
                return
            self._d[key] = frames
            while len(self._d) > self._max:
                self._d.popitem(last=False)  # evict oldest (FIFO) if over budget

    def pop(self, key: str):
        with self._lock:
            return self._d.pop(key, None)


def _prefetch_loop(runtimes_getter: Callable[[], list], target_fps: float,
                   cache: "FrameDecodeCache", stop_event: threading.Event) -> None:
    """Decode each camera's next-up clip into ``cache`` ahead of the GPU loop.

    Peek-only: uses the same ``select_next_clip`` the consumer does but never claims
    a clip, so the worst case is decoding a clip the consumer also decodes inline
    (harmless) -- never skipping one. With N cameras round-robined, each camera's
    next clip is decoded during the OTHER cameras' GPU time, hiding the decode tail.
    """
    while not stop_event.is_set():
        did = False
        for rt in runtimes_getter():
            if stop_event.is_set():
                break
            # Snapshot `processed` under the per-camera lock: a worker thread may be
            # mutating it concurrently, and iterating a set mid-mutation raises
            # "Set changed size during iteration" (would kill this prefetch thread).
            with rt.proc_lock:
                processed_snapshot = set(rt.processed)
            clip = select_next_clip(rt.paths.tmp, processed_snapshot,
                                    done_dir=rt.paths.processed)
            if clip is None:
                continue
            key = str(clip)
            if cache.has(key):
                continue
            try:
                phase = getattr(rt, "sample_phase", 0)
                clip_epoch = parse_clip_dt(Path(clip).stem).timestamp()
                frames, new_phase = decode_frames_strided(clip, clip_epoch, phase, target_fps)
            except Exception:
                continue  # a bad clip surfaces (and is logged) on the inline path
            # (frames, used_phase, new_phase): process_clip reuses this only if its
            # current phase still equals used_phase (per-camera serial keeps them in step).
            cache.put(key, (frames, phase, new_phase))
            did = True
        if not did:
            stop_event.wait(0.05)  # nothing new to prefetch -> back off briefly


def process_clip(
    clip_path,
    camera_paths,
    *,
    target_fps: float,
    frames_retention: int,
    clip_processor: Callable[[list], list],
    render_fn: Callable[..., Any] = render_overlay,
    event_log=None,
    events=None,
    frame_cache: Optional["FrameDecodeCache"] = None,
    sample_phase: int = 0,
) -> Dict[str, Any]:
    """Extract a clip's frames, run detection, render the hazard frames' overlays, and
    feed them to an optional EventRecorder.

    ``clip_processor`` takes ``[(image, frame_index, timestamp_sec, depth_path), ...]``
    and returns ``[(result_data, road_mask, hazard_results), ...]`` in capture order.
    Frames are sampled by :func:`decode_frames_strided` (cross-clip frame stride; the
    carried ``sample_phase`` is returned as ``next_phase``).

    Outputs are written FLAT (no per-clip sub-folders). ``processed/`` keeps only the
    *problem* frames: an overlay JPEG ``processed/<stem>_<frame>.jpg`` (road
    segmentation + hazard masks/boxes + track ids) is written for each frame that has
    a hazard. A clean clip writes no JPEG. Either way a ``processed/<stem>.done``
    marker file is written last as the durable "already inferred" signal for
    select_next_clip across restarts. JPEGs are staged in a hidden sibling and moved
    in only after every render succeeds, then the marker is written, so a failure
    mid-loop leaves no marker (the clip is retried).

    Per-event clips are cut by ``events`` (an EventRecorder): only HAZARD frames are
    rendered + fed (clean frames are skipped entirely), each opening/extending one
    event whose detection still + ±window ORIGINAL-footage clip land under
    ``events/<event_ts>/``. ``events.flush_ready()`` finalizes events whose post-window
    footage has landed in tmp/ (keyed on newest-on-disk). Depth is the upstream on-road filter
    (saved flat to ``depth/<stem>_<frame>.png``), so a surviving hazard is already
    depth-confirmed on-road.
    """
    clip_path = Path(clip_path)
    stem = clip_stem(clip_path)
    clip_epoch = parse_clip_dt(stem).timestamp()

    # Per-clip stage timing: decode / sam3 (in the clip processor) / depth (ditto) /
    # render are accumulated on this thread and written to <camera>/log/timing.csv.
    reset_timing()
    t_total = time.perf_counter()

    with stage("decode"):
        # A prefetch thread may have already decoded this clip while the GPU was busy
        # on the prior one (consume mode). The cache entry is (frames, used_phase,
        # new_phase); reuse it only if it was decoded at OUR current stride phase,
        # else decode inline. Cross-clip frame stride carries `sample_phase`.
        cached = frame_cache.pop(str(clip_path)) if frame_cache is not None else None
        if cached is not None and cached[1] == sample_phase:
            raw_frames, _, next_phase = cached
        else:
            raw_frames, next_phase = decode_frames_strided(
                clip_path, clip_epoch, sample_phase, target_fps)
        # Decode the per-frame inputs first, then run the whole clip with the GPU work
        # (encode + road/hazard decode) batched across frames. The CPU tail still runs
        # per frame in capture order inside the clip processor, so stateful road/tracker
        # updates are unchanged -- only the GPU forwards are amortized.
        frames_meta = []
        for i, (frame_name, frame_bgr, abs_ts) in enumerate(raw_frames):
            image = frame_to_image(frame_bgr)
            timestamp_sec = abs_ts  # capture time of the strided frame
            depth_path = camera_paths.depth / f"{stem}_{frame_name}.png"
            frames_meta.append((frame_name, image, i, timestamp_sec, depth_path))

    # First pass: GPU inference (encode + road/hazard grounding + depth filter), all
    # timed inside the clip processor under the "sam3"/"depth" stages.
    records: List[Tuple[Any, Any, Dict[str, list], str, float]] = []
    hazard_frames = 0

    results = clip_processor(
        [(image, i, timestamp_sec, depth_path)
         for (_, image, i, timestamp_sec, depth_path) in frames_meta]
    )

    log_entries: List[tuple] = []  # buffered; written only after a successful commit
    for (frame_name, image, _i, timestamp_sec, _depth_path), (
        result_data, road_mask, hazard_results
    ) in zip(frames_meta, results):
        records.append((image, road_mask, hazard_results, frame_name, timestamp_sec))
        if any(dets for dets in hazard_results.values()):
            hazard_frames += 1

        if event_log is not None:
            tracking_summary = {
                "new_track_ids": result_data.get("new_hazard_track_ids", []),
                "active_tracks": result_data.get("active_tracks", []),
            }
            capture_dt = datetime.fromtimestamp(timestamp_sec)
            log_entries.append((capture_dt, stem, frame_name, result_data,
                                hazard_results, tracking_summary))

    # Second pass: render ONLY the hazard frames -> write their FLAT overlay JPEGs
    # (processed/<stem>_<frame>.jpg) and hand each to the EventRecorder, which opens an
    # event (detection still + ±window ORIGINAL clip from tmp/). Clean frames are
    # skipped entirely (the event clip comes from raw tmp/, not rendered frames).
    # JPEGs are staged in a hidden sibling and moved in only after every render
    # succeeds; the processed/<stem>.done marker is written last, so a failure mid-loop
    # leaves no marker and nothing leaked into processed/ (the clip is retried, and the
    # EventRecorder is fed only on the committed path).
    done_marker = camera_paths.processed / f"{stem}.done"
    flushed_before = len(events.flushed) if events is not None else 0
    staging = camera_paths.processed / f".staging_{stem}"
    shutil.rmtree(staging, ignore_errors=True)  # clear a crashed leftover
    staging.mkdir(parents=True, exist_ok=True)
    fed: List[Tuple[float, Any, bool]] = []
    saved_names: List[str] = []
    try:
        with stage("render"):
            for image, road_mask, hazard_results, rstem, timestamp_sec in records:
                is_hazard = any(dets for dets in hazard_results.values())
                if not is_hazard:
                    continue  # only hazard frames need rendering (still + opening an event)
                overlay = render_fn(image, road_mask, hazard_results, f"{stem} {rstem}")
                name = f"{stem}_{rstem}.jpg"
                overlay.save(staging / name, quality=90)
                saved_names.append(name)
                if events is not None:
                    fed.append((timestamp_sec, image_to_bgr(overlay), True))
        # Commit: move the hazard JPEGs flat into processed/, then drop the markers.
        # depth/<stem>.done mirrors processed/<stem>.done so depth/ has a per-clip
        # completion record even when a clean clip (no hazard) wrote no depth PNG.
        for name in saved_names:
            os.replace(staging / name, camera_paths.processed / name)
        (camera_paths.depth / f"{stem}.done").write_bytes(b"")
        done_marker.write_bytes(b"")
    except BaseException as exc:
        shutil.rmtree(staging, ignore_errors=True)
        # A render/save/commit failure happens AFTER inference mutated per-camera state,
        # so re-inferring would double-update it. Tag the failure so the drain loop gives
        # up on this clip instead of retrying. (KeyboardInterrupt etc. re-raise as-is.)
        if isinstance(exc, Exception):
            raise _ClipSaveError(str(exc)) from exc
        raise
    shutil.rmtree(staging, ignore_errors=True)  # success: drop the emptied staging dir
    saved_frames = len(saved_names)

    # Side effects run ONLY after the clip committed, so a retried/abandoned clip is not
    # double-counted: advance the EventRecorder and flush the buffered event log.
    if events is not None:
        for ts, bgr, is_hazard in fed:
            events.add_frame(ts, bgr, is_hazard)
        # Finalize any event whose ±window footage has now landed in tmp/.
        events.flush_ready()
    if event_log is not None:
        for entry in log_entries:
            event_log.log_frame(*entry)

    # Bound processed/ growth: keep the most recent markers + hazard JPEGs by name
    # (capture-time names sort chronologically, so the oldest are pruned first).
    prune_to_recent(camera_paths.processed, frames_retention, suffix=".done")
    prune_to_recent(camera_paths.processed, frames_retention, suffix=".jpg")

    # Per-clip stage timing -> <camera>/log/timing.csv (one row per clip). "other" is
    # the untimed CPU tail (frame grouping, tracking, road logic, event feed, I/O).
    total_ms = (time.perf_counter() - t_total) * 1000.0
    t = get_timing()
    timing_row = {
        "clip": stem, "frames": len(raw_frames), "hazard_frames": hazard_frames,
        "total_ms": round(total_ms, 1),
        "decode_ms": round(t.get("decode", 0.0), 1),
        "sam3_ms": round(t.get("sam3", 0.0), 1),
        "depth_ms": round(t.get("depth", 0.0), 1),
        "render_ms": round(t.get("render", 0.0), 1),
        "other_ms": round(total_ms - t.get("decode", 0.0) - t.get("sam3", 0.0)
                          - t.get("depth", 0.0) - t.get("render", 0.0), 1),
    }
    append_timing_row(camera_paths.log / "timing.csv", timing_row)

    new_events = events.flushed[flushed_before:] if events is not None else []
    return {"clip": stem, "frames": len(raw_frames),
            "hazard_frames": hazard_frames, "saved_frames": saved_frames,
            "processed_dir": str(camera_paths.processed), "timing_ms": timing_row,
            "events": [str(v) for v in new_events], "next_phase": next_phase}


@dataclass
class CameraRuntime:
    source: str
    label: str
    camera_id: str
    paths: CameraPaths
    road_state: RoadMaskState
    temporal: TemporalConfirmation
    tracker: object
    cache_path: Path
    event_log: EventLog
    clip_processor: object
    events: EventRecorder
    recorder: object = None  # None in consume mode (external capturer fills tmp/)
    gate_state: object = None  # ChangeGateState for --change-gating (observability)
    sample_phase: int = 0  # running frame count mod stride, carried across clips for
    # cross-clip frame-stride sampling (decode_frames_strided); per-camera serial -> safe
    processed: set = field(default_factory=set)
    failures: dict = field(default_factory=dict)  # clip stem -> failed-attempt count
    given_up: set = field(default_factory=set)    # clips abandoned after MAX_CLIP_RETRIES
    proc_lock: object = field(default_factory=threading.Lock)  # guards `processed`
    # mutations vs the prefetch thread's snapshot read (else: Set changed size during iter)


class _GpuLockedDepth:
    """Wrap a depth estimator so its GPU ``infer`` serializes on the shared one-GPU
    lock (concurrent-camera mode); everything else (``release``, attrs) passes
    through. Depth is sparse (hazard frames only), so serializing it against the
    batcher's grounding is fine."""

    def __init__(self, estimator, gpu_lock):
        self._est = estimator
        self._lock = gpu_lock

    def infer(self, *a, **k):
        with self._lock:
            return self._est.infer(*a, **k)

    def __getattr__(self, name):
        return getattr(self._est, name)


def _make_clip_processor(processor, args, runtime_state, depth_estimator, yolo_model,
                         label, grounder=None):
    """Bind process_clip_frames() (GPU work batched) to one camera's mutable state.

    ``grounder`` (concurrent-camera mode) is the central GpuBatcher.infer; when set,
    the GPU forward is routed through it to coalesce this camera's frames with other
    cameras' same-prompt frames. All road/finalize logic is unchanged."""
    def _run_clip(frame_inputs):
        return process_clip_frames(
            frame_inputs,
            processor=processor,
            args=args,
            road_state=runtime_state["road_state"],
            temporal=runtime_state["temporal"],
            tracker=runtime_state["tracker"],
            cache_path=runtime_state["cache_path"],
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
            source=label,
            grounder=grounder,
            gate_state=runtime_state.get("gate_state"),
        )
    return _run_clip


def _make_runtime(args, *, source, camera_id, label, paths, processor,
                  depth_estimator, yolo_model, recorder, grounder=None) -> CameraRuntime:
    """Build one camera's mutable runtime (road/temporal/tracker/events + the
    bound clip processor). ``recorder`` is a ClipRecorder in live mode or None in
    consume mode (an external capturer fills tmp/). ``grounder`` (concurrent mode)
    routes this camera's GPU forward through the shared central batcher."""
    road_state = RoadMaskState()
    temporal = TemporalConfirmation(args.temporal_window, args.temporal_min_hits)
    tracker = build_hazard_tracker(args)
    cache_path = paths.road_masks / f"{camera_id}.npz"
    gate_state = ChangeGateState()
    state = {"road_state": road_state, "temporal": temporal,
             "tracker": tracker, "cache_path": cache_path, "gate_state": gate_state}
    clip_processor = _make_clip_processor(
        processor, args, state, depth_estimator, yolo_model, label, grounder=grounder
    )
    window = float(getattr(args, "event_window_sec", 10.0))
    # Event clip is a FIXED 1 fps record (independent of the inference clip_fps), so a
    # low clip_fps (e.g. 0.2 for real-time) does not thin out the saved event footage.
    event_fps = float(getattr(args, "event_clip_fps", 1.0))
    events = EventRecorder(
        paths.events, paths.tmp, pre_sec=window, post_sec=window, fps=event_fps,
        retention=args.frames_retention,  # bound events/ growth (was videos/ retention)
    )
    return CameraRuntime(
        source=source, label=label, camera_id=camera_id, paths=paths,
        road_state=road_state, temporal=temporal, tracker=tracker,
        cache_path=cache_path, event_log=EventLog(paths.log),
        clip_processor=clip_processor, events=events, recorder=recorder,
        gate_state=gate_state,
    )


def build_camera_runtimes(args, sources, output_root, processor,
                          depth_estimator, yolo_model, grounder=None) -> List[CameraRuntime]:
    runtimes: List[CameraRuntime] = []
    for raw in sources:
        camera_id = sanitize_id(stream_source_id(raw))
        label = mask_stream_label(raw)
        paths = camera_paths(output_root, camera_id,
                             namespace=getattr(args, "output_namespace", ""))
        paths.mkdirs()
        recorder = ClipRecorder(
            raw, paths, clip_seconds=args.clip_seconds,
            retention=args.clip_retention, rtsp_transport=args.rtsp_transport,
            open_timeout_ms=args.stream_open_timeout_ms,
            read_timeout_ms=args.stream_read_timeout_ms, source_label=label,
        )
        runtimes.append(_make_runtime(
            args, source=raw, camera_id=camera_id, label=label, paths=paths,
            processor=processor, depth_estimator=depth_estimator,
            yolo_model=yolo_model, recorder=recorder, grounder=grounder,
        ))
    return runtimes


def discover_consume_cameras(output_root) -> List[str]:
    """Camera ids = sub-folders of output_root that already contain a tmp/ dir.

    In consume mode the external capturer creates ``<output>/<camera_id>/tmp/`` and
    drops clips there; we never record. Re-scanned each loop so a camera that appears
    later is picked up automatically.
    """
    root = Path(output_root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and (p / "tmp").is_dir())


def build_consume_runtime(args, camera_id, output_root, processor,
                          depth_estimator, yolo_model, grounder=None) -> CameraRuntime:
    """Build a recorder-less runtime for a camera whose tmp/ is filled externally."""
    paths = camera_paths(output_root, camera_id,
                         namespace=getattr(args, "output_namespace", ""))
    paths.mkdirs()  # tmp/ already exists; ensure <ns>/{processed,videos,...} exist
    return _make_runtime(
        args, source=camera_id, camera_id=camera_id, label=camera_id, paths=paths,
        processor=processor, depth_estimator=depth_estimator,
        yolo_model=yolo_model, recorder=None, grounder=grounder,
    )


def _drain_camera(rt: CameraRuntime, args, frame_cache=None, sem=None) -> bool:
    """Process one pending clip for a camera (shared by live + consume loops).

    Returns True if a clip was handled this call, False if none was pending. One bad
    clip logs and is skipped so the round-robin keeps draining other cameras.
    ``frame_cache`` (consume mode) lets the decode stage reuse a prefetched decode.
    ``sem`` (concurrent mode) caps how many cameras run process_clip at once.

    A clip is claimed (added to ``rt.processed``) before processing so peers don't
    re-pick it, but a TRANSIENT failure (OOM, batcher-forward error, save fail)
    discards the claim so the clip is retried -- up to MAX_CLIP_RETRIES, after which
    it is given up (no .done marker is written either way, so a restart still retries).
    """
    with rt.proc_lock:
        clip = select_next_clip(rt.paths.tmp, rt.processed, done_dir=rt.paths.processed)
        if clip is not None:
            rt.processed.add(clip.stem)  # claim under the lock vs the prefetch snapshot
    if clip is None:
        # Idle: still finalize pending events whose ±window footage has landed in tmp/
        # (so the last/idle event is not deferred to shutdown).
        if rt.events is not None:
            rt.events.flush_ready()
        return False
    try:
        if sem is not None:
            sem.acquire()
        try:
            summary = process_clip(
                clip, rt.paths, target_fps=args.clip_fps,
                frames_retention=args.frames_retention,
                clip_processor=rt.clip_processor,
                event_log=rt.event_log, events=rt.events,
                frame_cache=frame_cache, sample_phase=rt.sample_phase,
            )
        finally:
            if sem is not None:
                sem.release()
        rt.failures.pop(clip.stem, None)  # success -> clear any prior failure count
        rt.sample_phase = summary.get("next_phase", rt.sample_phase)  # advance stride
        # An event finalizes ~window seconds after its hazard (waits for the post-side
        # footage), so report whenever this clip had a hazard OR finished an event clip.
        ev = summary.get("events") or []
        if (summary["hazard_frames"] or ev) and not args.quiet:
            t = summary.get("timing_ms") or {}
            timing = (f" | {t.get('total_ms')}ms (dec {t.get('decode_ms')}"
                      f" / sam3 {t.get('sam3_ms')} / depth {t.get('depth_ms')}"
                      f" / render {t.get('render_ms')})") if t else ""
            print(f"[CLIP] {rt.camera_id} {summary['clip']}: "
                  f"{summary['hazard_frames']} hazard frame(s), "
                  f"{summary['saved_frames']} overlay(s)"
                  + (f" -> {len(ev)} event clip(s) {ev}"
                     if ev else "")
                  + timing)
    except _ClipSaveError as exc:
        # State was already updated (inference succeeded); re-inferring would double it.
        # Give up on this clip without retry -- no .done was written, so a fresh RESTART
        # still retries it from clean state, but not within this run.
        rt.given_up.add(clip.stem)
        print(f"[CLIP] save failed for {clip.name} ({rt.camera_id}); not re-inferring "
              f"(state already updated): {exc}", flush=True)
    except Exception as exc:  # pre-inference failure (grounding/batcher): state is clean
        n = rt.failures.get(clip.stem, 0) + 1
        rt.failures[clip.stem] = n
        if n <= MAX_CLIP_RETRIES:
            with rt.proc_lock:
                rt.processed.discard(clip.stem)  # un-claim -> retried on a later pass
            print(f"[CLIP] error processing {clip.name} for {rt.camera_id} "
                  f"(retry {n}/{MAX_CLIP_RETRIES}): {exc}", flush=True)
        else:
            rt.given_up.add(clip.stem)  # never retried again (no .done either)
            print(f"[CLIP] giving up on {clip.name} for {rt.camera_id} "
                  f"after {n} failures: {exc}", flush=True)
    # Prune the in-run processed set, but ALWAYS keep given_up stems in it -- they have
    # no .done marker, so dropping them would let select_next_clip re-pick (and re-fail)
    # a poison clip forever.
    if len(rt.processed) > args.clip_retention * 2:
        with rt.proc_lock:
            rt.processed = set(sorted(rt.processed)[-args.clip_retention:]) | rt.given_up
    return True


def run_clip_pipeline(args, sources, processor, depth_estimator=None,
                      yolo_model=None) -> None:
    """Live mode: record each RTSP source into its tmp/ and consume the clips.

    --camera-workers 1 (default) = serial round-robin. --camera-workers N (>1) = one
    worker thread per camera draining concurrently, with the central GpuBatcher
    coalescing same-prompt frames ACROSS cameras (same machinery as consume mode).
    Decode prefetch overlaps decode with the GPU forward in both modes.
    """
    n_workers = max(1, int(getattr(args, "camera_workers", 1)))
    batcher, grounder, cam_depth, gpu_sem = _setup_batcher(args, processor, depth_estimator)
    runtimes = build_camera_runtimes(
        args, sources, args.output_dir, processor, cam_depth, yolo_model, grounder=grounder
    )
    stop_event = threading.Event()

    # recorders: RTSP -> <cam>/tmp/
    rec_threads = []
    for rt in runtimes:
        t = threading.Thread(target=rt.recorder.run, args=(stop_event,), daemon=True)
        t.start()
        rec_threads.append(t)

    # decode prefetch (both modes): decode the next clip while the GPU works
    prefetch_on = getattr(args, "decode_prefetch", True)
    frame_cache = FrameDecodeCache(maxsize=32) if prefetch_on else None
    prefetch_thread = None
    if prefetch_on:
        prefetch_thread = threading.Thread(
            target=_prefetch_loop, args=(lambda: runtimes, args.clip_fps,
                                         frame_cache, stop_event),
            daemon=True, name="decode-prefetch")
        prefetch_thread.start()

    print(f"[CLIP] started {_kst_now()}", flush=True)
    print(f"[CLIP] Recording {len(runtimes)} camera(s); "
          f"{'concurrent' if n_workers > 1 else 'serial'} consumer started. Ctrl-C to stop.")
    workers = []
    try:
        if n_workers > 1:
            for rt in runtimes:
                t = threading.Thread(target=_camera_worker,
                                     args=(rt, args, frame_cache, stop_event, gpu_sem),
                                     daemon=True, name=f"cam-{rt.camera_id}")
                t.start()
                workers.append(t)
            beat = _make_heartbeat(batcher, args, gpu_sem, n_workers, lambda: runtimes)
            t_last = time.monotonic()
            while not stop_event.is_set():
                t_last = beat(t_last)
                stop_event.wait(2.0)
        else:
            while True:  # serial round-robin (default)
                did_work = False
                for rt in runtimes:
                    did_work |= _drain_camera(rt, args, frame_cache=frame_cache)
                if not did_work:
                    time.sleep(0.2)
    except KeyboardInterrupt:
        print("[CLIP] stopping...", flush=True)
    finally:
        stop_event.set()
        for t in workers:
            t.join(timeout=15.0)  # let each worker finish its in-flight clip
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=2.0)
        _emit_batcher_summary(batcher, lambda: runtimes)
        if batcher is not None:
            batcher.close()  # after workers, so none blocks on a dead batcher
        # Drain recorder threads before interpreter teardown: a daemon thread
        # interrupted mid-FFmpeg read can segfault during exit. Each recorder
        # finishes its current clip, then sees stop_event and returns.
        for t in rec_threads:
            t.join(timeout=args.clip_seconds + 5.0)
        for rt in runtimes:
            rt.events.close()  # flush any pending event clips (best-effort)
            rt.event_log.close()


def _setup_batcher(args, processor, depth_estimator):
    """Concurrent mode (--camera-workers > 1): build the central GpuBatcher + grounder
    callback + lock-wrapped depth + an in-flight Semaphore. Shared by consume and live.
    Returns (batcher, grounder, depth_for_cameras, gpu_sem); (None, None, depth, None)
    when serial."""
    n_workers = max(1, int(getattr(args, "camera_workers", 1)))
    if n_workers <= 1:
        return None, None, depth_estimator, None
    if getattr(args, "tile_mode", "off") == "roi":
        raise ValueError(
            "--camera-workers > 1 is incompatible with --tile-mode roi: the ROI path "
            "bypasses the central batcher and would call the shared SAM3 processor from "
            "multiple threads. Use --camera-workers 1 with ROI, or drop --tile-mode roi."
        )
    batcher = GpuBatcher(
        lambda imgs, prompts: infer_image_batch(processor, imgs, prompts),
        gpu_batch_size=int(getattr(args, "gpu_batch_size", 4)),
        wait_ms=float(getattr(args, "gpu_batch_wait_ms", 30.0)),
    )
    gpu_sem = threading.Semaphore(n_workers)
    cam_depth = (_GpuLockedDepth(depth_estimator, batcher.gpu_lock)
                 if depth_estimator is not None else None)
    print(f"[CONSUME] concurrent cameras ON (max {n_workers} in-flight, "
          f"gpu_batch_size {getattr(args, 'gpu_batch_size', 4)}, "
          f"wait {getattr(args, 'gpu_batch_wait_ms', 30.0)}ms)", flush=True)
    return batcher, batcher.infer, cam_depth, gpu_sem


def _gate_stats_str(runtimes_fn) -> str:
    """ '' unless --change-gating skipped frames; else a ' gated=G/T (P% skipped)'
    suffix summing every camera's gate_state. Reads plain int counters written by the
    per-camera worker threads -- a slightly stale value in a stats line is harmless."""
    if runtimes_fn is None:
        return ""
    gated = grounded = 0
    for rt in runtimes_fn():
        gs = getattr(rt, "gate_state", None)
        if gs is not None:
            gated += int(gs.gated_count)
            grounded += int(gs.grounded_count)
    total = gated + grounded
    if total == 0:
        return ""
    return f" gated={gated}/{total} ({100.0 * gated / total:.0f}% skipped)"


def _make_heartbeat(batcher, args, gpu_sem, n_workers, runtimes_fn=None):
    """Return a closure beat(t_last)->t_last that prints a live [STATS] batcher line at
    most every --stats-interval-sec seconds (0 disables). When --change-gating is on,
    the line also reports the share of frames skipped via the change gate."""
    stats_every = float(getattr(args, "stats_interval_sec", 15.0))

    def beat(t_last: float) -> float:
        if batcher is None or stats_every <= 0:
            return t_last
        now = time.monotonic()
        if now - t_last < stats_every:
            return t_last
        s = batcher.stats()
        in_flight = n_workers - (gpu_sem._value if gpu_sem else 0)
        print(f"[STATS] forwards={s['forwards']} images={s['images']} "
              f"mean_batch={s['mean_batch']:.2f} fwd_mean={s['fwd_mean_ms']:.0f}ms "
              f"queue_wait={s['queue_wait_mean_ms']:.0f}ms failed={s['failed_forwards']} "
              f"in_flight={in_flight}{_gate_stats_str(runtimes_fn)}", flush=True)
        return now

    return beat


def _emit_batcher_summary(batcher, runtimes_fn=None) -> None:
    if batcher is not None:
        s = batcher.stats()
        print(f"[CONSUME] batcher: {s['forwards']} forwards, {s['images']} images, "
              f"mean_batch {s['mean_batch']:.2f}, max_batch {s['max_batch']}, "
              f"fwd_mean {s['fwd_mean_ms']:.0f}ms, queue_wait {s['queue_wait_mean_ms']:.0f}ms, "
              f"failed {s['failed_forwards']}, sizes {s['batch_hist']}", flush=True)
    gate = _gate_stats_str(runtimes_fn)
    if gate:
        print(f"[CONSUME] change-gate:{gate}", flush=True)


def _camera_worker(rt: CameraRuntime, args, frame_cache, stop_event: threading.Event,
                   sem=None) -> None:
    """One camera's drain loop (concurrent mode). Processes its tmp/ clips in order;
    different cameras run in parallel threads sharing the GPU via the central batcher.
    ``sem`` caps how many cameras are inside process_clip at once. Idles briefly when
    its tmp/ has nothing new. A clip's own errors are already swallowed inside
    _drain_camera, so this thread never dies on one bad clip."""
    while not stop_event.is_set():
        try:
            did = _drain_camera(rt, args, frame_cache=frame_cache, sem=sem)
        except Exception as exc:  # defensive: keep the worker alive
            print(f"[CLIP] worker error {rt.camera_id}: {exc}", flush=True)
            did = False
        if not did:
            stop_event.wait(0.3)  # this camera idle; back off without busy-spinning


def run_consume_pipeline(args, processor, depth_estimator=None,
                         yolo_model=None) -> None:
    """Consume mode: no recording. Watch output_dir for cameras whose tmp/ is filled
    by an external capturer (e.g. on Jetson Thor) and run the same round-robin SAM3
    consumer over the clips already on disk.

    Cameras are auto-discovered each loop (a folder under output_dir with a tmp/),
    so a camera that starts producing clips later is picked up without a restart.
    Already-inferred clips are skipped via the durable processed/<stem>/ marker, so
    re-running over an existing output_dir resumes instead of reprocessing.
    """
    output_root = args.output_dir
    runtimes: Dict[str, CameraRuntime] = {}
    runtimes_lock = threading.Lock()
    print(f"[CONSUME] started {_kst_now()}", flush=True)
    print(f"[CONSUME] watching {output_root} for externally captured clips "
          f"(no recording). Ctrl-C to stop.")

    def _snapshot() -> List[CameraRuntime]:
        with runtimes_lock:
            return list(runtimes.values())

    stop_event = threading.Event()

    # Async decode prefetch: a background thread decodes each camera's next clip while
    # the GPU works on the current one, so the per-clip decode stage is a cache hit
    # instead of a serial CPU/IO stall before every forward. Disable with
    # --no-decode-prefetch (then decode runs inline as before).
    prefetch_on = getattr(args, "decode_prefetch", True)
    frame_cache = FrameDecodeCache(maxsize=32) if prefetch_on else None
    prefetch_thread: Optional[threading.Thread] = None
    if prefetch_on:
        prefetch_thread = threading.Thread(
            target=_prefetch_loop,
            args=(_snapshot, args.clip_fps, frame_cache, stop_event),
            daemon=True, name="decode-prefetch",
        )
        prefetch_thread.start()
        print("[CONSUME] decode prefetch ON", flush=True)

    # Concurrent multi-camera mode (--camera-workers > 1): one worker thread per camera
    # drains its tmp/ in parallel; a single central GpuBatcher coalesces same-prompt
    # frames ACROSS cameras into GPU forwards of <= gpu_batch_size (VRAM-bounded, so
    # pooling 12 cameras does NOT mean a batch of 12). --camera-workers 1 (default) keeps
    # the verified serial round-robin.
    n_workers = max(1, int(getattr(args, "camera_workers", 1)))
    batcher, grounder, cam_depth, gpu_sem = _setup_batcher(args, processor, depth_estimator)
    workers: Dict[str, threading.Thread] = {}

    def _spawn(camera_id: str) -> None:
        rt = build_consume_runtime(args, camera_id, output_root, processor,
                                   cam_depth, yolo_model, grounder=grounder)
        with runtimes_lock:
            runtimes[camera_id] = rt
        print(f"[CONSUME] camera added: {camera_id}", flush=True)
        if n_workers > 1:
            t = threading.Thread(target=_camera_worker,
                                 args=(rt, args, frame_cache, stop_event, gpu_sem),
                                 daemon=True, name=f"cam-{camera_id}")
            t.start()
            workers[camera_id] = t

    beat = _make_heartbeat(batcher, args, gpu_sem, n_workers, _snapshot)

    try:
        if n_workers > 1:
            # Main thread only discovers + spawns workers; workers do the draining.
            t_last = time.monotonic()
            while not stop_event.is_set():
                for camera_id in discover_consume_cameras(output_root):
                    if camera_id not in runtimes:
                        _spawn(camera_id)
                t_last = beat(t_last)
                stop_event.wait(2.0)  # rediscover for late-starting cameras
        else:
            while True:  # serial round-robin (default, verified)
                for camera_id in discover_consume_cameras(output_root):
                    if camera_id not in runtimes:
                        _spawn(camera_id)
                did_work = False
                for rt in _snapshot():
                    did_work |= _drain_camera(rt, args, frame_cache=frame_cache)
                if not did_work:
                    time.sleep(0.5)  # idle: external capturer hasn't dropped new clips
    except KeyboardInterrupt:
        print("[CONSUME] stopping...", flush=True)
    finally:
        stop_event.set()
        for t in workers.values():
            t.join(timeout=15.0)  # let each worker finish its in-flight clip
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=2.0)
        _emit_batcher_summary(batcher, _snapshot)  # coalescing (mean_batch>1) + gate skip%
        if batcher is not None:
            batcher.close()  # after workers, so no worker blocks on a dead batcher
        for rt in _snapshot():
            rt.events.close()  # flush any pending event clips (best-effort)
            rt.event_log.close()
