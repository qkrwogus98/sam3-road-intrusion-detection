from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .constants import (
    DEFAULT_PROCESS_EVERY_SECONDS,
    DEFAULT_STREAM_BUFFER_SIZE,
    DEFAULT_STREAM_FRESH_TIMEOUT,
    DEFAULT_STREAM_MAX_RECONNECT,
    DEFAULT_STREAM_OPEN_TIMEOUT_MS,
    DEFAULT_STREAM_READ_TIMEOUT_MS,
    DEFAULT_STREAM_WARMUP_FRAMES,
    STREAM_READER_FAILURE_LIMIT,
)
from .hazards import TemporalConfirmation
from .processing import process_frame
from .road import RoadMaskState, load_road_mask_cache, resolve_road_mask_cache_path
from .runtime import cv2, ensure_cv2, frame_to_image, image_to_bgr
from .source_utils import (
    load_stream_list,
    mask_stream_label,
    parse_stream_source,
    sanitize_id,
    stream_source_id,
)
from .tracking import HazardTracker, build_hazard_tracker
from .visualization import render_overlay


def set_ffmpeg_capture_options(rtsp_transport: Optional[str]) -> None:
    if rtsp_transport in {"tcp", "udp"}:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{rtsp_transport}"
        )


def capture_params(open_timeout_ms: int, read_timeout_ms: int) -> List[int]:
    params = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC") and open_timeout_ms > 0:
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_ms)])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC") and read_timeout_ms > 0:
        params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout_ms)])
    return params


def make_video_capture(source, api_preference=None, params: Optional[List[int]] = None):
    if api_preference is None:
        return cv2.VideoCapture(source)
    if params:
        try:
            return cv2.VideoCapture(source, api_preference, params)
        except Exception:
            return cv2.VideoCapture(source, api_preference)
    return cv2.VideoCapture(source, api_preference)


def capture_attempts(rtsp_transport: str, fallback_to_default_backend: bool):
    if rtsp_transport == "auto":
        attempts = [("ffmpeg/tcp", cv2.CAP_FFMPEG, "tcp")]
        attempts.append(("ffmpeg/udp", cv2.CAP_FFMPEG, "udp"))
    elif rtsp_transport in {"tcp", "udp"}:
        attempts = [(f"ffmpeg/{rtsp_transport}", cv2.CAP_FFMPEG, rtsp_transport)]
    else:
        attempts = []

    if fallback_to_default_backend:
        attempts.append(("opencv/default", None, None))
    return attempts


def open_capture_source(
    source,
    stream_mode: bool = False,
    rtsp_transport: str = "auto",
    open_timeout_ms: int = DEFAULT_STREAM_OPEN_TIMEOUT_MS,
    read_timeout_ms: int = DEFAULT_STREAM_READ_TIMEOUT_MS,
    fallback_to_default_backend: bool = True,
    source_label: Optional[str] = None,
):
    ensure_cv2()
    if not stream_mode or isinstance(source, int):
        return cv2.VideoCapture(source)

    params = capture_params(open_timeout_ms, read_timeout_ms)
    label = source_label or str(source)
    last_cap = None
    for attempt_label, api_preference, transport in capture_attempts(
        rtsp_transport, fallback_to_default_backend
    ):
        if transport is not None:
            set_ffmpeg_capture_options(transport)
        print(f"[STREAM] Trying {attempt_label}: {label[:80]}", flush=True)
        cap = make_video_capture(source, api_preference, params)
        if cap.isOpened():
            return cap
        cap.release()
        last_cap = cap

    return last_cap if last_cap is not None else cv2.VideoCapture()


class LatestFrameStream:
    """RTSP/webcam reader that keeps only the newest frame.

    This follows the SlowFast IP-camera runtime pattern: FFmpeg capture,
    one-frame buffer, warmup grabs, a background reader that continuously drains
    the stream, and reconnects when fresh frames stop arriving.
    """

    def __init__(
        self,
        source,
        source_label: str,
        warmup_frames: int = DEFAULT_STREAM_WARMUP_FRAMES,
        max_reconnect: int = DEFAULT_STREAM_MAX_RECONNECT,
        fresh_timeout: float = DEFAULT_STREAM_FRESH_TIMEOUT,
        rtsp_transport: str = "auto",
        open_timeout_ms: int = DEFAULT_STREAM_OPEN_TIMEOUT_MS,
        read_timeout_ms: int = DEFAULT_STREAM_READ_TIMEOUT_MS,
        fallback_to_default_backend: bool = True,
    ):
        self.source = source
        self.source_label = source_label
        self.warmup_frames = max(0, int(warmup_frames))
        self.max_reconnect = max(0, int(max_reconnect))
        self.fresh_timeout = max(0.1, float(fresh_timeout))
        self.rtsp_transport = rtsp_transport
        self.open_timeout_ms = max(0, int(open_timeout_ms))
        self.read_timeout_ms = max(0, int(read_timeout_ms))
        self.fallback_to_default_backend = fallback_to_default_backend

        self.cap = None
        self.reader_thread: Optional[threading.Thread] = None
        self.stop_event: Optional[threading.Event] = None
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_seq = 0
        self.last_returned_seq = 0
        self.reader_error = False

    def _open_capture(self):
        if not self.release():
            return None
        print(
            f"[STREAM] Opening persistent connection to "
            f"{self.source_label[:80]}... (latest-frame mode)",
            flush=True,
        )
        cap = open_capture_source(
            self.source,
            stream_mode=True,
            rtsp_transport=self.rtsp_transport,
            open_timeout_ms=self.open_timeout_ms,
            read_timeout_ms=self.read_timeout_ms,
            fallback_to_default_backend=self.fallback_to_default_backend,
            source_label=self.source_label,
        )
        if not cap.isOpened():
            print(f"[STREAM] Could not open stream {self.source_label}", flush=True)
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, DEFAULT_STREAM_BUFFER_SIZE)
        warmup_success = 0
        for _ in range(self.warmup_frames):
            if cap.grab():
                warmup_success += 1

        if self.warmup_frames > 0:
            print(
                f"[STREAM] Warmup complete: "
                f"{warmup_success}/{self.warmup_frames} frames grabbed",
                flush=True,
            )
            if warmup_success == 0:
                cap.release()
                return None

        with self.lock:
            self.cap = cap
        return cap

    def start(self) -> bool:
        cap = self._open_capture()
        if cap is None:
            return False

        with self.lock:
            self.latest_frame = None
            self.latest_seq = 0
            self.last_returned_seq = 0
            self.reader_error = False

        self.stop_event = threading.Event()
        self.reader_thread = threading.Thread(
            target=self._reader_loop,
            daemon=True,
            name="Task2LatestFrameStream",
        )
        self.reader_thread.start()
        print("[STREAM] Reader thread started (latest-frame mode)", flush=True)
        return True

    def _reader_loop(self):
        failures = 0
        stop_event = self.stop_event
        try:
            while stop_event is not None and not stop_event.is_set():
                with self.lock:
                    cap = self.cap
                if cap is None:
                    break
                ret, frame = cap.read()
                if ret and frame is not None:
                    failures = 0
                    with self.lock:
                        self.latest_frame = frame
                        self.latest_seq += 1
                    continue

                failures += 1
                if failures >= STREAM_READER_FAILURE_LIMIT:
                    print(
                        f"[STREAM] Reader failed repeatedly for {self.source_label[:60]}",
                        flush=True,
                    )
                    with self.lock:
                        self.reader_error = True
                    break
                time.sleep(0.02)
        finally:
            with self.lock:
                cap = self.cap
                self.cap = None
            if cap is not None:
                try:
                    cap.release()
                    print("[STREAM] Persistent connection released", flush=True)
                except Exception as exc:
                    print(f"[STREAM] Error releasing connection: {exc}", flush=True)

    def read_fresh(self) -> Optional[np.ndarray]:
        for attempt in range(self.max_reconnect + 1):
            if (
                self.reader_thread is None
                or not self.reader_thread.is_alive()
                or self.cap is None
            ):
                if not self.start():
                    return None

            deadline = time.monotonic() + self.fresh_timeout
            while time.monotonic() < deadline:
                with self.lock:
                    frame = self.latest_frame
                    seq = self.latest_seq
                    reader_error = self.reader_error

                if reader_error:
                    print(
                        f"[STREAM] Reader error "
                        f"(attempt {attempt + 1}/{self.max_reconnect + 1}), "
                        "reconnecting...",
                        flush=True,
                    )
                    if not self.release():
                        return None
                    break

                if frame is not None and seq != self.last_returned_seq:
                    self.last_returned_seq = seq
                    return frame.copy()

                if self.reader_thread is None or not self.reader_thread.is_alive():
                    print(
                        f"[STREAM] Reader stopped "
                        f"(attempt {attempt + 1}/{self.max_reconnect + 1}), "
                        "reconnecting...",
                        flush=True,
                    )
                    if not self.release():
                        return None
                    break

                time.sleep(0.005)
            else:
                print(
                    f"[STREAM] Timed out waiting for a fresh frame "
                    f"(attempt {attempt + 1}/{self.max_reconnect + 1})",
                    flush=True,
                )
                if not self.release():
                    return None

        print("[STREAM] All reconnect attempts failed", flush=True)
        return None

    def release(self) -> bool:
        if self.stop_event is not None:
            self.stop_event.set()
        thread = self.reader_thread
        if (
            thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            join_timeout = max(1.0, (self.read_timeout_ms / 1000.0) + 2.0)
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                print(
                    "[STREAM] Reader thread did not stop before the read timeout; "
                    "leaving capture cleanup to the reader thread.",
                    flush=True,
                )
                with self.lock:
                    self.latest_frame = None
                    self.latest_seq = 0
                    self.last_returned_seq = 0
                    self.reader_error = True
                return False
        self.reader_thread = None
        self.stop_event = None

        with self.lock:
            cap = self.cap
            self.cap = None
        if cap is not None:
            try:
                cap.release()
                print("[STREAM] Persistent connection released", flush=True)
            except Exception as exc:
                print(f"[STREAM] Error releasing connection: {exc}", flush=True)

        with self.lock:
            self.latest_frame = None
            self.latest_seq = 0
            self.last_returned_seq = 0
            self.reader_error = False
        return True


def source_output_id(args) -> str:
    return getattr(args, "source_id", None) or derive_source_id(args)


def frame_output_dir_for_source(args, output_id: str) -> Path:
    return args.output_dir / f"{output_id}_sam3_road_hazard_frames"


def jsonl_path_for_frame_output(overlay_dir: Path, output_id: str) -> Path:
    return overlay_dir / "json" / f"{output_id}_sam3_road_hazard.jsonl"


def stream_args_for_source(args, raw_source: str, index: int):
    stream_args = copy.copy(args)
    stream_args.image = None
    stream_args.image_dir = None
    stream_args.video = None
    stream_args.stream = raw_source
    stream_args.ip = None
    stream_args.ip_file = None

    stream_id = sanitize_id(f"{index:02d}_{stream_source_id(raw_source)}")
    stream_args.source_id = stream_id
    if args.camera_id:
        stream_args.camera_id = sanitize_id(f"{args.camera_id}_{index:02d}")
    else:
        stream_args.camera_id = None

    if args.road_mask_cache:
        cache_root = Path(args.road_mask_cache)
        if cache_root.suffix == ".npz":
            stream_args.road_mask_cache = str(cache_root.parent / f"{stream_id}.npz")
        else:
            stream_args.road_mask_cache = str(cache_root / f"{stream_id}.npz")

    return stream_args


@dataclass
class MultiStreamContext:
    args: object
    source_label: str
    output_id: str
    cap: object
    jsonl_file: object
    output_jsonl: Path
    overlay_dir: Path
    output_video: Optional[Path]
    output_fps: float
    cache_path: Optional[Path]
    road_state: RoadMaskState
    temporal: TemporalConfirmation
    tracker: Optional[HazardTracker] = None
    writer: object = None
    reader: Optional[LatestFrameStream] = None
    cache_loaded: bool = False
    frame_index: int = 0
    processed_frames: int = 0
    failed_reads: int = 0
    reconnects: int = 0
    last_processed_timestamp_sec: Optional[float] = None
    start_monotonic: float = 0.0


def should_process_frame(
    args,
    frame_index: int,
    timestamp_sec: float,
    last_processed_timestamp_sec: Optional[float],
) -> bool:
    if frame_index == 0:
        return True

    if args.frame_step > 0:
        return frame_index % args.frame_step == 0

    if args.process_every_seconds <= 0:
        return True

    if last_processed_timestamp_sec is None:
        return True

    return timestamp_sec - last_processed_timestamp_sec >= args.process_every_seconds


def video_sample_bucket(args, timestamp_sec: float) -> Optional[int]:
    if args.frame_step > 0 or args.process_every_seconds <= 0:
        return None
    return int(max(0.0, timestamp_sec) / float(args.process_every_seconds))


def should_process_video_frame(
    args,
    frame_index: int,
    timestamp_sec: float,
    last_processed_bucket: Optional[int],
    last_processed_timestamp_sec: Optional[float],
) -> Tuple[bool, Optional[int]]:
    sample_bucket = video_sample_bucket(args, timestamp_sec)
    if sample_bucket is None:
        return (
            should_process_frame(
                args,
                frame_index,
                timestamp_sec,
                last_processed_timestamp_sec,
            ),
            None,
        )
    if last_processed_bucket is None or sample_bucket > last_processed_bucket:
        return True, sample_bucket
    return False, sample_bucket


def capture_timestamp_sec(cap, start_monotonic: float) -> float:
    # Live RTSP streams often expose CAP_PROP_POS_MSEC as an encoded stream
    # timeline rather than "seconds since this run started". Use wall time so
    # --process-every-seconds means real elapsed seconds for stream inputs.
    return time.monotonic() - start_monotonic


def normalize_video_duration_sec(duration_sec: float) -> float:
    if duration_sec <= 0:
        return 0.0
    nearest_second = round(duration_sec)
    if nearest_second > 0 and abs(duration_sec - nearest_second) <= 0.05:
        return float(nearest_second)
    return duration_sec


def capture_video_timestamp_sec(
    cap,
    frame_index: int,
    source_fps: float,
    source_duration_sec: float,
    start_monotonic: float,
) -> float:
    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
    if pos_msec > 0:
        timestamp_sec = pos_msec / 1000.0
    elif source_fps > 0:
        timestamp_sec = frame_index / float(source_fps)
    else:
        timestamp_sec = time.monotonic() - start_monotonic

    if source_duration_sec > 0 and timestamp_sec >= source_duration_sec:
        timestamp_sec = max(0.0, source_duration_sec - 1e-6)
    return timestamp_sec


def output_video_path_for_source(args) -> Optional[Path]:
    if args.output_video:
        return Path(args.output_video)
    return None


def frame_overlay_path_for(
    overlay_dir: Path,
    frame_index: int,
    sample_index: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
) -> Path:
    if sample_index is not None and timestamp_sec is not None:
        timestamp_ms = int(round(max(0.0, timestamp_sec) * 1000.0))
        return (
            overlay_dir
            / f"sample_{sample_index:04d}_t{timestamp_ms:08d}ms_frame_{frame_index:08d}.png"
        )
    return overlay_dir / f"frame_{frame_index:08d}.png"


def compute_output_fps(args, source_fps: float) -> float:
    if args.output_fps > 0:
        return float(args.output_fps)
    if args.frame_step > 0 and source_fps > 0:
        return max(source_fps / float(args.frame_step), 0.1)
    if args.process_every_seconds > 0:
        return 1.0 / float(args.process_every_seconds)
    if source_fps > 0:
        return float(source_fps)
    return 10.0


def open_video_writer(path: Path, frame_size: Tuple[int, int], fps: float):
    ensure_cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video writer: {path}")
    return writer


def frame_label(frame_index: int, timestamp_sec: float, result_data) -> str:
    total_hazards = sum(result_data["hazard_counts"].values())
    confirmed = ",".join(result_data["confirmed_hazard_categories"]) or "-"
    unique = result_data.get("unique_hazard_count")
    unique_str = "-" if unique is None else str(unique)
    return (
        f"frame={frame_index} t={timestamp_sec:.2f}s "
        f"hazards={total_hazards} unique={unique_str} confirmed={confirmed}"
    )


def process_latest_frame_stream(
    processor: Sam3Processor,
    args,
    source,
    source_label: str,
    output_id: str,
    yolo_model=None,
    depth_estimator=None,
) -> None:
    output_video = output_video_path_for_source(args)
    overlay_dir = frame_output_dir_for_source(args, output_id)
    output_jsonl = jsonl_path_for_frame_output(overlay_dir, output_id)
    cache_path = resolve_road_mask_cache_path(args, default_root=overlay_dir)
    output_fps = compute_output_fps(args, 0.0)

    reader = LatestFrameStream(
        source=source,
        source_label=source_label,
        warmup_frames=args.stream_warmup_frames,
        max_reconnect=args.stream_max_reconnect,
        fresh_timeout=args.stream_fresh_timeout,
        rtsp_transport=args.rtsp_transport,
        open_timeout_ms=args.stream_open_timeout_ms,
        read_timeout_ms=args.stream_read_timeout_ms,
        fallback_to_default_backend=not args.no_default_backend_fallback,
    )
    if not reader.start():
        raise RuntimeError(f"Failed to open stream source: {source_label}")

    writer = None
    road_state = RoadMaskState()
    temporal = TemporalConfirmation(args.temporal_window, args.temporal_min_hits)
    tracker = build_hazard_tracker(args)
    cache_loaded = False
    frame_index = 0
    processed_frames = 0
    last_processed_timestamp_sec = None
    start_monotonic = time.monotonic()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing frame-level results to {output_jsonl}")
    print(f"Writing sampled-frame overlays to {overlay_dir}")
    if output_video:
        print(f"Writing annotated sampled-frame video to {output_video}")

    try:
        with open(output_jsonl, "w", encoding="utf-8") as jsonl_file:
            while True:
                frame_bgr = reader.read_fresh()
                if frame_bgr is None:
                    break

                timestamp_sec = time.monotonic() - start_monotonic
                should_process = should_process_frame(
                    args,
                    frame_index,
                    timestamp_sec,
                    last_processed_timestamp_sec,
                )

                if should_process:
                    image = frame_to_image(frame_bgr)
                    if (
                        not cache_loaded
                        and not args.force_road_refresh
                        and not getattr(args, "refresh_road_each_sample", False)
                    ):
                        road_state = load_road_mask_cache(
                            cache_path,
                            image.size,
                            frame_index,
                            timestamp_sec,
                        )
                        cache_loaded = True

                    frame_overlay_path = frame_overlay_path_for(
                        overlay_dir,
                        frame_index,
                        sample_index=processed_frames,
                        timestamp_sec=timestamp_sec,
                    )
                    depth_overlay_path = (
                        frame_overlay_path.parent / "depth" / frame_overlay_path.name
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
                        image_path=None,
                        source=source_label,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    label = frame_label(frame_index, timestamp_sec, result_data)
                    overlay = render_overlay(image, road_mask, hazard_results, label)

                    result_data["sample_index"] = processed_frames
                    overlay.save(frame_overlay_path)
                    result_data["visual_path"] = str(frame_overlay_path)
                    if depth_overlay_path.exists():
                        result_data["depth_visual_path"] = str(depth_overlay_path)

                    if output_video:
                        if writer is None:
                            writer = open_video_writer(output_video, overlay.size, output_fps)
                        writer.write(image_to_bgr(overlay))
                        result_data["output_video_path"] = str(output_video)

                    jsonl_file.write(json.dumps(result_data, ensure_ascii=True) + "\n")
                    jsonl_file.flush()

                    processed_frames += 1
                    last_processed_timestamp_sec = timestamp_sec
                    if not args.quiet:
                        print(f"[{output_id}] {label}")

                    if args.display:
                        cv2.imshow("SAM3 Task2 Road Hazard", image_to_bgr(overlay))
                elif args.display:
                    cv2.imshow("SAM3 Task2 Road Hazard", frame_bgr)

                if args.display:
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        break

                frame_index += 1
                if args.max_frames > 0 and frame_index >= args.max_frames:
                    break
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    print(
        f"Finished source={source_label}. "
        f"Read {frame_index} fresh frames, processed {processed_frames} sampled frames."
    )


def open_multi_stream_context(args, raw_source: str, index: int) -> Optional[MultiStreamContext]:
    stream_args = stream_args_for_source(args, raw_source, index)
    source = parse_stream_source(raw_source)
    source_label = mask_stream_label(raw_source)
    output_id = source_output_id(stream_args)

    cap = open_capture_source(
        source,
        stream_mode=True,
        rtsp_transport=args.rtsp_transport,
        open_timeout_ms=args.stream_open_timeout_ms,
        read_timeout_ms=args.stream_read_timeout_ms,
        fallback_to_default_backend=not args.no_default_backend_fallback,
        source_label=source_label,
    )
    if not cap.isOpened():
        print(f"[MULTI] Skipping unavailable stream: {source_label}", flush=True)
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    output_video = output_video_path_for_source(stream_args)
    overlay_dir = frame_output_dir_for_source(args, output_id)
    output_jsonl = jsonl_path_for_frame_output(overlay_dir, output_id)
    cache_path = resolve_road_mask_cache_path(stream_args, default_root=overlay_dir)
    output_fps = compute_output_fps(stream_args, 0.0)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    jsonl_file = open(output_jsonl, "w", encoding="utf-8")

    print(f"[MULTI] {output_id}: {source_label}", flush=True)
    print(f"[MULTI]   results: {output_jsonl}", flush=True)
    print(f"[MULTI]   overlays: {overlay_dir}", flush=True)

    return MultiStreamContext(
        args=stream_args,
        source_label=source_label,
        output_id=output_id,
        cap=cap,
        jsonl_file=jsonl_file,
        output_jsonl=output_jsonl,
        overlay_dir=overlay_dir,
        output_video=output_video,
        output_fps=output_fps,
        cache_path=cache_path,
        road_state=RoadMaskState(),
        temporal=TemporalConfirmation(args.temporal_window, args.temporal_min_hits),
        tracker=build_hazard_tracker(args),
        start_monotonic=time.monotonic(),
    )


def open_multi_latest_stream_context(
    args,
    raw_source: str,
    index: int,
) -> Optional[MultiStreamContext]:
    stream_args = stream_args_for_source(args, raw_source, index)
    source = parse_stream_source(raw_source)
    source_label = mask_stream_label(raw_source)
    output_id = source_output_id(stream_args)

    reader = LatestFrameStream(
        source=source,
        source_label=source_label,
        warmup_frames=args.stream_warmup_frames,
        max_reconnect=args.stream_max_reconnect,
        fresh_timeout=args.stream_fresh_timeout,
        rtsp_transport=args.rtsp_transport,
        open_timeout_ms=args.stream_open_timeout_ms,
        read_timeout_ms=args.stream_read_timeout_ms,
        fallback_to_default_backend=not args.no_default_backend_fallback,
    )
    if not reader.start():
        print(f"[MULTI] Skipping unavailable stream: {source_label}", flush=True)
        return None

    output_video = output_video_path_for_source(stream_args)
    overlay_dir = frame_output_dir_for_source(args, output_id)
    output_jsonl = jsonl_path_for_frame_output(overlay_dir, output_id)
    cache_path = resolve_road_mask_cache_path(stream_args, default_root=overlay_dir)
    output_fps = compute_output_fps(stream_args, 0.0)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    jsonl_file = open(output_jsonl, "w", encoding="utf-8")

    print(f"[MULTI] {output_id}: {source_label}", flush=True)
    print(f"[MULTI]   results: {output_jsonl}", flush=True)
    print(f"[MULTI]   overlays: {overlay_dir}", flush=True)

    return MultiStreamContext(
        args=stream_args,
        source_label=source_label,
        output_id=output_id,
        cap=None,
        reader=reader,
        jsonl_file=jsonl_file,
        output_jsonl=output_jsonl,
        overlay_dir=overlay_dir,
        output_video=output_video,
        output_fps=output_fps,
        cache_path=cache_path,
        road_state=RoadMaskState(),
        temporal=TemporalConfirmation(args.temporal_window, args.temporal_min_hits),
        tracker=build_hazard_tracker(args),
        start_monotonic=time.monotonic(),
    )


def close_multi_stream_context(ctx: MultiStreamContext, args) -> None:
    if ctx.reader is not None:
        ctx.reader.release()
    if ctx.cap is not None:
        try:
            ctx.cap.release()
        except Exception:
            pass
    if ctx.writer is not None:
        ctx.writer.release()
        ctx.writer = None
    try:
        ctx.jsonl_file.close()
    except Exception:
        pass
    print(
        f"[MULTI] Finished {ctx.output_id}. "
        f"Read {ctx.frame_index} frames, processed {ctx.processed_frames} sampled frames.",
        flush=True,
    )


def reconnect_multi_stream_context(ctx: MultiStreamContext, args) -> bool:
    if ctx.reconnects >= args.stream_max_reconnect:
        print(f"[MULTI] Giving up on {ctx.output_id} after repeated read failures.", flush=True)
        return False

    ctx.reconnects += 1
    if ctx.cap is not None:
        try:
            ctx.cap.release()
        except Exception:
            pass

    print(
        f"[MULTI] Reconnecting {ctx.output_id} "
        f"({ctx.reconnects}/{args.stream_max_reconnect})",
        flush=True,
    )
    cap = open_capture_source(
        parse_stream_source(ctx.args.stream),
        stream_mode=True,
        rtsp_transport=args.rtsp_transport,
        open_timeout_ms=args.stream_open_timeout_ms,
        read_timeout_ms=args.stream_read_timeout_ms,
        fallback_to_default_backend=not args.no_default_backend_fallback,
        source_label=ctx.source_label,
    )
    if not cap.isOpened():
        return False

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ctx.cap = cap
    ctx.failed_reads = 0
    return True


def process_multi_stream_frame(
    processor: Sam3Processor,
    ctx: MultiStreamContext,
    frame_bgr,
    yolo_model=None,
    depth_estimator=None,
    timestamp_sec: Optional[float] = None,
) -> None:
    if timestamp_sec is None:
        timestamp_sec = capture_timestamp_sec(ctx.cap, ctx.start_monotonic)
    should_process = should_process_frame(
        ctx.args,
        ctx.frame_index,
        timestamp_sec,
        ctx.last_processed_timestamp_sec,
    )

    if should_process:
        image = frame_to_image(frame_bgr)
        if (
            not ctx.cache_loaded
            and not ctx.args.force_road_refresh
            and not getattr(ctx.args, "refresh_road_each_sample", False)
        ):
            ctx.road_state = load_road_mask_cache(
                ctx.cache_path,
                image.size,
                ctx.frame_index,
                timestamp_sec,
            )
            ctx.cache_loaded = True

        frame_overlay_path = frame_overlay_path_for(
            ctx.overlay_dir,
            ctx.frame_index,
            sample_index=ctx.processed_frames,
            timestamp_sec=timestamp_sec,
        )
        depth_overlay_path = (
            frame_overlay_path.parent / "depth" / frame_overlay_path.name
        )

        result_data, road_mask, hazard_results = process_frame(
            image=image,
            processor=processor,
            args=ctx.args,
            road_state=ctx.road_state,
            temporal=ctx.temporal,
            tracker=ctx.tracker,
            cache_path=ctx.cache_path,
            yolo_model=yolo_model,
            depth_estimator=depth_estimator,
            depth_overlay_path=depth_overlay_path,
            image_path=None,
            source=ctx.source_label,
            frame_index=ctx.frame_index,
            timestamp_sec=timestamp_sec,
        )

        label = frame_label(ctx.frame_index, timestamp_sec, result_data)
        overlay = render_overlay(image, road_mask, hazard_results, label)

        result_data["sample_index"] = ctx.processed_frames
        overlay.save(frame_overlay_path)
        if depth_overlay_path.exists():
            result_data["depth_visual_path"] = str(depth_overlay_path)
        result_data["visual_path"] = str(frame_overlay_path)

        if ctx.output_video:
            if ctx.writer is None:
                ctx.writer = open_video_writer(
                    ctx.output_video,
                    overlay.size,
                    ctx.output_fps,
                )
            ctx.writer.write(image_to_bgr(overlay))
            result_data["output_video_path"] = str(ctx.output_video)

        ctx.jsonl_file.write(json.dumps(result_data, ensure_ascii=True) + "\n")
        ctx.jsonl_file.flush()

        ctx.processed_frames += 1
        ctx.last_processed_timestamp_sec = timestamp_sec
        if not ctx.args.quiet:
            print(f"[{ctx.output_id}] {label}")

        if ctx.args.display:
            cv2.imshow("SAM3 Task2 Multi Road Hazard", image_to_bgr(overlay))
    elif ctx.args.display:
        cv2.imshow("SAM3 Task2 Multi Road Hazard", frame_bgr)

    ctx.frame_index += 1


def process_multi_streams(processor: Sam3Processor, args, yolo_model=None, depth_estimator=None) -> None:
    ensure_cv2()
    sources = load_stream_list(args.ip_file)
    if args.output_video:
        raise ValueError("--output-video is only supported for a single video/stream run.")

    if args.latest_frame_reader:
        print(
            "[MULTI] Latest-frame readers enabled for --ip-file. "
            "Each camera connection will be drained in the background; SAM3 "
            "processing still runs one sampled frame at a time on this process.",
            flush=True,
        )
    if getattr(args, "refresh_road_each_sample", False):
        print(
            "[MULTI] Warning: --refresh-road-each-sample runs the expensive "
            "road ROI prompt set for every sampled frame on every camera. "
            "For fixed CCTV, omit it after the road mask cache is built.",
            flush=True,
        )

    contexts = []
    for index, raw_source in enumerate(sources):
        if args.latest_frame_reader:
            context = open_multi_latest_stream_context(args, raw_source, index)
        else:
            context = open_multi_stream_context(args, raw_source, index)
        if context is not None:
            contexts.append(context)

    if not contexts:
        raise RuntimeError("No stream sources could be opened.")

    print(
        f"[MULTI] Polling {len(contexts)}/{len(sources)} streams with one SAM3 processor.",
        flush=True,
    )
    if args.process_every_seconds > 0 and args.frame_step <= 0:
        print(
            f"[MULTI] Target sampling interval is {args.process_every_seconds:g}s "
            "per stream. Actual processed interval is limited by SAM3 throughput "
            "across all active cameras.",
            flush=True,
        )

    active_contexts = contexts
    try:
        while active_contexts:
            next_contexts = []
            for ctx in active_contexts:
                if args.max_frames > 0 and ctx.frame_index >= args.max_frames:
                    close_multi_stream_context(ctx, args)
                    continue

                if ctx.reader is not None:
                    timestamp_sec = capture_timestamp_sec(None, ctx.start_monotonic)
                    if not should_process_frame(
                        ctx.args,
                        ctx.frame_index,
                        timestamp_sec,
                        ctx.last_processed_timestamp_sec,
                    ):
                        next_contexts.append(ctx)
                        continue

                    frame_bgr = ctx.reader.read_fresh()
                    if frame_bgr is None:
                        close_multi_stream_context(ctx, args)
                        continue

                    ctx.frame_index = max(
                        ctx.frame_index,
                        ctx.reader.last_returned_seq - 1,
                    )
                    timestamp_sec = capture_timestamp_sec(None, ctx.start_monotonic)
                    process_multi_stream_frame(
                        processor=processor,
                        ctx=ctx,
                        frame_bgr=frame_bgr,
                        yolo_model=yolo_model,
                        depth_estimator=depth_estimator,
                        timestamp_sec=timestamp_sec,
                    )
                    next_contexts.append(ctx)
                    continue

                ok, frame_bgr = ctx.cap.read()
                if not ok:
                    ctx.failed_reads += 1
                    if ctx.failed_reads >= STREAM_READER_FAILURE_LIMIT:
                        if reconnect_multi_stream_context(ctx, args):
                            next_contexts.append(ctx)
                        else:
                            close_multi_stream_context(ctx, args)
                    else:
                        next_contexts.append(ctx)
                    continue

                ctx.failed_reads = 0
                process_multi_stream_frame(
                    processor=processor,
                    ctx=ctx,
                    frame_bgr=frame_bgr,
                    yolo_model=yolo_model,
                    depth_estimator=depth_estimator,
                )
                next_contexts.append(ctx)

            active_contexts = next_contexts
            if args.display:
                key = cv2.waitKey(1) & 0xFF
                if key in {ord("q"), 27}:
                    break
            time.sleep(0.001)
    finally:
        for ctx in active_contexts:
            close_multi_stream_context(ctx, args)
        if args.display:
            cv2.destroyAllWindows()


def process_video_or_stream(processor: Sam3Processor, args, yolo_model=None, depth_estimator=None) -> None:
    ensure_cv2()

    # Consume mode: no recording. An external capturer fills <output>/<cam>/tmp/;
    # we just run the SAM3 consumer over those clips (Jetson Thor deployment).
    if getattr(args, "consume_clips", False):
        from .clip_consumer import run_consume_pipeline
        run_consume_pipeline(args, processor,
                             depth_estimator=depth_estimator, yolo_model=yolo_model)
        return

    # Clip-based replace mode: any live source (ip-file, ip, stream) records
    # rolling clips and processes them per camera. Imported locally to avoid a
    # circular import (clip_consumer imports open_video_writer/open_capture_source
    # from this module).
    if getattr(args, "ip_file", None):
        from .clip_consumer import run_clip_pipeline
        from .source_utils import load_stream_list
        sources = load_stream_list(args.ip_file)
        run_clip_pipeline(args, sources, processor,
                          depth_estimator=depth_estimator, yolo_model=yolo_model)
        return
    stream_arg = args.stream or args.ip
    if stream_arg:
        from .clip_consumer import run_clip_pipeline
        run_clip_pipeline(args, [stream_arg], processor,
                          depth_estimator=depth_estimator, yolo_model=yolo_model)
        return

    # Local video-file path (unchanged legacy behaviour).
    source = args.video
    source_label = args.video
    output_id = source_output_id(args)

    output_video = output_video_path_for_source(args)
    overlay_dir = frame_output_dir_for_source(args, output_id)
    output_jsonl = jsonl_path_for_frame_output(overlay_dir, output_id)
    cache_path = resolve_road_mask_cache_path(args, default_root=overlay_dir)

    cap = open_capture_source(
        source,
        stream_mode=bool(stream_arg),
        rtsp_transport=args.rtsp_transport,
        open_timeout_ms=args.stream_open_timeout_ms,
        read_timeout_ms=args.stream_read_timeout_ms,
        fallback_to_default_backend=not args.no_default_backend_fallback,
        source_label=source_label,
    )
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video/stream source: {source_label}")

    if stream_arg:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    source_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    source_duration_sec = (
        normalize_video_duration_sec(source_frame_count / source_fps)
        if args.video and source_fps > 0 and source_frame_count > 0
        else 0.0
    )
    output_fps = compute_output_fps(args, source_fps)
    writer = None
    road_state = RoadMaskState()
    temporal = TemporalConfirmation(args.temporal_window, args.temporal_min_hits)
    tracker = build_hazard_tracker(args)
    cache_loaded = False
    frame_index = 0
    processed_frames = 0
    last_processed_bucket: Optional[int] = None
    last_processed_timestamp_sec = None
    start_monotonic = time.monotonic()

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing frame-level results to {output_jsonl}")
    print(f"Writing sampled-frame overlays to {overlay_dir}")
    if args.video and args.frame_step <= 0 and args.process_every_seconds > 0:
        expected_samples = (
            math.ceil(source_duration_sec / args.process_every_seconds)
            if source_duration_sec > 0
            else None
        )
        if expected_samples is not None:
            print(
                f"Sampling video every {args.process_every_seconds:g}s "
                f"(duration {source_duration_sec:.2f}s, expected {expected_samples} frames)"
            )
        else:
            print(f"Sampling video every {args.process_every_seconds:g}s")
    if output_video:
        print(f"Writing annotated sampled-frame video to {output_video}")

    try:
        with open(output_jsonl, "w", encoding="utf-8") as jsonl_file:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if args.video:
                    timestamp_sec = capture_video_timestamp_sec(
                        cap,
                        frame_index,
                        source_fps,
                        source_duration_sec,
                        start_monotonic,
                    )
                    should_process, sample_bucket = should_process_video_frame(
                        args,
                        frame_index,
                        timestamp_sec,
                        last_processed_bucket,
                        last_processed_timestamp_sec,
                    )
                else:
                    timestamp_sec = capture_timestamp_sec(cap, start_monotonic)
                    should_process = should_process_frame(
                        args,
                        frame_index,
                        timestamp_sec,
                        last_processed_timestamp_sec,
                    )
                    sample_bucket = None

                if should_process:
                    image = frame_to_image(frame_bgr)
                    if (
                        not cache_loaded
                        and not args.force_road_refresh
                        and not getattr(args, "refresh_road_each_sample", False)
                    ):
                        road_state = load_road_mask_cache(
                            cache_path,
                            image.size,
                            frame_index,
                            timestamp_sec,
                        )
                        cache_loaded = True

                    frame_overlay_path = frame_overlay_path_for(
                        overlay_dir,
                        frame_index,
                        sample_index=processed_frames,
                        timestamp_sec=timestamp_sec,
                    )
                    depth_overlay_path = (
                        frame_overlay_path.parent / "depth" / frame_overlay_path.name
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
                        image_path=None,
                        source=source_label,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )

                    label = frame_label(frame_index, timestamp_sec, result_data)
                    overlay = render_overlay(image, road_mask, hazard_results, label)

                    result_data["sample_index"] = processed_frames
                    if sample_bucket is not None:
                        result_data["sample_bucket"] = sample_bucket
                    overlay.save(frame_overlay_path)
                    result_data["visual_path"] = str(frame_overlay_path)
                    if depth_overlay_path.exists():
                        result_data["depth_visual_path"] = str(depth_overlay_path)

                    if output_video:
                        if writer is None:
                            writer = open_video_writer(output_video, overlay.size, output_fps)
                        writer.write(image_to_bgr(overlay))
                        result_data["output_video_path"] = str(output_video)

                    jsonl_file.write(json.dumps(result_data, ensure_ascii=True) + "\n")
                    jsonl_file.flush()

                    processed_frames += 1
                    if sample_bucket is not None:
                        last_processed_bucket = sample_bucket
                    last_processed_timestamp_sec = timestamp_sec
                    if not args.quiet:
                        print(f"[{output_id}] {label}")

                    if args.display:
                        cv2.imshow("SAM3 Task2 Road Hazard", image_to_bgr(overlay))
                elif args.display:
                    cv2.imshow("SAM3 Task2 Road Hazard", frame_bgr)

                if args.display:
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        break

                frame_index += 1
                if args.max_frames > 0 and frame_index >= args.max_frames:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    print(
        f"Finished source={source_label}. "
        f"Read {frame_index} frames, processed {processed_frames} sampled frames."
    )


def preflight_stream_source(args) -> None:
    stream_arg = args.stream or args.ip
    stream_args = load_stream_list(args.ip_file) if getattr(args, "ip_file", None) else []
    if (not stream_arg and not stream_args) or args.skip_stream_preflight:
        return

    ensure_cv2()
    sources = stream_args or [stream_arg]
    opened_count = 0
    for raw_source in sources:
        source = parse_stream_source(raw_source)
        source_label = mask_stream_label(raw_source)
        print(f"[STREAM] Preflight open check: {source_label}", flush=True)
        cap = open_capture_source(
            source,
            stream_mode=True,
            rtsp_transport=args.rtsp_transport,
            open_timeout_ms=args.stream_open_timeout_ms,
            read_timeout_ms=args.stream_read_timeout_ms,
            fallback_to_default_backend=not args.no_default_backend_fallback,
            source_label=source_label,
        )
        try:
            if cap.isOpened():
                opened_count += 1
                print("[STREAM] Preflight open OK", flush=True)
            elif len(sources) == 1:
                raise RuntimeError(
                    "Failed to open stream before loading SAM3. Check the RTSP URL, "
                    "camera/network reachability, credentials, and port forwarding. "
                    "You can also try --rtsp-transport udp or --rtsp-transport tcp."
                )
            else:
                print(f"[STREAM] Preflight open failed: {source_label}", flush=True)
        finally:
            cap.release()

    if len(sources) > 1 and opened_count == 0:
        raise RuntimeError("Failed to open any stream before loading SAM3.")
