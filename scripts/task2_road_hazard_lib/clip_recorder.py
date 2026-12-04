# scripts/task2_road_hazard_lib/clip_recorder.py
"""Per-camera recorder: RTSP/source -> rolling clips in tmp/ via ffmpeg."""
from __future__ import annotations

import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from .clip_paths import clip_filename
from .constants import MIN_CLIP_DURATION_FRAC
from .retention import prune_to_recent

_FFMPEG_TIMEOUT_MARGIN = 8.0   # seconds added to clip_seconds before killing ffmpeg
_MIN_CLIP_BYTES = 1024         # smaller output => treat as a failed/empty recording


def _probe_duration_sec(path) -> Optional[float]:
    """Return the container duration in seconds via ffprobe, or None if unknown."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=10.0,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    try:
        return float(out.stdout.strip())
    except (TypeError, ValueError):
        return None


class ClipRecorder:
    """Records fixed-length clips from one source into the camera's tmp/ folder.

    Uses ffmpeg stream-copy (``-t <clip_seconds> -c copy``) so each clip keeps the
    camera's native frame timing (no re-encode, no injected freeze/stretch) and is
    at most ``clip_seconds`` long. Robust to flaky RTSP via ffmpeg's demuxer plus a
    hard subprocess timeout. The in-progress clip is staged under ``tmp/.partial/``
    and atomically renamed into ``tmp/`` on success so consumers never see a
    half-written clip.
    """

    def __init__(self, source, camera_paths, *, clip_seconds: float = 10.0,
                 retention: int = 1000, fps_hint: Optional[float] = None,
                 rtsp_transport: str = "tcp", open_timeout_ms: int = 10000,
                 read_timeout_ms: int = 10000, source_label: Optional[str] = None,
                 min_duration_frac: float = MIN_CLIP_DURATION_FRAC):
        self.source = source
        self.paths = camera_paths
        self.clip_seconds = float(clip_seconds)
        self.retention = int(retention)
        self.min_duration_frac = float(min_duration_frac)
        self.fps_hint = fps_hint
        self.rtsp_transport = rtsp_transport
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.source_label = source_label or str(source)

    def _ffmpeg_cmd(self, out_path) -> List[str]:
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
        src = str(self.source)
        if src.lower().startswith("rtsp://"):
            transport = self.rtsp_transport if self.rtsp_transport in ("tcp", "udp") else "tcp"
            cmd += ["-rtsp_transport", transport]
        cmd += [
            "-i", src,
            "-t", str(self.clip_seconds),
            "-c", "copy", "-an", "-y", str(out_path),
        ]
        return cmd

    def record_one_clip(self, now: Optional[datetime] = None) -> Optional[Path]:
        """Record one ~clip_seconds clip via ffmpeg; return its path or None.

        Returns None on ffmpeg failure, timeout, or an empty/too-small output.
        """
        stamp = now or datetime.now()
        final_path = self.paths.tmp / clip_filename(stamp)
        staging_dir = self.paths.tmp / ".partial"
        staging_dir.mkdir(parents=True, exist_ok=True)
        # Sweep stale partials left by a prior crash/kill (one recorder per camera).
        for stale in staging_dir.glob("*.mp4"):
            stale.unlink(missing_ok=True)
        part_path = staging_dir / final_path.name
        try:
            subprocess.run(
                self._ffmpeg_cmd(part_path),
                capture_output=True,
                timeout=self.clip_seconds + _FFMPEG_TIMEOUT_MARGIN,
            )
        except subprocess.TimeoutExpired:
            part_path.unlink(missing_ok=True)
            return None
        if not part_path.exists() or part_path.stat().st_size < _MIN_CLIP_BYTES:
            part_path.unlink(missing_ok=True)
            return None
        # Drop truncated captures (e.g. an RTSP drop a second into a 3 s clip): a
        # stream-copy clip shorter than min_duration_frac x clip_seconds is treated
        # as a failed recording so consumers only ever see full-length clips. If
        # ffprobe can't read a duration we keep the clip (fail open; the byte gate
        # already removed empties).
        min_dur = self.min_duration_frac * self.clip_seconds
        if min_dur > 0:
            duration = _probe_duration_sec(part_path)
            if duration is not None and duration < min_dur:
                part_path.unlink(missing_ok=True)
                return None
        part_path.replace(final_path)
        prune_to_recent(self.paths.tmp, self.retention, suffix=".mp4")
        return final_path

    def run(self, stop_event) -> None:
        """Record clips back-to-back until stop_event is set."""
        while not stop_event.is_set():
            out = self.record_one_clip()
            if out is None:
                time.sleep(1.0)  # source unavailable; brief backoff before retry
