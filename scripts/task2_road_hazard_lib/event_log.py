# scripts/task2_road_hazard_lib/event_log.py
"""Append-only event log: human-readable events.log + machine detections.jsonl."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def format_event_line(capture_dt, clip_stem: str, frame_name: str, category: str,
                      score: float, box, track_id: Optional[int], status: str,
                      dwell_sec: Optional[float]) -> str:
    """Render one human-readable events.log line."""
    ts = capture_dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{capture_dt.microsecond // 1000:03d}"
    box_str = "[" + ",".join(str(int(float(v))) for v in box) + "]"
    dwell_str = "n/a" if dwell_sec is None else f"{dwell_sec:.1f}s"
    tid = "?" if track_id is None else str(track_id)
    return (f"{ts} | clip={clip_stem} frame={frame_name} | "
            f"{category} score={score:.2f} bbox={box_str} | "
            f"track_id={tid} {status} dwell={dwell_str}")


def iter_detection_events(
    hazard_results: Dict[str, List[Dict[str, Any]]],
    tracking_summary: Optional[Dict[str, Any]],
) -> List[Tuple[str, Dict[str, Any], str, Optional[float]]]:
    """Return (category, detection, status, dwell_sec) for every detection.

    status is "NEW" if the detection's track_id was newly confirmed this frame
    (present in tracking_summary["new_track_ids"]), else "SEEN".
    """
    summary = tracking_summary or {}
    new_ids = set(summary.get("new_track_ids", []))
    dwell_by_id = {
        t.get("track_id"): t.get("dwell_sec")
        for t in summary.get("active_tracks", [])
    }
    events: List[Tuple[str, Dict[str, Any], str, Optional[float]]] = []
    for category, dets in hazard_results.items():
        for det in dets:
            tid = det.get("track_id")
            status = "NEW" if tid in new_ids else "SEEN"
            events.append((category, det, status, dwell_by_id.get(tid)))
    return events


class EventLog:
    """Owns the two append-only log files for one camera."""

    def __init__(self, log_dir):
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self._events = open(log_dir / "events.log", "a", encoding="utf-8")
        self._jsonl = open(log_dir / "detections.jsonl", "a", encoding="utf-8")

    def log_frame(self, capture_dt, clip_stem: str, frame_name: str,
                  result_data: Dict[str, Any],
                  hazard_results: Dict[str, List[Dict[str, Any]]],
                  tracking_summary: Optional[Dict[str, Any]]) -> None:
        self._jsonl.write(json.dumps(result_data, ensure_ascii=True) + "\n")
        self._jsonl.flush()
        for category, det, status, dwell in iter_detection_events(
            hazard_results, tracking_summary
        ):
            line = format_event_line(
                capture_dt, clip_stem, frame_name, category,
                float(det.get("score", 0.0)), det.get("box", [0, 0, 0, 0]),
                det.get("track_id"), status, dwell,
            )
            self._events.write(line + "\n")
        self._events.flush()

    def close(self) -> None:
        self._events.close()
        self._jsonl.close()
