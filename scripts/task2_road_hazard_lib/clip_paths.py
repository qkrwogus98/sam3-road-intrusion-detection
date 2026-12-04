# scripts/task2_road_hazard_lib/clip_paths.py
"""Per-camera output folder layout for the clip-based hazard pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CLIP_SUFFIX = ".mp4"


def clip_filename(dt: datetime) -> str:
    """Capture-time clip filename: YYYYMMDD_HHMMSS_mmm.mp4 (mmm = milliseconds)."""
    return dt.strftime("%Y%m%d_%H%M%S_") + f"{dt.microsecond // 1000:03d}" + CLIP_SUFFIX


def clip_stem(clip_path) -> str:
    """Clip identifier without directory or extension."""
    return Path(clip_path).stem


@dataclass(frozen=True)
class CameraPaths:
    root: Path
    tmp: Path
    processed: Path
    events: Path
    depth: Path
    road_masks: Path
    log: Path

    def mkdirs(self) -> None:
        for d in (self.root, self.tmp, self.processed, self.events,
                  self.depth, self.road_masks, self.log):
            d.mkdir(parents=True, exist_ok=True)


def camera_paths(output_root, camera_id: str, namespace: str = "") -> CameraPaths:
    """Per-camera paths. ``tmp/`` is the SHARED input (read clips dropped by the
    capturer) and is never namespaced. The five OUTPUT folders nest under an optional
    ``namespace`` sub-directory so our outputs never collide with a co-located
    capturer's own folders (e.g. on Jetson Thor, where a collaborator's app already
    writes ``<camera>/{tmp,detected,vehicles,depth,...}``). With ``namespace=""``
    (default) the outputs sit directly under ``<camera>/`` (standalone layout)."""
    root = Path(output_root) / camera_id
    out = root / namespace if namespace else root
    return CameraPaths(
        root=root,
        # `tmp/` = SHARED input clips (capturer-filled), NOT namespaced.
        tmp=root / "tmp",
        # `<out>/processed/` holds FLAT outputs (no per-clip sub-folders): a
        # `<stem>.done` marker file per finished clip (the durable "already inferred"
        # signal for select_next_clip, survives restarts) plus `<stem>_<frame>.jpg`
        # overlay JPEGs for hazard frames only.
        processed=out / "processed",
        # `<out>/events/<event_ts>/` holds one folder per hazard event: a detection
        # still `<event_ts>.jpg` + a ±window 1fps ORIGINAL-footage clip `<event_ts>.mp4`.
        events=out / "events",
        depth=out / "depth",
        road_masks=out / "road_masks",
        log=out / "log",
    )
