# scripts/task2_road_hazard_lib/timing.py
"""Per-clip stage timing: a thread-local accumulator + CSV sink.

``process_clip`` calls :func:`reset_timing` once per clip, the pipeline wraps its
cost centres in ``with stage("decode" | "sam3" | "depth" | "render"): ...``, and the
accumulated milliseconds are read back with :func:`get_timing` and appended to
``<camera>/log/timing.csv``. Thread-local so the single-threaded GPU consumer's
measurements never mix with recorder threads (which don't time anything). If a stage
runs without a preceding ``reset_timing`` (e.g. a unit test calling the pipeline
directly), ``stage`` is a no-op, so timing never affects behaviour.
"""
from __future__ import annotations

import csv
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict

_local = threading.local()


def reset_timing() -> None:
    """Start a fresh per-clip accumulator on this thread."""
    _local.stages = {}


@contextmanager
def stage(name: str):
    """Accumulate the wall time (ms) of the wrapped block under ``name``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        stages = getattr(_local, "stages", None)
        if stages is not None:  # inert when no reset_timing() preceded (e.g. tests)
            stages[name] = stages.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0


def get_timing() -> Dict[str, float]:
    """Return a copy of this thread's accumulated stage milliseconds."""
    return dict(getattr(_local, "stages", None) or {})


_CSV_FIELDS = ["clip", "frames", "hazard_frames", "total_ms",
               "decode_ms", "sam3_ms", "depth_ms", "render_ms", "other_ms"]


def append_timing_row(csv_path, row: Dict) -> None:
    """Append one per-clip timing row to ``csv_path`` (writing a header once)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
