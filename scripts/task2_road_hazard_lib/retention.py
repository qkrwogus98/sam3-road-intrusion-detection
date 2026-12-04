# scripts/task2_road_hazard_lib/retention.py
"""Rolling-window retention for clip and frame folders."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List


def prune_to_recent(directory, keep: int, *, dirs: bool = False,
                    suffix: str = "") -> List[Path]:
    """Keep only the `keep` most-recent entries in `directory`; delete the rest.

    Entries are ordered by name ascending (capture-time filenames sort
    chronologically), so the oldest names are removed first. Returns the list of
    deleted paths. With `dirs=True`, prunes sub-directories; otherwise prunes
    files whose name ends with `suffix` (empty suffix = all files). A
    non-positive `keep` disables pruning.
    """
    directory = Path(directory)
    if keep <= 0 or not directory.is_dir():
        return []
    if dirs:
        entries = sorted(p for p in directory.iterdir() if p.is_dir())
    else:
        entries = sorted(
            p for p in directory.iterdir()
            if p.is_file() and (not suffix or p.name.endswith(suffix))
        )
    if len(entries) <= keep:
        return []
    victims = entries[: len(entries) - keep]
    for v in victims:
        if v.is_dir():
            shutil.rmtree(v, ignore_errors=True)
        else:
            v.unlink(missing_ok=True)
    return victims
