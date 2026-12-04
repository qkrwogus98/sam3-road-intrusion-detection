"""Per-object persistent ID tracking for road hazards (tracking-by-detection).

Bolts a lightweight association layer onto the existing per-frame SAM3 detector
so that the same physical hazard keeps a stable ``track_id`` across sampled
frames. Tuned for a FIXED CCTV + STATIC hazards + time-based sampling (default
10s): no motion model (predicted position = last position), association by mask
IoU (with a centroid-distance fallback), and a lifetime measured in elapsed
SECONDS so it is independent of the sampling cadence and feeds dwell-time
directly.

References (see plan): SORT (arXiv:1602.00763), ByteTrack (arXiv:2110.06864),
OC-SORT (arXiv:2203.14360); mask-as-association-cue: McByte (arXiv:2409.14220).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from .constants import (
    DEFAULT_TRACK_CENTROID_MATCH_DIST,
    DEFAULT_TRACK_IOU_MATCH_THRESHOLD,
    DEFAULT_TRACK_MAX_AGE_SEC,
    DEFAULT_TRACK_MIN_HITS,
    DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC,
)
from .geometry import mask_iou


def _centroid(box) -> Tuple[float, float]:
    x0, y0, x1, y1 = box
    return ((float(x0) + float(x1)) / 2.0, (float(y0) + float(y1)) / 2.0)


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


@dataclass
class _Track:
    id: int
    category: str
    last_box: List[float]
    last_centroid: Tuple[float, float]
    last_mask: Any                 # boolean HxW numpy array of the last sighting
    first_seen_ts: float
    last_seen_ts: float
    hit_count: int
    alerted: bool                  # True once it has been counted/alerted (dedup)
    confirmed: bool                # True once hit_count >= min_hits


class HazardTracker:
    """Assigns persistent ``track_id`` to hazard detections across frames.

    One instance per stream/camera (mirror ``TemporalConfirmation`` /
    ``RoadMaskState`` lifecycle — never share a tracker across cameras).
    """

    def __init__(
        self,
        max_age_sec: float,
        min_hits: int,
        iou_match_threshold: float,
        centroid_match_dist: float,
        unconfirmed_max_age_sec: float = DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC,
    ):
        self.max_age_sec = float(max_age_sec)
        self.min_hits = max(1, int(min_hits))
        self.iou_match_threshold = float(iou_match_threshold)
        self.centroid_match_dist = float(centroid_match_dist)
        # Unconfirmed (noise) tracks retire at the smaller of the two ages, so they
        # never outlive a confirmed track and never accumulate masks over a long run.
        self.unconfirmed_max_age_sec = min(float(unconfirmed_max_age_sec), self.max_age_sec)

        self._tracks: Dict[int, _Track] = {}
        self._unique_count: Dict[str, int] = {}        # category -> count of confirmed tracks ever seen
        self._next_id: int = 1
        self._frame_counter: int = 0                   # fallback "clock" when timestamps are absent
        self._last_ts: Optional[float] = None          # monotonic guard for source timestamps

    # ------------------------------------------------------------------ helpers
    def _safe_iou(self, mask_a, mask_b) -> float:
        """mask_iou with a shape guard: differing frame sizes -> no match."""
        if mask_a is None or mask_b is None or mask_a.shape != mask_b.shape:
            return 0.0
        return mask_iou(mask_a, mask_b)

    def _absorb(self, track: _Track, det: Dict[str, Any], now: float) -> None:
        """Update an existing track with a newly matched detection."""
        track.last_mask = det["mask"]
        track.last_box = det["box"]
        track.last_centroid = _centroid(det["box"])
        track.last_seen_ts = now
        track.hit_count += 1
        if not track.confirmed and track.hit_count >= self.min_hits:
            track.confirmed = True

    def _spawn(self, category: str, det: Dict[str, Any], now: float) -> _Track:
        """Create a brand-new track for an unmatched detection."""
        tid = self._next_id
        self._next_id += 1
        track = _Track(
            id=tid,
            category=category,
            last_box=det["box"],
            last_centroid=_centroid(det["box"]),
            last_mask=det["mask"],
            first_seen_ts=now,
            last_seen_ts=now,
            hit_count=1,
            alerted=False,
            confirmed=(self.min_hits <= 1),
        )
        self._tracks[tid] = track
        return track

    # --------------------------------------------------------------- ★ 학습 기여 지점
    def _match_by_iou(
        self,
        dets: List[Dict[str, Any]],
        live: List[_Track],
    ) -> Tuple[List[Tuple[int, int]], Set[int], Set[int]]:
        """Greedily associate detections to same-category live tracks by mask IoU.

        The heart of tracking-by-detection (cf. SORT arXiv:1602.00763 /
        ByteTrack arXiv:2110.06864): score every (detection, track) pair, then
        assign the highest-scoring pairs first, one-to-one. Centroid fallback,
        spawning and aging are handled by update().

        Returns (matches, matched_det_idxs, matched_track_ids) where matches is a
        list of (det_idx, track_id).
        """
        candidates: List[Tuple[float, int, int]] = []
        for di, d in enumerate(dets):
            for t in live:
                iou = self._safe_iou(d["mask"], t.last_mask)
                if iou >= self.iou_match_threshold:
                    candidates.append((iou, di, t.id))
        # Highest IoU first; stable sort keeps a deterministic order on ties.
        candidates.sort(key=lambda c: c[0], reverse=True)

        matches: List[Tuple[int, int]] = []
        matched_dets: Set[int] = set()
        matched_tracks: Set[int] = set()
        for _iou, di, tid in candidates:
            if di in matched_dets or tid in matched_tracks:
                continue
            matches.append((di, tid))
            matched_dets.add(di)
            matched_tracks.add(tid)
        return matches, matched_dets, matched_tracks

    # ------------------------------------------------------------------- update
    def update(
        self,
        hazard_results: Dict[str, List[Dict[str, Any]]],
        timestamp_sec: Optional[float],
    ) -> Dict[str, Any]:
        """Associate this frame's detections, assigning ``det['track_id']`` in place.

        Returns a summary dict: new_track_ids (alert-dedup), unique_hazard_count,
        unique_hazard_count_by_category, active_tracks (with dwell_sec).
        """
        has_ts = timestamp_sec is not None
        now = float(timestamp_sec) if has_ts else float(self._frame_counter)
        self._frame_counter += 1
        # Guard against non-monotonic source timestamps (e.g. cv2 CAP_PROP_POS_MSEC
        # can step backwards on VFR / B-frame video): never let the clock move back,
        # which would otherwise disable age-out and yield negative dwell.
        if has_ts:
            if self._last_ts is not None:
                now = max(now, self._last_ts)
            self._last_ts = now

        # 1) Age-out: confirmed tracks live up to max_age_sec; unconfirmed (noise)
        #    tracks retire faster so they cannot accumulate masks over a long run.
        for tid in list(self._tracks):
            t = self._tracks[tid]
            limit = self.max_age_sec if t.confirmed else self.unconfirmed_max_age_sec
            if (now - t.last_seen_ts) > limit:
                del self._tracks[tid]

        # 2) Associate per category (never match across categories).
        for category, dets in hazard_results.items():
            live = [t for t in self._tracks.values() if t.category == category]

            matches, matched_dets, matched_tracks = self._match_by_iou(dets, live)
            for di, tid in matches:
                self._absorb(self._tracks[tid], dets[di], now)
                dets[di]["track_id"] = tid

            # 2b) Centroid-distance fallback for detections IoU missed (mask jitter).
            for di, det in enumerate(dets):
                if di in matched_dets:
                    continue
                c = _centroid(det["box"])
                best: Optional[Tuple[float, int]] = None
                for t in live:
                    if t.id in matched_tracks:
                        continue
                    # Stay consistent with _safe_iou: never link across a frame-size
                    # change (centroids are absolute pixels, not comparable then).
                    if t.last_mask is not None and det["mask"].shape != t.last_mask.shape:
                        continue
                    d = _dist(c, t.last_centroid)
                    if d <= self.centroid_match_dist and (best is None or d < best[0]):
                        best = (d, t.id)
                if best is not None:
                    tid = best[1]
                    matched_dets.add(di)
                    matched_tracks.add(tid)
                    self._absorb(self._tracks[tid], det, now)
                    det["track_id"] = tid

            # 2c) Spawn a new track for every still-unmatched detection.
            for di, det in enumerate(dets):
                if di in matched_dets:
                    continue
                track = self._spawn(category, det, now)
                det["track_id"] = track.id

        # 3) Promote-and-alert: a track confirmed for the first time counts once.
        new_ids: List[int] = []
        for track in self._tracks.values():
            if track.confirmed and not track.alerted:
                track.alerted = True
                # ids are monotonic and each track confirms exactly once, so a plain
                # counter is enough (and never grows unbounded like a set of ids would).
                self._unique_count[track.category] = (
                    self._unique_count.get(track.category, 0) + 1
                )
                new_ids.append(track.id)

        # 4) Build summary.
        return {
            "new_track_ids": sorted(new_ids),
            "unique_hazard_count": sum(self._unique_count.values()),
            "unique_hazard_count_by_category": dict(self._unique_count),
            "active_tracks": [
                {
                    "track_id": t.id,
                    "category": t.category,
                    "dwell_sec": max(0.0, t.last_seen_ts - t.first_seen_ts) if has_ts else None,
                    "first_seen_ts": t.first_seen_ts if has_ts else None,
                    "last_seen_ts": t.last_seen_ts if has_ts else None,
                    "hit_count": t.hit_count,
                }
                for t in self._tracks.values()
                if t.confirmed
            ],
        }


def build_hazard_tracker(args) -> HazardTracker:
    """Build a HazardTracker from CLI args — one per stream/camera (never shared)."""
    return HazardTracker(
        max_age_sec=getattr(args, "track_max_age_sec", DEFAULT_TRACK_MAX_AGE_SEC),
        min_hits=getattr(args, "track_min_hits", DEFAULT_TRACK_MIN_HITS),
        iou_match_threshold=getattr(
            args, "track_iou_match_threshold", DEFAULT_TRACK_IOU_MATCH_THRESHOLD
        ),
        centroid_match_dist=getattr(
            args, "track_centroid_match_dist", DEFAULT_TRACK_CENTROID_MATCH_DIST
        ),
        unconfirmed_max_age_sec=getattr(
            args, "track_unconfirmed_max_age_sec", DEFAULT_TRACK_UNCONFIRMED_MAX_AGE_SEC
        ),
    )
