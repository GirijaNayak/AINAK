"""Temporal tracking, geometry/ROI filtering, synonym NMS, and spatial hysteresis.

All track IDs are short-horizon ephemeral associations (ByteTrack-style two-stage
IoU matching with brief occlusion memory) and must not be treated as permanent
object identities across long occlusions or stream resets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def filter_detections(
    raw_items: list[dict[str, Any]],
    frame_shape: tuple[int, int],
    category_thresholds: dict[str, float] | None = None,
    default_confidence: float = 0.25,
    filter_cfg: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Filter raw detections by per-category confidence, box geometry, and ground ROI.

    Returns (kept_items, filtered_count).
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        return [], len(raw_items)

    cfg = filter_cfg or {}
    min_area_ratio = float(cfg.get("min_box_area_ratio", 0.0004))
    min_pixels = float(cfg.get("min_box_pixels", 12.0))
    max_aspect = float(cfg.get("max_aspect_ratio", 10.0))
    ground_min_y = float(cfg.get("ground_hazard_min_y_ratio", 0.40))
    ground_classes = {
        str(c).lower().strip()
        for c in (
            cfg.get("ground_hazard_classes")
            or (
                "pothole", "manhole", "drain grate", "trench", "open ditch",
                "curb", "curbstone", "step", "stairs", "staircase",
                "tactile paving", "broken glass",
            )
        )
    }
    thresholds = category_thresholds or {}
    frame_area = float(w * h)

    kept: list[dict[str, Any]] = []
    filtered_count = 0

    for item in raw_items:
        cls_name = str(item["class_name"])
        norm_cls = cls_name.lower().strip()
        conf = float(item["confidence"])
        x1, y1, x2, y2 = item["bbox_xyxy"]

        req_conf = thresholds.get(norm_cls, default_confidence)
        if conf < req_conf:
            filtered_count += 1
            continue

        bw = x2 - x1
        bh = y2 - y1
        if bw < min_pixels or bh < min_pixels:
            filtered_count += 1
            continue

        area_ratio = (bw * bh) / frame_area
        if area_ratio < min_area_ratio:
            filtered_count += 1
            continue

        aspect = max(bw / max(bh, 1e-6), bh / max(bw, 1e-6))
        if aspect > max_aspect:
            filtered_count += 1
            continue

        # Physically implausible upper-frame/sky ground-hazard rejection
        if norm_cls in ground_classes:
            bottom_ratio = y2 / float(h)
            if bottom_ratio < ground_min_y:
                filtered_count += 1
                continue

        kept.append(item)

    return kept, filtered_count


class SynonymGroupNMS:
    """Specificity-aware intra-frame suppression for overlapping synonym detections."""

    def __init__(
        self,
        groups: list[list[str]] | None = None,
        iou_threshold: float = 0.70,
        confidence_margin: float = 0.15,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.iou_threshold = float(iou_threshold)
        self.confidence_margin = float(confidence_margin)
        self._lookup: dict[str, tuple[int, int]] = {}
        for group_idx, group in enumerate(groups or []):
            for rank, label in enumerate(group):
                self._lookup[str(label).lower().strip()] = (group_idx, rank)

    def suppress(self, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Suppress overlapping intra-group synonym duplicates.

        When two boxes in the same synonym group overlap with IoU >= iou_threshold:
        - If confidence gap <= confidence_margin, retain the higher-specificity label
          (lower rank index in the configured group).
        - Otherwise retain the higher-confidence label.
        Returns (deduplicated_items, suppressed_count).
        """
        if not self.enabled or len(items) <= 1 or not self._lookup:
            return items, 0

        # Deterministic ordering: highest confidence first, tie-break by specificity
        indexed = list(enumerate(items))
        indexed.sort(
            key=lambda pair: (
                -float(pair[1]["confidence"]),
                self._lookup.get(str(pair[1]["class_name"]).lower().strip(), (-1, 999))[1],
            )
        )

        suppressed = [False] * len(indexed)
        kept: list[dict[str, Any]] = []
        suppressed_count = 0

        for i in range(len(indexed)):
            if suppressed[i]:
                continue
            _, cand = indexed[i]
            cand_norm = str(cand["class_name"]).lower().strip()
            cand_group = self._lookup.get(cand_norm)
            winner = cand

            if cand_group is not None:
                gid_a, rank_a = cand_group
                for j in range(i + 1, len(indexed)):
                    if suppressed[j]:
                        continue
                    _, other = indexed[j]
                    other_norm = str(other["class_name"]).lower().strip()
                    other_group = self._lookup.get(other_norm)
                    if other_group is None or other_group[0] != gid_a:
                        continue
                    if compute_iou(winner["bbox_xyxy"], other["bbox_xyxy"]) >= self.iou_threshold:
                        rank_w = self._lookup[str(winner["class_name"]).lower().strip()][1]
                        rank_b = other_group[1]
                        conf_gap = float(winner["confidence"]) - float(other["confidence"])
                        # Prefer higher-specificity label (smaller rank) if confidence is close
                        if rank_b < rank_w and conf_gap <= self.confidence_margin:
                            winner = other
                        suppressed[j] = True
                        suppressed_count += 1

            kept.append(winner)

        return kept, suppressed_count


class SpatialZoneTracker:
    """Computes left/center/right horizontal cues with boundary hysteresis per track."""

    def __init__(
        self,
        left_boundary: float = 1.0 / 3.0,
        right_boundary: float = 2.0 / 3.0,
        margin: float = 0.04,
    ):
        self.left_boundary = float(left_boundary)
        self.right_boundary = float(right_boundary)
        self.margin = float(margin)
        self._zones: dict[int, str] = {}

    def reset(self) -> None:
        self._zones.clear()

    def prune(self, active_ids: set[int]) -> None:
        stale = [tid for tid in self._zones if tid not in active_ids]
        for tid in stale:
            del self._zones[tid]

    def classify(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        image_width: int,
        track_id: int | None = None,
    ) -> str:
        if image_width <= 0:
            return "center"
        cx = (bbox_xyxy[0] + bbox_xyxy[2]) / (2.0 * float(image_width))
        prev = self._zones.get(track_id) if track_id is not None else None
        m = self.margin

        if prev == "left":
            zone = "left" if cx < (self.left_boundary + m) else (
                "right" if cx > (self.right_boundary + m) else "center"
            )
        elif prev == "right":
            zone = "right" if cx > (self.right_boundary - m) else (
                "left" if cx < (self.left_boundary - m) else "center"
            )
        elif prev == "center":
            if cx < (self.left_boundary - m):
                zone = "left"
            elif cx > (self.right_boundary + m):
                zone = "right"
            else:
                zone = "center"
        else:
            zone = (
                "left" if cx < self.left_boundary
                else ("right" if cx > self.right_boundary else "center")
            )

        if track_id is not None:
            self._zones[track_id] = zone
        return zone


@dataclass
class _TrackState:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    vx: float
    vy: float
    timestamp: float
    rel_depth: float
    area_norm: float
    cx_norm: float
    age: int
    lost_frames: int = 0


@dataclass
class TrackUpdateResult:
    track_id: int
    smoothed_bbox: tuple[float, float, float, float]
    relative_depth: float
    delta_depth: float
    looming_rate: float
    lateral_velocity: float
    track_age_frames: int
    confirmed: bool
    horizontal_cue: str


class ByteTrackStyleTracker:
    """Lightweight 2-stage ByteTrack-style IoU tracker with EMA smoothing and stream reset."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        high_conf_threshold: float = 0.35,
        low_conf_threshold: float = 0.15,
        max_age_seconds: float = 1.0,
        max_lost_frames: int = 5,
        min_hits: int = 2,
        ema_alpha: float = 0.60,
        depth_ema_alpha: float = 0.50,
        zone_tracker: SpatialZoneTracker | None = None,
    ):
        self.iou_threshold = float(iou_threshold)
        self.high_conf_threshold = float(high_conf_threshold)
        self.low_conf_threshold = float(low_conf_threshold)
        self.max_age_seconds = float(max_age_seconds)
        self.max_lost_frames = int(max_lost_frames)
        self.min_hits = int(min_hits)
        self.ema_alpha = float(ema_alpha)
        self.depth_ema_alpha = float(depth_ema_alpha)
        self.zone_tracker = zone_tracker or SpatialZoneTracker()
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 0
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Clear all active and recently lost track state (e.g. on new stream)."""
        self._tracks.clear()
        self.zone_tracker.reset()
        self._last_timestamp = None

    @staticmethod
    def _predict_bbox(track: _TrackState, now: float) -> tuple[float, float, float, float]:
        if track.lost_frames <= 0:
            return track.bbox
        dt = max(0.0, min(now - track.timestamp, 0.5))
        dx = track.vx * dt
        dy = track.vy * dt
        x1, y1, x2, y2 = track.bbox
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def _greedy_match(
        self,
        det_indices: list[int],
        items: list[dict[str, Any]],
        candidate_track_ids: list[int],
        used_tracks: set[int],
        now: float,
    ) -> dict[int, int]:
        """Match detection indices to candidate track IDs via highest class-consistent IoU."""
        pairs: list[tuple[float, int, int]] = []
        for d_idx in det_indices:
            det_box = items[d_idx]["bbox_xyxy"]
            det_cls = str(items[d_idx]["class_name"]).lower().strip()
            for tid in candidate_track_ids:
                if tid in used_tracks:
                    continue
                tr = self._tracks[tid]
                if tr.class_name.lower().strip() != det_cls:
                    continue
                pred_box = self._predict_bbox(tr, now)
                iou = compute_iou(pred_box, det_box)
                if iou >= self.iou_threshold:
                    pairs.append((iou, d_idx, tid))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matches: dict[int, int] = {}
        used_dets: set[int] = set()
        for _, d_idx, tid in pairs:
            if d_idx in used_dets or tid in used_tracks:
                continue
            matches[d_idx] = tid
            used_dets.add(d_idx)
            used_tracks.add(tid)
        return matches

    def update(
        self,
        items: list[dict[str, Any]],
        timestamp: float,
        frame_shape: tuple[int, int],
        depth_fn: Callable[[tuple[float, float, float, float], tuple[int, int], str], float],
    ) -> list[TrackUpdateResult]:
        """Associate detections, update smoothed states, and return per-detection track metrics."""
        h, w = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
        frame_area = float(h * w)

        # Strict timestamp & stream-reset guard
        if self._last_timestamp is not None:
            stream_dt = timestamp - self._last_timestamp
            if stream_dt <= 0.0 or stream_dt > self.max_age_seconds:
                self.reset()
        self._last_timestamp = timestamp

        # Prune expired tracks
        expired = [
            tid for tid, tr in self._tracks.items()
            if (timestamp - tr.timestamp) > self.max_age_seconds or tr.lost_frames >= self.max_lost_frames
        ]
        for tid in expired:
            del self._tracks[tid]

        # Partition detections into high-conf and rescue-tier (ByteTrack two-stage)
        high_indices = [i for i, item in enumerate(items) if float(item["confidence"]) >= self.high_conf_threshold]
        low_indices = [
            i for i, item in enumerate(items)
            if self.low_conf_threshold <= float(item["confidence"]) < self.high_conf_threshold
        ]

        active_tids = [tid for tid, tr in self._tracks.items() if tr.lost_frames == 0]
        lost_tids = [tid for tid, tr in self._tracks.items() if tr.lost_frames > 0]
        used_tracks: set[int] = set()

        # Stage 1: match high-confidence detections against active tracks, then recently-lost tracks
        matches = self._greedy_match(high_indices, items, active_tids, used_tracks, timestamp)
        remaining_high = [i for i in high_indices if i not in matches]
        if remaining_high and lost_tids:
            matches.update(self._greedy_match(remaining_high, items, lost_tids, used_tracks, timestamp))

        # Stage 2: rescue low-confidence detections against unmatched active tracks (then lost tracks)
        if low_indices:
            rem_active = [tid for tid in active_tids if tid not in used_tracks]
            matches.update(self._greedy_match(low_indices, items, rem_active, used_tracks, timestamp))
            rem_low = [i for i in low_indices if i not in matches]
            if rem_low and lost_tids:
                rem_lost = [tid for tid in lost_tids if tid not in used_tracks]
                matches.update(self._greedy_match(rem_low, items, rem_lost, used_tracks, timestamp))

        # Advance lost_frames for unmatched tracks
        for tid, tr in self._tracks.items():
            if tid not in used_tracks:
                tr.lost_frames += 1

        results: list[TrackUpdateResult | None] = [None] * len(items)
        alpha = self.ema_alpha
        d_alpha = self.depth_ema_alpha

        for idx, item in enumerate(items):
            raw_box = item["bbox_xyxy"]
            cls_name = str(item["class_name"])
            raw_depth = float(depth_fn(raw_box, (h, w), cls_name))

            if idx in matches:
                tid = matches[idx]
                tr = self._tracks[tid]
                dt = max(1e-2, timestamp - tr.timestamp)

                # EMA box smoothing
                sm_box = (
                    alpha * raw_box[0] + (1.0 - alpha) * tr.bbox[0],
                    alpha * raw_box[1] + (1.0 - alpha) * tr.bbox[1],
                    alpha * raw_box[2] + (1.0 - alpha) * tr.bbox[2],
                    alpha * raw_box[3] + (1.0 - alpha) * tr.bbox[3],
                )
                sm_depth = d_alpha * raw_depth + (1.0 - d_alpha) * tr.rel_depth

                sm_area = max(0.0, (sm_box[2] - sm_box[0]) * (sm_box[3] - sm_box[1])) / frame_area
                sm_cx = (sm_box[0] + sm_box[2]) / (2.0 * float(w))
                sm_cy = (sm_box[1] + sm_box[3]) / (2.0 * float(h))
                prev_cx_px = (tr.bbox[0] + tr.bbox[2]) / 2.0
                prev_cy_px = (tr.bbox[1] + tr.bbox[3]) / 2.0
                cur_cx_px = (sm_box[0] + sm_box[2]) / 2.0
                cur_cy_px = (sm_box[1] + sm_box[3]) / 2.0

                delta_depth = max(-5.0, min(5.0, (sm_depth - tr.rel_depth) / dt))
                looming_rate = max(-5.0, min(5.0, (sm_area - tr.area_norm) / (max(tr.area_norm, 1e-4) * dt)))
                lateral_vel = max(-5.0, min(5.0, (sm_cx - tr.cx_norm) / dt))
                age = tr.age + 1

                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    class_name=cls_name,
                    bbox=sm_box,
                    vx=(cur_cx_px - prev_cx_px) / dt,
                    vy=(cur_cy_px - prev_cy_px) / dt,
                    timestamp=timestamp,
                    rel_depth=sm_depth,
                    area_norm=sm_area,
                    cx_norm=sm_cx,
                    age=age,
                    lost_frames=0,
                )
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                sm_box = raw_box
                sm_depth = raw_depth
                sm_area = max(0.0, (sm_box[2] - sm_box[0]) * (sm_box[3] - sm_box[1])) / frame_area
                sm_cx = (sm_box[0] + sm_box[2]) / (2.0 * float(w))
                delta_depth = 0.0
                looming_rate = 0.0
                lateral_vel = 0.0
                age = 1

                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    class_name=cls_name,
                    bbox=sm_box,
                    vx=0.0,
                    vy=0.0,
                    timestamp=timestamp,
                    rel_depth=sm_depth,
                    area_norm=sm_area,
                    cx_norm=sm_cx,
                    age=1,
                    lost_frames=0,
                )

            zone = self.zone_tracker.classify(sm_box, w, track_id=tid)
            results[idx] = TrackUpdateResult(
                track_id=tid,
                smoothed_bbox=sm_box,
                relative_depth=sm_depth,
                delta_depth=delta_depth,
                looming_rate=looming_rate,
                lateral_velocity=lateral_vel,
                track_age_frames=age,
                confirmed=age >= self.min_hits,
                horizontal_cue=zone,
            )

        self.zone_tracker.prune(set(self._tracks.keys()))
        return [r for r in results if r is not None]
