"""ByteTrack-style multi-object vehicle tracker, crop selector, and plate linker."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from plates.quality import sharpness_of
from vehicles.detector import VehicleBox

HIGH_CONF_THRESH = 0.45
LOW_CONF_THRESH = 0.20
STAGE_A_MIN_IOU = 0.22
STAGE_B_MIN_IOU = 0.35
MAX_LOST_FRAMES = 6
MIN_TRACK_HITS = 2
CROP_PADDING_RATIO = 0.15
CROP_MAX_EDGE = 768
SECONDARY_MIN_ELAPSED_DELTA_MS = 1000
SECONDARY_MIN_SHIFT_FRAC = 0.20
SECONDARY_MIN_SCORE_FRAC = 0.45
CHECKPOINT_MIN_SPACING_MS = 800


@dataclass
class TrackObservation:
    elapsed_ms: int
    local_ms: int
    video_file_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    sharpness: float
    crop_score: float
    label: str


@dataclass
class _CropCandidate:
    obs: TrackObservation
    crop_bgr: np.ndarray


@dataclass
class _TrackState:
    track_number: int
    label_votes: dict[str, float]
    cx: float
    cy: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0
    vw: float = 0.0
    vh: float = 0.0
    hits: int = 1
    lost_frames: int = 0
    max_w: int = 0
    max_h: int = 0
    observations: list[TrackObservation] = field(default_factory=list)
    best: _CropCandidate | None = None
    checkpoints: list[_CropCandidate] = field(default_factory=list)

    @property
    def label(self) -> str:
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]

    def predicted_bbox(self) -> tuple[float, float, float, float]:
        pw = max(4.0, self.w + self.vw)
        ph = max(4.0, self.h + self.vh)
        pcx = self.cx + self.vx
        pcy = self.cy + self.vy
        return (pcx - pw / 2.0, pcy - ph / 2.0, pcx + pw / 2.0, pcy + ph / 2.0)

    def step_predict(self) -> None:
        decay = 0.7 if self.lost_frames > 0 else 0.9
        self.cx += self.vx
        self.cy += self.vy
        self.w = max(4.0, self.w + self.vw)
        self.h = max(4.0, self.h + self.vh)
        self.vx *= decay
        self.vy *= decay
        self.vw *= decay
        self.vh *= decay


@dataclass
class FinalizedTrack:
    track_number: int
    detector_label: str
    first_elapsed_ms: int
    last_elapsed_ms: int
    best_elapsed_ms: int
    frame_count: int
    best_bbox: tuple[int, int, int, int]
    best_detect_confidence: float
    best_sharpness: float
    crop_path: Path | None = None
    secondary_crop_path: Path | None = None
    observations: list[TrackObservation] = field(default_factory=list)


def compute_iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]))
    area_b = np.maximum(1.0, (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]))
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def greedy_bipartite_match(sim: np.ndarray, min_sim: float) -> list[tuple[int, int]]:
    """Match rows to cols greedily in descending similarity order above min_sim."""
    if sim.size == 0:
        return []
    pairs: list[tuple[float, int, int]] = []
    rows, cols = np.where(sim >= min_sim)
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        pairs.append((float(sim[r, c]), r, c))
    pairs.sort(reverse=True)
    used_r: set[int] = set()
    used_c: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, r, c in pairs:
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        matched.append((r, c))
    return matched


def score_observation(
    bbox: tuple[int, int, int, int],
    det_conf: float,
    sharpness: float,
    frame_w: int,
    frame_h: int,
) -> float:
    x1, y1, x2, y2 = bbox
    area = max(1, (x2 - x1) * (y2 - y1))
    touches_edge = x1 <= 12 or y1 <= 12 or x2 >= frame_w - 12 or y2 >= frame_h - 12
    edge_penalty = 0.45 if touches_edge else 1.0
    sharp_weight = min(2.0, 0.5 + sharpness / 150.0)
    return float(math.sqrt(area) * det_conf * edge_penalty * sharp_weight)


def make_padded_crop(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    pad_ratio: float = CROP_PADDING_RATIO,
    max_edge: int = CROP_MAX_EDGE,
) -> np.ndarray:
    frame_h, frame_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(frame_w, x2 + pad_x)
    cy2 = min(frame_h, y2 + pad_y)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return crop
    ch, cw = crop.shape[:2]
    longest = max(cw, ch)
    if longest > max_edge:
        scale = max_edge / float(longest)
        crop = cv2.resize(
            crop,
            (max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return crop.copy()


def _classes_compatible(label_a: str, label_b: str) -> bool:
    if label_a == label_b:
        return True
    return {label_a, label_b} <= {"car", "truck"}


class VehicleTracker:
    """Tracks detected vehicles across frames and retains the best crops."""

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        *,
        high_thresh: float = HIGH_CONF_THRESH,
        low_thresh: float = LOW_CONF_THRESH,
        max_lost_frames: int = MAX_LOST_FRAMES,
        min_hits: int = MIN_TRACK_HITS,
        save_crops: bool = True,
    ) -> None:
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits
        self.save_crops = save_crops
        self._next_track_number = 1
        self._active: list[_TrackState] = []
        self._completed: list[_TrackState] = []

    def update(
        self,
        detections: list[VehicleBox],
        *,
        elapsed_ms: int,
        local_ms: int,
        video_file_id: int,
        frame_bgr: np.ndarray | None = None,
    ) -> None:
        for track in self._active:
            track.step_predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        active_boxes = [
            (t.cx - t.w / 2.0, t.cy - t.h / 2.0, t.cx + t.w / 2.0, t.cy + t.h / 2.0)
            for t in self._active
        ]
        high_boxes = [(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in high_dets]

        iou_a = compute_iou_matrix(active_boxes, high_boxes)
        matched_a = greedy_bipartite_match(iou_a, STAGE_A_MIN_IOU)
        matched_t_idx = {r for r, _ in matched_a}
        matched_h_idx = {c for _, c in matched_a}

        for r, c in matched_a:
            self._attach_detection(
                self._active[r], high_dets[c], elapsed_ms, local_ms, video_file_id, frame_bgr
            )

        # Secondary center-distance association for fast-moving close foreground vehicles.
        rem_t = [i for i in range(len(self._active)) if i not in matched_t_idx]
        rem_h = [j for j in range(len(high_dets)) if j not in matched_h_idx]
        if rem_t and rem_h:
            dist_sim = np.full((len(rem_t), len(rem_h)), -1.0, dtype=np.float32)
            for ri, ti in enumerate(rem_t):
                trk = self._active[ti]
                if max(trk.w, trk.h) < 0.10 * self.frame_w:
                    continue
                t_diag = math.hypot(trk.w, trk.h)
                t_area = max(1.0, trk.w * trk.h)
                for rj, dj in enumerate(rem_h):
                    det = high_dets[dj]
                    if not _classes_compatible(trk.label, det.label):
                        continue
                    dw, dh = float(det.width), float(det.height)
                    if max(dw, dh) < 0.10 * self.frame_w:
                        continue
                    d_area = max(1.0, dw * dh)
                    area_ratio = d_area / t_area
                    if area_ratio < 0.40 or area_ratio > 2.50:
                        continue
                    dcx = (det.x1 + det.x2) / 2.0
                    dcy = (det.y1 + det.y2) / 2.0
                    dist = math.hypot(dcx - trk.cx, dcy - trk.cy)
                    norm_dist = dist / max(1.0, max(t_diag, math.hypot(dw, dh)))
                    if norm_dist < 0.55:
                        dist_sim[ri, rj] = 1.0 - norm_dist
            for ri, rj in greedy_bipartite_match(dist_sim, 0.45):
                ti, dj = rem_t[ri], rem_h[rj]
                matched_t_idx.add(ti)
                matched_h_idx.add(dj)
                self._attach_detection(
                    self._active[ti], high_dets[dj], elapsed_ms, local_ms, video_file_id, frame_bgr
                )

        # Stage B: associate remaining active tracks with low-confidence detections via IoU.
        rem_t = [i for i in range(len(self._active)) if i not in matched_t_idx]
        if rem_t and low_dets:
            rem_t_boxes = [active_boxes[i] for i in rem_t]
            low_boxes = [(float(d.x1), float(d.y1), float(d.x2), float(d.y2)) for d in low_dets]
            iou_b = compute_iou_matrix(rem_t_boxes, low_boxes)
            for ri, c in greedy_bipartite_match(iou_b, STAGE_B_MIN_IOU):
                ti = rem_t[ri]
                matched_t_idx.add(ti)
                self._attach_detection(
                    self._active[ti], low_dets[c], elapsed_ms, local_ms, video_file_id, frame_bgr
                )

        # Age unmatched tracks and prune lost ones.
        still_active: list[_TrackState] = []
        for idx, trk in enumerate(self._active):
            if idx not in matched_t_idx:
                trk.lost_frames += 1
            if trk.lost_frames > self.max_lost_frames:
                self._completed.append(trk)
            else:
                still_active.append(trk)
        self._active = still_active

        # Start new tracks for unmatched high-confidence detections.
        for dj, det in enumerate(high_dets):
            if dj in matched_h_idx:
                continue
            self._start_track(det, elapsed_ms, local_ms, video_file_id, frame_bgr)

    def _build_observation(
        self,
        det: VehicleBox,
        elapsed_ms: int,
        local_ms: int,
        video_file_id: int,
        frame_bgr: np.ndarray | None,
    ) -> tuple[TrackObservation, np.ndarray | None]:
        bbox = (det.x1, det.y1, det.x2, det.y2)
        sharp = 0.0
        crop_img: np.ndarray | None = None
        if frame_bgr is not None and frame_bgr.size > 0:
            inner = frame_bgr[det.y1:det.y2, det.x1:det.x2]
            sharp = sharpness_of(inner)
            if self.save_crops:
                crop_img = make_padded_crop(frame_bgr, bbox)
        score = score_observation(bbox, det.confidence, sharp, self.frame_w, self.frame_h)
        obs = TrackObservation(
            elapsed_ms=elapsed_ms,
            local_ms=local_ms,
            video_file_id=video_file_id,
            bbox=bbox,
            confidence=det.confidence,
            sharpness=round(sharp, 2),
            crop_score=round(score, 3),
            label=det.label,
        )
        return obs, crop_img

    def _record_crop(self, trk: _TrackState, obs: TrackObservation, crop_img: np.ndarray | None) -> None:
        if not self.save_crops or crop_img is None or crop_img.size == 0:
            return
        cand = _CropCandidate(obs=obs, crop_bgr=crop_img)
        if trk.best is None or obs.crop_score > trk.best.obs.crop_score:
            trk.best = cand
        if not trk.checkpoints or (obs.elapsed_ms - trk.checkpoints[-1].obs.elapsed_ms >= CHECKPOINT_MIN_SPACING_MS):
            trk.checkpoints.append(cand)
        elif obs.crop_score > trk.checkpoints[-1].obs.crop_score:
            trk.checkpoints[-1] = cand

    def _start_track(
        self,
        det: VehicleBox,
        elapsed_ms: int,
        local_ms: int,
        video_file_id: int,
        frame_bgr: np.ndarray | None,
    ) -> None:
        cx = (det.x1 + det.x2) / 2.0
        cy = (det.y1 + det.y2) / 2.0
        w = float(det.width)
        h = float(det.height)
        obs, crop_img = self._build_observation(det, elapsed_ms, local_ms, video_file_id, frame_bgr)
        trk = _TrackState(
            track_number=self._next_track_number,
            label_votes={det.label: det.confidence},
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            max_w=det.width,
            max_h=det.height,
            observations=[obs],
        )
        self._next_track_number += 1
        self._record_crop(trk, obs, crop_img)
        self._active.append(trk)

    def _attach_detection(
        self,
        trk: _TrackState,
        det: VehicleBox,
        elapsed_ms: int,
        local_ms: int,
        video_file_id: int,
        frame_bgr: np.ndarray | None,
    ) -> None:
        new_cx = (det.x1 + det.x2) / 2.0
        new_cy = (det.y1 + det.y2) / 2.0
        new_w = float(det.width)
        new_h = float(det.height)
        alpha = 0.55
        trk.vx = alpha * (new_cx - trk.cx) + (1.0 - alpha) * trk.vx
        trk.vy = alpha * (new_cy - trk.cy) + (1.0 - alpha) * trk.vy
        trk.vw = alpha * (new_w - trk.w) + (1.0 - alpha) * trk.vw
        trk.vh = alpha * (new_h - trk.h) + (1.0 - alpha) * trk.vh
        trk.cx, trk.cy, trk.w, trk.h = new_cx, new_cy, new_w, new_h
        trk.hits += 1
        trk.lost_frames = 0
        trk.max_w = max(trk.max_w, det.width)
        trk.max_h = max(trk.max_h, det.height)
        trk.label_votes[det.label] = trk.label_votes.get(det.label, 0.0) + det.confidence
        obs, crop_img = self._build_observation(det, elapsed_ms, local_ms, video_file_id, frame_bgr)
        trk.observations.append(obs)
        self._record_crop(trk, obs, crop_img)

    def _best_observation(self, trk: _TrackState) -> TrackObservation:
        if trk.best is not None:
            return trk.best.obs
        return max(trk.observations, key=lambda o: o.crop_score)

    def _passes_filter(self, trk: _TrackState) -> bool:
        if trk.hits < self.min_hits or not trk.observations:
            return False
        best_obs = self._best_observation(trk)
        best_w = max(0, best_obs.bbox[2] - best_obs.bbox[0])
        best_h = max(0, best_obs.bbox[3] - best_obs.bbox[1])
        aspect = best_w / float(max(1, best_h))
        # Drop flat rooftop slivers (e.g. oncoming vehicles clipped by a highway median barrier).
        if aspect > 2.0 and best_h < 0.060 * self.frame_h:
            return False
        min_w = max(75, int(round(0.028 * self.frame_w)))
        if best_w < min_w:
            return False
        long_h = int(round(0.040 * self.frame_h))
        near_h = int(round(0.060 * self.frame_h))
        return (trk.hits >= 4 and best_h >= long_h) or (best_h >= near_h)

    def finalize(self, crops_dir: Path | None = None) -> list[FinalizedTrack]:
        all_tracks = self._completed + self._active
        kept = [t for t in all_tracks if self._passes_filter(t)]
        kept.sort(key=lambda t: t.observations[0].elapsed_ms)

        if crops_dir is not None and self.save_crops:
            crops_dir.mkdir(parents=True, exist_ok=True)

        results: list[FinalizedTrack] = []
        for idx, trk in enumerate(kept, start=1):
            best_obs = self._best_observation(trk)
            primary_path: Path | None = None
            secondary_path: Path | None = None

            if crops_dir is not None and self.save_crops and trk.best is not None:
                best_obs = trk.best.obs
                primary_path = crops_dir / f"t{idx:04d}.jpg"
                cv2.imwrite(str(primary_path), trk.best.crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                best_cx = (best_obs.bbox[0] + best_obs.bbox[2]) / 2.0
                sec_candidates = [
                    cand
                    for cand in trk.checkpoints
                    if cand.obs.crop_score >= SECONDARY_MIN_SCORE_FRAC * best_obs.crop_score
                    and (
                        abs(cand.obs.elapsed_ms - best_obs.elapsed_ms) >= SECONDARY_MIN_ELAPSED_DELTA_MS
                        or abs(((cand.obs.bbox[0] + cand.obs.bbox[2]) / 2.0) - best_cx)
                        >= SECONDARY_MIN_SHIFT_FRAC * self.frame_w
                    )
                ]
                if sec_candidates:
                    sec = max(sec_candidates, key=lambda c: c.obs.crop_score)
                    secondary_path = crops_dir / f"t{idx:04d}_2.jpg"
                    cv2.imwrite(str(secondary_path), sec.crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            results.append(
                FinalizedTrack(
                    track_number=idx,
                    detector_label=trk.label,
                    first_elapsed_ms=trk.observations[0].elapsed_ms,
                    last_elapsed_ms=trk.observations[-1].elapsed_ms,
                    best_elapsed_ms=best_obs.elapsed_ms,
                    frame_count=len(trk.observations),
                    best_bbox=best_obs.bbox,
                    best_detect_confidence=best_obs.confidence,
                    best_sharpness=best_obs.sharpness,
                    crop_path=primary_path,
                    secondary_crop_path=secondary_path,
                    observations=trk.observations,
                )
            )
        return results


def match_track_to_plate(
    observations: Iterable[TrackObservation],
    plate_detections: Iterable[dict],
    *,
    time_window_ms: int = 500,
) -> int | None:
    """Return best-matching Plate ID when an accepted PlateDetection falls inside a track box."""
    obs_list = list(observations)
    best_score = -1.0
    best_plate_id: int | None = None

    for det in plate_detections:
        plate_id = det.get("plate_id")
        if plate_id is None:
            continue
        det_ms = int(det["elapsed_ms"])
        px = (det["bbox_x1"] + det["bbox_x2"]) / 2.0
        py = (det["bbox_y1"] + det["bbox_y2"]) / 2.0
        for obs in obs_list:
            if abs(obs.elapsed_ms - det_ms) > time_window_ms:
                continue
            x1, y1, x2, y2 = obs.bbox
            pad_x = (x2 - x1) * 0.05
            pad_y = (y2 - y1) * 0.05
            if (x1 - pad_x) <= px <= (x2 + pad_x) and (y1 - pad_y) <= py <= (y2 + pad_y):
                score = float(det.get("quality_score", 0.0))
                if score > best_score:
                    best_score = score
                    best_plate_id = int(plate_id)
                break
    return best_plate_id
