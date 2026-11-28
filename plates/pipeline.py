"""Plate recognition pipeline: sample frames from a video set's front camera,
run fast-alpr, evaluate quality, classify jurisdiction, and persist the whole
evidence graph (FrameSample -> PlateDetection -> Plate/Sighting)."""

from __future__ import annotations

import hashlib
import logging
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.db import transaction

from library.media import MediaError, extract_jpeg_sequence
from library.models import VideoFile, VideoSet
from plates import quality
from plates.jurisdiction import classify_plate
from plates.models import AnalysisResult, FrameSample, Plate, PlateDetection, Sighting

LOGGER = logging.getLogger("tv2.plates")

ANALYSIS_VERSION = 1
DETECTOR_MODEL = "yolo-v9-s-608-license-plate-end2end"
OCR_MODEL = "cct-s-v2-global-model"
SAMPLE_FPS = 1.0
PREFERRED_CAMERAS = ("front",)
DETECTOR_CONF_THRESH = 0.35

_engine = None
_engine_lock = threading.Lock()
_provider = ""


def onnx_providers() -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        # CUDA/cuDNN ship as pip wheels; onnxruntime needs them preloaded.
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_engine():
    global _engine, _provider
    with _engine_lock:
        if _engine is not None:
            return _engine
        from fast_alpr import ALPR

        providers = onnx_providers()
        LOGGER.info(
            "Loading FastALPR detector=%s ocr=%s providers=%s",
            DETECTOR_MODEL, OCR_MODEL, providers,
        )
        _engine = ALPR(
            detector_model=DETECTOR_MODEL,
            detector_conf_thresh=DETECTOR_CONF_THRESH,
            detector_providers=providers,
            ocr_model=OCR_MODEL,
            ocr_device="cpu" if providers[0] == "CPUExecutionProvider" else "auto",
            ocr_providers=providers,
        )
        _provider = providers[0]
        LOGGER.info("FastALPR ready on %s", _provider)
        return _engine


def normalize_plate(text: str) -> str:
    return "".join(ch for ch in (text or "").upper() if ch.isalnum())


def mean_confidence(value) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (list, tuple)):
        return float(sum(value) / len(value)) if value else 0.0
    return float(value)


def vehicle_crop_box(
    x1: int, y1: int, x2: int, y2: int,
    frame_w: int, frame_h: int,
    *, scale: float = 10.0, upward: float = 0.28,
) -> tuple[int, int, int, int]:
    """Square crop around a plate, shifted up so more of the car is in view."""
    plate_w = max(1, x2 - x1)
    plate_h = max(1, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(plate_w * scale, plate_h * scale * 1.15, 240.0)
    side = min(side, float(min(frame_w, frame_h)))
    cy -= upward * side
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    size = int(round(side))
    left = max(0, min(left, frame_w - size) if left + size > frame_w else left)
    top = max(0, min(top, frame_h - size) if top + size > frame_h else top)
    right = min(frame_w, left + size)
    bottom = min(frame_h, top + size)
    return left, top, right, bottom


@dataclass
class RawDetection:
    raw_text: str
    norm_text: str
    ocr_confidence: float
    detect_confidence: float
    bbox: tuple[int, int, int, int]
    sharpness: float
    crop_name: str
    vehicle_name: str


@dataclass
class RawFrame:
    camera: str
    elapsed_ms: int
    local_ms: int
    video_file_id: int
    detections: list[RawDetection] = field(default_factory=list)
    image_name: str = ""


def run_plate_scan_job(job) -> None:
    video_set: VideoSet = job.video_set
    if video_set is None:
        raise RuntimeError("Plate scan job has no video set.")
    VideoSet.objects.filter(pk=video_set.pk).update(
        plate_scan_state=VideoSet.PlateScanState.RUNNING
    )
    try:
        _scan(job, video_set)
    except Exception:
        VideoSet.objects.filter(pk=video_set.pk).update(
            plate_scan_state=VideoSet.PlateScanState.FAILED
        )
        raise
    VideoSet.objects.filter(pk=video_set.pk).update(
        plate_scan_state=VideoSet.PlateScanState.COMPLETE,
        plate_scan_version=ANALYSIS_VERSION,
    )


def _scan(job, video_set: VideoSet) -> None:
    files = list(
        video_set.files.filter(camera__in=PREFERRED_CAMERAS, missing=False)
        .order_by("stamp", "path")
    )
    if not files:
        job.report_progress(0, 0, "No front camera in this video set.", force=True)
        return

    job.report_progress(0, 0, "Loading plate models…", force=True)
    engine = load_engine()

    frames_total = sum(
        max(1, int(item.duration_sec * SAMPLE_FPS + 0.5)) for item in files
    )
    frames: list[RawFrame] = []
    # Adjacent one-minute clips can overlap by a second; analyze each
    # event-relative moment only once per camera.
    seen_moments: set[tuple[str, int]] = set()
    done = 0

    for video_file in files:
        offset_sec = (video_file.stamp - video_set.start).total_seconds()
        with tempfile.TemporaryDirectory(prefix="tv2-frames-") as raw_dir:
            try:
                frame_paths = extract_jpeg_sequence(
                    Path(video_file.path), Path(raw_dir), SAMPLE_FPS
                )
            except MediaError as exc:
                LOGGER.warning("Frame extraction failed: %s", exc)
                continue
            for index, frame_path in enumerate(frame_paths):
                local_sec = index / SAMPLE_FPS
                elapsed_sec = offset_sec + local_sec
                moment = (video_file.camera, int(round(elapsed_sec * 1000)))
                if moment in seen_moments:
                    done += 1
                    continue
                seen_moments.add(moment)
                raw_frame = _read_frame(
                    engine, video_set, video_file, elapsed_sec, local_sec, frame_path
                )
                frames.append(raw_frame)
                done += 1
                frames_total = max(frames_total, done)
                job.report_progress(
                    done, frames_total,
                    f"{Path(video_file.path).name} · {sum(len(f.detections) for f in frames)} detections",
                )

    _persist(job, video_set, frames, done, frames_total)


def _read_frame(
    engine,
    video_set: VideoSet,
    video_file: VideoFile,
    elapsed_sec: float,
    local_sec: float,
    frame_path: Path,
) -> RawFrame:
    raw_frame = RawFrame(
        camera=video_file.camera,
        elapsed_ms=int(round(elapsed_sec * 1000)),
        local_ms=int(round(local_sec * 1000)),
        video_file_id=video_file.pk,
    )
    image = cv2.imread(str(frame_path))
    if image is None:
        return raw_frame
    try:
        results = engine.predict(image)
    except Exception:
        LOGGER.exception("ALPR failed on %s", frame_path.name)
        return raw_frame
    height, width = image.shape[:2]
    for result in results:
        ocr = result.ocr
        if ocr is None or not ocr.text:
            continue
        norm = normalize_plate(ocr.text)
        if not norm:
            continue
        box = result.detection.bounding_box
        detection_id = hashlib.sha1(
            f"{video_set.pk}|{video_file.camera}|{elapsed_sec:.2f}|{norm}|{box.x1}|{box.y1}".encode()
        ).hexdigest()[:16]
        crop_name = f"crops/{detection_id}.jpg"
        vehicle_name = f"vehicles/{detection_id}.jpg"
        pad = 6
        x1 = max(0, box.x1 - pad)
        y1 = max(0, box.y1 - pad)
        x2 = min(width, box.x2 + pad)
        y2 = min(height, box.y2 + pad)
        crop = image[y1:y2, x1:x2]
        sharp = quality.sharpness_of(crop)
        _write_media(crop_name, crop)
        vx1, vy1, vx2, vy2 = vehicle_crop_box(
            box.x1, box.y1, box.x2, box.y2, width, height
        )
        _write_media(vehicle_name, image[vy1:vy2, vx1:vx2])
        raw_frame.detections.append(
            RawDetection(
                raw_text=ocr.text,
                norm_text=norm,
                ocr_confidence=round(mean_confidence(ocr.confidence), 3),
                detect_confidence=round(float(result.detection.confidence), 3),
                bbox=(int(box.x1), int(box.y1), int(box.x2), int(box.y2)),
                sharpness=sharp,
                crop_name=crop_name,
                vehicle_name=vehicle_name,
            )
        )
    if raw_frame.detections:
        image_name = f"frames/{video_set.pk}-{raw_frame.camera}-{raw_frame.elapsed_ms}.jpg"
        _write_media(image_name, image)
        raw_frame.image_name = image_name
    return raw_frame


def _write_media(name: str, image: np.ndarray) -> None:
    if image is None or image.size == 0:
        return
    dest = Path(settings.MEDIA_ROOT) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _persist(
    job, video_set: VideoSet, frames: list[RawFrame], done: int, frames_total: int
) -> None:
    job.report_progress(done, frames_total, "Saving results…", force=True)

    repeats: dict[str, int] = {}
    for raw_frame in frames:
        for det in raw_frame.detections:
            repeats[det.norm_text] = repeats.get(det.norm_text, 0) + 1

    lat, lon = video_set.latitude, video_set.longitude
    jurisdiction_cache: dict[str, dict | None] = {
        text: classify_plate(text, lat=lat, lon=lon) for text in repeats
    }

    affected_plates: set[int] = set()

    with transaction.atomic():
        _clear_previous(video_set)

        frame_rows = [
            FrameSample(
                video_file_id=raw.video_file_id,
                video_set=video_set,
                camera=raw.camera,
                elapsed_ms=raw.elapsed_ms,
                local_ms=raw.local_ms,
                wall_time=video_set.start + timedelta(milliseconds=raw.elapsed_ms),
                analysis_version=ANALYSIS_VERSION,
                detection_count=len(raw.detections),
                image=raw.image_name,
            )
            for raw in frames
        ]
        FrameSample.objects.bulk_create(frame_rows)

        detection_rows: list[PlateDetection] = []
        detection_meta: list[tuple[RawDetection, dict | None]] = []
        for raw, frame_row in zip(frames, frame_rows, strict=True):
            for det in raw.detections:
                juris = jurisdiction_cache[det.norm_text]
                verdict = quality.evaluate(
                    norm_text=det.norm_text,
                    ocr_confidence=det.ocr_confidence,
                    detect_confidence=det.detect_confidence,
                    bbox_width=det.bbox[2] - det.bbox[0],
                    sharpness=det.sharpness,
                    jurisdiction_confidence=(
                        None if juris is None else float(juris["confidence"])
                    ),
                    repeats=repeats[det.norm_text],
                )
                detection_rows.append(
                    PlateDetection(
                        frame=frame_row,
                        raw_text=det.raw_text,
                        norm_text=det.norm_text,
                        ocr_confidence=det.ocr_confidence,
                        detect_confidence=det.detect_confidence,
                        bbox_x1=det.bbox[0],
                        bbox_y1=det.bbox[1],
                        bbox_x2=det.bbox[2],
                        bbox_y2=det.bbox[3],
                        crop_image=det.crop_name,
                        vehicle_image=det.vehicle_name,
                        quality_level=verdict.level,
                        quality_score=verdict.score,
                        quality_factors=verdict.factors,
                        status=verdict.status,
                        rejection_reason=verdict.rejection_reason,
                        jurisdiction_code="" if juris is None else str(juris["code"]),
                        series_label="" if juris is None else str(juris["seriesLabel"]),
                        jurisdiction_confidence=(
                            0.0 if juris is None else float(juris["confidence"])
                        ),
                        jurisdiction_alternatives=(
                            [] if juris is None else juris["alternatives"]
                        ),
                        analysis_version=ANALYSIS_VERSION,
                    )
                )
                detection_meta.append((det, juris))
        PlateDetection.objects.bulk_create(detection_rows)

        analysis_rows = [
            AnalysisResult(
                detection=row,
                kind=AnalysisResult.Kind.JURISDICTION,
                version=ANALYSIS_VERSION,
                result=juris,
                confidence=float(juris["confidence"]),
            )
            for row, (_, juris) in zip(detection_rows, detection_meta, strict=True)
            if juris is not None
        ]
        AnalysisResult.objects.bulk_create(analysis_rows)

        # Link accepted detections to plate identities and build sightings.
        accepted = [row for row in detection_rows if row.status == "accepted"]
        for norm_text in {row.norm_text for row in accepted}:
            plate, _ = Plate.objects.get_or_create(text=norm_text)
            affected_plates.add(plate.pk)
            PlateDetection.objects.filter(
                pk__in=[row.pk for row in accepted if row.norm_text == norm_text]
            ).update(plate=plate)
            _upsert_sighting(plate, video_set)

    for plate_pk in affected_plates:
        update_plate_rollups(Plate.objects.get(pk=plate_pk))

    plate_count = len(affected_plates)
    job.report_progress(
        done,
        frames_total,
        f"Found {plate_count} plate{'s' if plate_count != 1 else ''} "
        f"({len([d for f in frames for d in f.detections])} detections).",
        force=True,
    )


def _clear_previous(video_set: VideoSet) -> None:
    """Replace this analysis version's previous results for the set."""
    previous_plates = set(
        Sighting.objects.filter(video_set=video_set).values_list("plate_id", flat=True)
    )
    FrameSample.objects.filter(
        video_set=video_set, analysis_version=ANALYSIS_VERSION
    ).delete()
    Sighting.objects.filter(video_set=video_set).delete()
    # Plates that only existed because of this set get their rollups refreshed
    # after the new results land (they may drop to zero sightings).
    for plate_pk in previous_plates:
        transaction.on_commit(lambda pk=plate_pk: _refresh_or_prune(pk))


def _refresh_or_prune(plate_pk: int) -> None:
    plate = Plate.objects.filter(pk=plate_pk).first()
    if plate is None:
        return
    update_plate_rollups(plate)
    # An automatically created plate whose evidence was fully replaced is
    # noise; user-touched plates are always kept.
    if (
        plate.detection_count == 0
        and plate.sighting_count == 0
        and plate.review_status == Plate.ReviewStatus.AUTO
        and not plate.notes
        and not plate.merged_from.exists()
    ):
        plate.delete()


def _upsert_sighting(plate: Plate, video_set: VideoSet) -> None:
    detections = PlateDetection.objects.filter(
        plate=plate, frame__video_set=video_set, status="accepted"
    ).order_by("frame__elapsed_ms")
    rows = list(detections.select_related("frame"))
    if not rows:
        return
    best = max(rows, key=lambda item: item.quality_score)
    Sighting.objects.update_or_create(
        plate=plate,
        video_set=video_set,
        defaults={
            "first_elapsed_ms": rows[0].frame.elapsed_ms,
            "last_elapsed_ms": rows[-1].frame.elapsed_ms,
            "first_wall_time": rows[0].frame.wall_time,
            "last_wall_time": rows[-1].frame.wall_time,
            "hit_count": len(rows),
            "best_detection": best,
        },
    )


def update_plate_rollups(plate: Plate) -> None:
    """Recompute denormalized aggregates and the plate-level jurisdiction."""
    detections = PlateDetection.objects.filter(plate=plate, status="accepted")
    sightings = Sighting.objects.filter(plate=plate)
    count = detections.count()
    plate.detection_count = count
    plate.sighting_count = sightings.count()
    first = sightings.order_by("first_wall_time").first()
    last = sightings.order_by("-last_wall_time").first()
    plate.first_seen = first.first_wall_time if first else None
    plate.last_seen = last.last_wall_time if last else None
    plate.best_detection = (
        detections.order_by("-quality_score").first() if count else None
    )

    latest_set = (
        last.video_set if last else None
    )
    juris = classify_plate(
        plate.text,
        lat=None if latest_set is None else latest_set.latitude,
        lon=None if latest_set is None else latest_set.longitude,
    )
    if juris is None:
        plate.jurisdiction_code = ""
        plate.jurisdiction_name = ""
        plate.series_id = ""
        plate.series_label = ""
        plate.series_kind = ""
        plate.jurisdiction_confidence = 0.0
        plate.jurisdiction_alternatives = []
    else:
        plate.jurisdiction_code = str(juris["code"])
        plate.jurisdiction_name = str(juris["name"])
        plate.series_id = str(juris["seriesId"])
        plate.series_label = str(juris["seriesLabel"])
        plate.series_kind = str(juris["kind"])
        plate.jurisdiction_confidence = float(juris["confidence"])
        plate.jurisdiction_alternatives = juris["alternatives"]
        AnalysisResult.objects.update_or_create(
            plate=plate,
            kind=AnalysisResult.Kind.JURISDICTION,
            version=ANALYSIS_VERSION,
            defaults={"result": juris, "confidence": float(juris["confidence"])},
        )
    plate.save()
