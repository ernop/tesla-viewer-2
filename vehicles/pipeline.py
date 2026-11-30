"""End-to-end vehicle detection, tracking, plate cross-linking, and VLM identification pipeline."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import transaction

from library.media import probe_video_size
from library.models import VideoSet
from plates.models import AnalysisResult, PlateDetection
from vehicles.classifiers import OllamaVLMClassifier, default_vlm_model
from vehicles.enqueue import ANALYSIS_VERSION
from vehicles.models import VehicleTrack
from vehicles.tracker import TrackObservation, match_track_to_plate

LOGGER = logging.getLogger("tv2.vehicles.pipeline")
PREFERRED_CAMERAS = ("front",)


def run_vehicle_scan_job(
    job,
    *,
    model: str | None = None,
    fps: float = 4.0,
    limit: int | None = None,
) -> None:
    video_set: VideoSet = job.video_set
    if video_set is None:
        raise RuntimeError("Vehicle scan job has no video set.")
    VideoSet.objects.filter(pk=video_set.pk).update(
        vehicle_scan_state=VideoSet.PlateScanState.RUNNING
    )
    try:
        _scan_vehicles(job, video_set, model=model, fps=fps, limit=limit)
    except Exception:
        VideoSet.objects.filter(pk=video_set.pk).update(
            vehicle_scan_state=VideoSet.PlateScanState.FAILED
        )
        raise
    VideoSet.objects.filter(pk=video_set.pk).update(
        vehicle_scan_state=VideoSet.PlateScanState.COMPLETE,
        vehicle_scan_version=ANALYSIS_VERSION,
    )


def _run_stage1_subprocess(
    video_set: VideoSet,
    clips_spec: list[dict],
    *,
    fps: float,
) -> dict:
    crops_dir = Path(settings.MEDIA_ROOT) / "vehicle_tracks" / str(video_set.pk)
    models_dir = Path(settings.DATA_DIR) / "models"
    worker_script = Path(__file__).resolve().parent / "detect_worker.py"

    with tempfile.TemporaryDirectory(prefix=f"tv2-veh-{video_set.pk}-") as tmp_dir:
        tmp = Path(tmp_dir)
        spec_path = tmp / "spec.json"
        out_path = tmp / "tracks.json"
        spec = {
            "clips": clips_spec,
            "models_dir": str(models_dir),
            "crops_dir": str(crops_dir),
            "media_root": str(settings.MEDIA_ROOT),
            "fps": fps,
            "lane": "backfill",
            "who": f"Tesla Viewer 2: vehicle detector (set {video_set.pk})",
        }
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(worker_script), "--spec", str(spec_path), "--out", str(out_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise RuntimeError(f"Stage 1 vehicle detector failed: {err[:1500]}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def _build_plate_index(video_set: VideoSet, camera: str) -> list[dict]:
    rows = (
        PlateDetection.objects.filter(
            frame__video_set=video_set,
            frame__camera=camera,
            status=PlateDetection.Status.ACCEPTED,
            plate__isnull=False,
        )
        .select_related("frame")
        .values(
            "plate_id",
            "frame__elapsed_ms",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "quality_score",
        )
    )
    return [
        {
            "plate_id": r["plate_id"],
            "elapsed_ms": r["frame__elapsed_ms"],
            "bbox_x1": r["bbox_x1"],
            "bbox_y1": r["bbox_y1"],
            "bbox_x2": r["bbox_x2"],
            "bbox_y2": r["bbox_y2"],
            "quality_score": r["quality_score"],
        }
        for r in rows
    ]


def _scan_vehicles(
    job,
    video_set: VideoSet,
    *,
    model: str | None = None,
    fps: float = 4.0,
    limit: int | None = None,
) -> None:
    files = list(
        video_set.files.filter(camera__in=PREFERRED_CAMERAS, missing=False).order_by(
            "stamp", "path"
        )
    )
    if not files:
        raise RuntimeError(f"VideoSet #{video_set.pk} has no available front camera clips.")

    clips_spec = []
    for vf in files:
        path = Path(vf.path)
        if not path.is_file():
            raise RuntimeError(f"Clip file missing on disk: {path}")
        width, height = probe_video_size(path)
        clips_spec.append(
            {
                "video_file_id": vf.pk,
                "path": str(path),
                "offset_sec": (vf.stamp - video_set.start).total_seconds(),
                "width": width,
                "height": height,
            }
        )

    job.report_progress(0, 0, "Detecting & tracking vehicles…", force=True)
    stage1 = _run_stage1_subprocess(video_set, clips_spec, fps=fps)
    raw_tracks = stage1.get("tracks", [])
    if limit is not None and limit >= 0:
        raw_tracks = raw_tracks[:limit]

    LOGGER.info(
        "Stage 1 VideoSet #%s: provider=%s peak_gpu_gb=%s frames=%s tracks=%s",
        video_set.pk,
        stage1.get("provider"),
        stage1.get("peak_gpu_gb"),
        stage1.get("frames_processed"),
        len(raw_tracks),
    )

    plate_dets = _build_plate_index(video_set, camera="front")
    with transaction.atomic():
        VehicleTrack.objects.filter(
            video_set=video_set, analysis_version=ANALYSIS_VERSION
        ).delete()
        track_rows: list[VehicleTrack] = []
        for item in raw_tracks:
            observations = [
                TrackObservation(
                    elapsed_ms=int(o["elapsed_ms"]),
                    local_ms=0,
                    video_file_id=0,
                    bbox=tuple(int(v) for v in o["bbox"]),
                    confidence=0.0,
                    sharpness=0.0,
                    crop_score=0.0,
                    label=item["detector_label"],
                )
                for o in item.get("observations", [])
            ]
            plate_id = match_track_to_plate(observations, plate_dets)
            bx1, by1, bx2, by2 = item["best_bbox"]
            first_ms = int(item["first_elapsed_ms"])
            last_ms = int(item["last_elapsed_ms"])
            track_rows.append(
                VehicleTrack(
                    video_set=video_set,
                    plate_id=plate_id,
                    camera="front",
                    track_number=int(item["track_number"]),
                    detector_label=str(item["detector_label"]),
                    first_elapsed_ms=first_ms,
                    last_elapsed_ms=last_ms,
                    best_elapsed_ms=int(item["best_elapsed_ms"]),
                    first_wall_time=video_set.start + timedelta(milliseconds=first_ms),
                    last_wall_time=video_set.start + timedelta(milliseconds=last_ms),
                    frame_count=int(item["frame_count"]),
                    best_bbox_x1=int(bx1),
                    best_bbox_y1=int(by1),
                    best_bbox_x2=int(bx2),
                    best_bbox_y2=int(by2),
                    best_detect_confidence=float(item["best_detect_confidence"]),
                    best_sharpness=float(item["best_sharpness"]),
                    crop_image=str(item.get("crop_image") or ""),
                    secondary_crop_image=str(item.get("secondary_crop_image") or ""),
                    analysis_version=ANALYSIS_VERSION,
                )
            )
        VehicleTrack.objects.bulk_create(track_rows)

    persisted = list(
        VehicleTrack.objects.filter(
            video_set=video_set, analysis_version=ANALYSIS_VERSION
        ).order_by("first_elapsed_ms", "track_number")
    )
    total = len(persisted)
    if total == 0:
        job.report_progress(0, 0, "No vehicles met tracking criteria.", force=True)
        return

    chosen_model = model or default_vlm_model()
    job.report_progress(
        0,
        total,
        f"Identifying {total} vehicle(s) with {chosen_model}…",
        force=True,
    )

    identified_count = 0
    error_count = 0
    media_root = Path(settings.MEDIA_ROOT)
    classifier = OllamaVLMClassifier(
        model=chosen_model,
        lane="backfill",
        who=f"Tesla Viewer 2: vehicle classifier (set {video_set.pk})",
    )

    with classifier:
        for idx, trk in enumerate(persisted, start=1):
            classifier.yield_if_needed()
            img_paths = []
            if trk.crop_image:
                p1 = media_root / trk.crop_image.name
                if p1.is_file():
                    img_paths.append(p1)
            if trk.secondary_crop_image:
                p2 = media_root / trk.secondary_crop_image.name
                if p2.is_file():
                    img_paths.append(p2)

            if not img_paths:
                trk.classifier_model = chosen_model
                trk.error = "Missing vehicle crop file on disk."
                trk.save(update_fields=["classifier_model", "error"])
                error_count += 1
                continue

            try:
                res = classifier.classify_images(img_paths)
                attrs = res.attrs
                trk.classifier_model = chosen_model
                trk.identifiable = attrs["identifiable"]
                trk.make = attrs["make"]
                trk.model = attrs["model"]
                trk.generation = attrs["generation"]
                trk.year_min = attrs["year_min"]
                trk.year_max = attrs["year_max"]
                trk.trim = attrs["trim"]
                trk.body_type = attrs["body_type"]
                trk.color = attrs["color"]
                trk.view_angle = attrs["view_angle"]
                trk.confidence = attrs["confidence"]
                trk.visual_cues = attrs["visual_cues"]
                trk.raw_response = res.raw_response
                trk.error = ""
                if trk.identifiable and trk.make != "Unknown":
                    identified_count += 1
            except Exception as exc:
                LOGGER.warning(
                    "Classification failed for VideoSet #%s track #%s: %s",
                    video_set.pk,
                    trk.track_number,
                    exc,
                )
                trk.classifier_model = chosen_model
                trk.error = str(exc)[:1000]
                error_count += 1

            trk.save(
                update_fields=[
                    "classifier_model",
                    "identifiable",
                    "make",
                    "model",
                    "generation",
                    "year_min",
                    "year_max",
                    "trim",
                    "body_type",
                    "color",
                    "view_angle",
                    "confidence",
                    "visual_cues",
                    "raw_response",
                    "error",
                ]
            )
            if trk.plate_id and trk.identifiable and trk.make != "Unknown":
                AnalysisResult.objects.update_or_create(
                    plate_id=trk.plate_id,
                    kind=AnalysisResult.Kind.VEHICLE_ATTRIBUTES,
                    version=ANALYSIS_VERSION,
                    defaults={
                        "result": {
                            "make": trk.make,
                            "model": trk.model,
                            "generation": trk.generation,
                            "year_min": trk.year_min,
                            "year_max": trk.year_max,
                            "trim": trk.trim,
                            "body_type": trk.body_type,
                            "color": trk.color,
                            "classifier_model": chosen_model,
                            "video_set_id": video_set.pk,
                            "track_id": trk.pk,
                        },
                        "confidence": trk.confidence,
                    },
                )

            job.report_progress(
                idx,
                total,
                f"{chosen_model}: {idx}/{total} ({identified_count} identified, {error_count} errors)",
                force=(idx == total),
            )

    if error_count == total and total > 0:
        raise RuntimeError(
            f"All {total} vehicle classifications failed (last error: {persisted[-1].error})"
        )
