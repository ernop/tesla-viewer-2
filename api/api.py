from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import logging

from django.db.models import Count, Q
from django.shortcuts import get_object_or_404
from ninja import NinjaAPI

from api import schemas
from jobs.models import Job
from library.models import MediaSource, VideoFile, VideoSet
from plates.models import Plate, PlateDetection, Sighting
from vehicles.enqueue import enqueue_vehicle_scan
from vehicles.models import VehicleTrack
from vehicles.summary import build_vehicle_summary

LOGGER = logging.getLogger("tv2.api")
api = NinjaAPI(title="Tesla Viewer 2 API", version="1")


def _file_url(file_field) -> str | None:
    return file_field.url if file_field else None


def _plate_images(plate: Plate) -> tuple[str | None, str | None]:
    best = plate.best_detection
    if best is None:
        return None, None
    return _file_url(best.crop_image), _file_url(best.vehicle_image)


# -- library and calendar ---------------------------------------------------


@api.get("/library", response=schemas.LibraryOut)
def library(request):
    sources = []
    for source in MediaSource.objects.annotate(
        n_sets=Count("video_sets", distinct=True)
    ):
        sources.append(
            {
                "id": source.pk,
                "label": source.label or source.path,
                "path": source.path,
                "available": source.available,
                "last_scan_at": source.last_scan_at,
                "video_sets": source.n_sets,
                "files": VideoFile.objects.filter(video_set__source=source).count(),
            }
        )
    days = VideoSet.objects.dates("start", "day")
    months = sorted({f"{d:%Y-%m}" for d in days})
    return {
        "sources": sources,
        "totals": {
            "video_sets": VideoSet.objects.count(),
            "files": VideoFile.objects.count(),
            "plates": Plate.objects.exclude(review_status="merged").count(),
            "detections": PlateDetection.objects.count(),
            "sightings": Sighting.objects.count(),
        },
        "first_day": f"{days[0]:%Y-%m-%d}" if days else None,
        "last_day": f"{days[len(days) - 1]:%Y-%m-%d}" if days else None,
        "months": months,
    }


@api.get("/calendar/{int:year}/{int:month}", response=list[schemas.CalendarDayOut])
def calendar(request, year: int, month: int):
    start = datetime(year, month, 1)
    end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
    sets = VideoSet.objects.filter(start__gte=start, start__lt=end)
    by_day: dict[str, list[VideoSet]] = defaultdict(list)
    for video_set in sets:
        by_day[f"{video_set.start:%Y-%m-%d}"].append(video_set)
    out = []
    for day_key in sorted(by_day):
        group = by_day[day_key]
        kinds: dict[str, int] = defaultdict(int)
        for item in group:
            kinds[item.kind] += 1
        out.append(
            {
                "date": day_key,
                "video_sets": len(group),
                "duration_sec": sum(item.duration_sec for item in group),
                "first_start": min(item.start for item in group),
                "kinds": dict(kinds),
            }
        )
    return out


# -- days and video sets ----------------------------------------------------


def _set_summary(
    video_set: VideoSet,
    plate_counts: dict[int, int],
    vehicle_counts: dict[int, int] | None = None,
) -> dict:
    v_counts = vehicle_counts or {}
    return {
        "id": video_set.pk,
        "kind": video_set.kind,
        "start": video_set.start,
        "duration_sec": video_set.duration_sec,
        "source_label": str(video_set.source),
        "city": video_set.city,
        "street": video_set.street,
        "reason": video_set.reason,
        "cameras": video_set.cameras(),
        "plate_count": plate_counts.get(video_set.pk, 0),
        "plate_scan_state": video_set.plate_scan_state,
        "vehicle_count": v_counts.get(video_set.pk, 0),
        "vehicle_scan_state": video_set.vehicle_scan_state,
        "latitude": video_set.latitude,
        "longitude": video_set.longitude,
    }


@api.get("/days/{day}", response=list[schemas.VideoSetSummaryOut])
def day_sets(request, day: date):
    sets = list(
        VideoSet.objects.filter(
            start__gte=datetime.combine(day, datetime.min.time()),
            start__lt=datetime.combine(day + timedelta(days=1), datetime.min.time()),
        )
        .select_related("source")
        .order_by("start")
    )
    counts = dict(
        Sighting.objects.filter(video_set__in=sets)
        .values_list("video_set")
        .annotate(n=Count("id"))
    )
    vehicle_counts = dict(
        VehicleTrack.objects.filter(video_set__in=sets)
        .values_list("video_set")
        .annotate(n=Count("id"))
    )
    return [_set_summary(item, counts, vehicle_counts) for item in sets]


@api.get("/videosets/{int:set_id}", response=schemas.VideoSetDetailOut)
def video_set_detail(request, set_id: int):
    video_set = get_object_or_404(
        VideoSet.objects.select_related("source"), pk=set_id
    )
    counts = dict(
        Sighting.objects.filter(video_set=video_set)
        .values_list("video_set")
        .annotate(n=Count("id"))
    )
    tracks = list(
        video_set.vehicle_tracks.select_related("plate").order_by(
            "first_elapsed_ms", "track_number"
        )
    )
    payload = _set_summary(video_set, counts, {video_set.pk: len(tracks)})
    payload["files"] = [
        {
            "id": item.pk,
            "camera": item.camera,
            "stamp": item.stamp,
            "duration_sec": item.duration_sec,
            "missing": item.missing,
            "damaged": item.damaged,
        }
        for item in video_set.files.order_by("stamp", "camera")
    ]
    sightings = (
        video_set.sightings.select_related("plate", "best_detection")
        .order_by("first_elapsed_ms")
    )
    payload["sightings"] = [
        {
            "plate_text": item.plate.text,
            "jurisdiction_code": item.plate.jurisdiction_code,
            "hit_count": item.hit_count,
            "first_elapsed_ms": item.first_elapsed_ms,
            "last_elapsed_ms": item.last_elapsed_ms,
            "crop_url": _file_url(item.best_detection.crop_image)
            if item.best_detection
            else None,
            "vehicle_url": _file_url(item.best_detection.vehicle_image)
            if item.best_detection
            else None,
            "quality_level": item.best_detection.quality_level
            if item.best_detection
            else None,
        }
        for item in sightings
    ]
    payload["vehicle_summary"] = build_vehicle_summary(tracks)
    payload["vehicles"] = [
        {
            "id": trk.pk,
            "track_number": trk.track_number,
            "camera": trk.camera,
            "detector_label": trk.detector_label,
            "first_elapsed_ms": trk.first_elapsed_ms,
            "last_elapsed_ms": trk.last_elapsed_ms,
            "best_elapsed_ms": trk.best_elapsed_ms,
            "frame_count": trk.frame_count,
            "crop_url": _file_url(trk.crop_image),
            "secondary_crop_url": _file_url(trk.secondary_crop_image),
            "identifiable": trk.identifiable,
            "make": trk.make,
            "model": trk.model,
            "generation": trk.generation,
            "year_min": trk.year_min,
            "year_max": trk.year_max,
            "year_range": trk.year_range_label,
            "trim": trk.trim,
            "body_type": trk.body_type,
            "color": trk.color,
            "view_angle": trk.view_angle,
            "confidence": trk.confidence,
            "visual_cues": trk.visual_cues,
            "classifier_model": trk.classifier_model,
            "plate_text": trk.plate.text if trk.plate_id else None,
            "error": trk.error,
        }
        for trk in tracks
    ]
    return payload


@api.post(
    "/videosets/{int:set_id}/scan-vehicles",
    response={
        200: schemas.VehicleScanQueuedOut,
        400: schemas.ApiErrorOut,
        404: schemas.ApiErrorOut,
        500: schemas.ApiErrorOut,
    },
)
def scan_vehicles_for_set(request, set_id: int):
    video_set = VideoSet.objects.filter(pk=set_id).first()
    if video_set is None:
        LOGGER.warning(
            "POST /api/videosets/%s/scan-vehicles rejected status=404 error_code=video_set_not_found",
            set_id,
        )
        return 404, {
            "error_code": "video_set_not_found",
            "detail": f"Video set {set_id} not found.",
        }
    has_front = video_set.files.filter(camera="front", missing=False).exists()
    if not has_front:
        LOGGER.warning(
            "POST /api/videosets/%s/scan-vehicles rejected status=400 error_code=no_front_camera",
            set_id,
        )
        return 400, {
            "error_code": "no_front_camera",
            "detail": "Video set has no available front camera files.",
        }
    try:
        job, created = enqueue_vehicle_scan(video_set, priority=10)
        video_set.refresh_from_db(fields=["vehicle_scan_state"])
    except Exception as exc:
        LOGGER.exception(
            "POST /api/videosets/%s/scan-vehicles failed status=500 error_code=enqueue_failed",
            set_id,
        )
        return 500, {
            "error_code": "enqueue_failed",
            "detail": f"Could not enqueue vehicle scan: {exc}",
        }
    return 200, {
        "job_id": job.pk,
        "created": created,
        "vehicle_scan_state": video_set.vehicle_scan_state,
    }


# -- plates ------------------------------------------------------------------


@api.get("/plates", response=schemas.PlatePageOut)
def plates(
    request,
    q: str = "",
    jurisdiction: str = "",
    review: str = "",
    sort: str = "-last_seen",
    page: int = 1,
    page_size: int = 60,
):
    queryset = Plate.objects.exclude(review_status="merged").select_related(
        "best_detection"
    )
    if q:
        queryset = queryset.filter(text__icontains=q.strip().upper())
    if jurisdiction == "unclassified":
        queryset = queryset.filter(jurisdiction_code="")
    elif jurisdiction:
        queryset = queryset.filter(jurisdiction_code=jurisdiction)
    if review:
        queryset = queryset.filter(review_status=review)
    allowed_sorts = {
        "-last_seen", "last_seen", "-first_seen", "first_seen",
        "-sighting_count", "-detection_count", "text",
    }
    if sort not in allowed_sorts:
        sort = "-last_seen"
    queryset = queryset.order_by(sort, "text")
    total = queryset.count()
    page = max(1, page)
    page_size = min(max(1, page_size), 200)
    items = []
    for plate in queryset[(page - 1) * page_size : page * page_size]:
        crop_url, vehicle_url = _plate_images(plate)
        items.append(
            {
                "text": plate.text,
                "jurisdiction_code": plate.jurisdiction_code,
                "jurisdiction_name": plate.jurisdiction_name,
                "series_label": plate.series_label,
                "jurisdiction_confidence": plate.jurisdiction_confidence,
                "review_status": plate.review_status,
                "sighting_count": plate.sighting_count,
                "detection_count": plate.detection_count,
                "first_seen": plate.first_seen,
                "last_seen": plate.last_seen,
                "crop_url": crop_url,
                "vehicle_url": vehicle_url,
            }
        )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@api.get("/plates/{text}", response=schemas.PlateProfileOut)
def plate_profile(request, text: str):
    plate = get_object_or_404(
        Plate.objects.select_related("best_detection"), text=text.strip().upper()
    )
    sightings = list(
        plate.sightings.select_related("video_set__source", "best_detection")
        .order_by("-first_wall_time")
    )
    places: list[str] = []
    events = []
    for item in sightings:
        video_set = item.video_set
        place = ", ".join(p for p in (video_set.city, video_set.street) if p)
        if place and place not in places:
            places.append(place)
        events.append(
            {
                "video_set_id": video_set.pk,
                "kind": video_set.kind,
                "start": video_set.start,
                "city": video_set.city,
                "street": video_set.street,
                "source_label": str(video_set.source),
                "hit_count": item.hit_count,
                "first_elapsed_ms": item.first_elapsed_ms,
                "crop_url": _file_url(item.best_detection.crop_image)
                if item.best_detection
                else None,
            }
        )
    distinct_days = len(
        {f"{item.first_wall_time:%Y-%m-%d}" for item in sightings if item.first_wall_time}
    )
    detections = [
        {
            "id": det.pk,
            "raw_text": det.raw_text,
            "ocr_confidence": det.ocr_confidence,
            "detect_confidence": det.detect_confidence,
            "quality_level": det.quality_level,
            "quality_score": det.quality_score,
            "bbox": [det.bbox_x1, det.bbox_y1, det.bbox_x2, det.bbox_y2],
            "crop_url": _file_url(det.crop_image),
            "vehicle_url": _file_url(det.vehicle_image),
            "frame_url": _file_url(det.frame.image),
            "camera": det.frame.camera,
            "elapsed_ms": det.frame.elapsed_ms,
            "wall_time": det.frame.wall_time,
            "video_set_id": det.frame.video_set_id,
        }
        for det in plate.detections.select_related("frame").order_by(
            "-quality_score", "frame__wall_time"
        )[:120]
    ]
    crop_url, vehicle_url = _plate_images(plate)
    return {
        "text": plate.text,
        "review_status": plate.review_status,
        "jurisdiction_code": plate.jurisdiction_code,
        "jurisdiction_name": plate.jurisdiction_name,
        "series_label": plate.series_label,
        "series_kind": plate.series_kind,
        "jurisdiction_confidence": plate.jurisdiction_confidence,
        "alternatives": plate.jurisdiction_alternatives or [],
        "first_seen": plate.first_seen,
        "last_seen": plate.last_seen,
        "detection_count": plate.detection_count,
        "sighting_count": plate.sighting_count,
        "distinct_days": distinct_days,
        "crop_url": crop_url,
        "vehicle_url": vehicle_url,
        "places": places,
        "events": events,
        "detections": detections,
    }


# -- jobs --------------------------------------------------------------------


@api.get("/jobs/summary", response=schemas.JobsSummaryOut)
def jobs_summary(request):
    queued = Job.objects.filter(state=Job.State.QUEUED).count()
    failed = Job.objects.filter(state=Job.State.FAILED).count()
    running = Job.objects.filter(state=Job.State.RUNNING)
    current = running.first()
    return {
        "queued": queued,
        "running": running.count(),
        "failed": failed,
        "message": current.message if current else "",
        "progress_done": current.progress_done if current else 0,
        "progress_total": current.progress_total if current else 0,
    }
