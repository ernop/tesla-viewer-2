from __future__ import annotations

from datetime import datetime

from ninja import Schema


class SourceOut(Schema):
    id: int
    label: str
    path: str
    available: bool
    last_scan_at: datetime | None
    video_sets: int
    files: int


class TotalsOut(Schema):
    video_sets: int
    files: int
    plates: int
    detections: int
    sightings: int


class LibraryOut(Schema):
    sources: list[SourceOut]
    totals: TotalsOut
    first_day: str | None
    last_day: str | None
    months: list[str]


class CalendarDayOut(Schema):
    date: str
    video_sets: int
    duration_sec: float
    first_start: datetime | None
    kinds: dict[str, int]


class VideoSetSummaryOut(Schema):
    id: int
    kind: str
    start: datetime
    duration_sec: float
    source_label: str
    city: str
    street: str
    reason: str
    cameras: list[str]
    plate_count: int
    plate_scan_state: str
    vehicle_count: int = 0
    vehicle_scan_state: str = "none"
    latitude: float | None
    longitude: float | None


class VideoFileOut(Schema):
    id: int
    camera: str
    stamp: datetime
    duration_sec: float
    missing: bool
    damaged: bool


class SightingOut(Schema):
    plate_text: str
    jurisdiction_code: str
    hit_count: int
    first_elapsed_ms: int
    last_elapsed_ms: int
    crop_url: str | None
    vehicle_url: str | None
    quality_level: str | None


class VehicleYearRangeOut(Schema):
    years: str
    count: int


class VehicleModelBucketOut(Schema):
    model: str
    count: int
    year_ranges: list[VehicleYearRangeOut]


class VehicleMakeBucketOut(Schema):
    make: str
    count: int
    share_pct: float
    models: list[VehicleModelBucketOut]


class VehicleBodyTypeBucketOut(Schema):
    body_type: str
    count: int


class VehicleColorBucketOut(Schema):
    color: str
    count: int


class VehicleSummaryOut(Schema):
    total_vehicles: int
    identified_vehicles: int
    unidentified_vehicles: int
    distinct_makes: int
    classifier_models: list[str]
    by_make: list[VehicleMakeBucketOut]
    by_body_type: list[VehicleBodyTypeBucketOut]
    by_color: list[VehicleColorBucketOut]


class VehicleTrackOut(Schema):
    id: int
    track_number: int
    camera: str
    detector_label: str
    first_elapsed_ms: int
    last_elapsed_ms: int
    best_elapsed_ms: int
    frame_count: int
    crop_url: str | None
    secondary_crop_url: str | None
    identifiable: bool
    make: str
    model: str
    generation: str
    year_min: int | None
    year_max: int | None
    year_range: str
    trim: str
    body_type: str
    color: str
    view_angle: str
    confidence: float
    visual_cues: str
    classifier_model: str
    plate_text: str | None
    error: str


class VehicleScanQueuedOut(Schema):
    job_id: int
    created: bool
    vehicle_scan_state: str


class ApiErrorOut(Schema):
    error_code: str
    detail: str


class VideoSetDetailOut(VideoSetSummaryOut):
    files: list[VideoFileOut]
    sightings: list[SightingOut]
    vehicle_summary: VehicleSummaryOut
    vehicles: list[VehicleTrackOut]


class PlateListItemOut(Schema):
    text: str
    jurisdiction_code: str
    jurisdiction_name: str
    series_label: str
    jurisdiction_confidence: float
    review_status: str
    sighting_count: int
    detection_count: int
    first_seen: datetime | None
    last_seen: datetime | None
    crop_url: str | None
    vehicle_url: str | None


class PlatePageOut(Schema):
    items: list[PlateListItemOut]
    total: int
    page: int
    page_size: int


class PlateEventOut(Schema):
    video_set_id: int
    kind: str
    start: datetime
    city: str
    street: str
    source_label: str
    hit_count: int
    first_elapsed_ms: int
    crop_url: str | None


class JurisdictionAltOut(Schema):
    code: str
    name: str
    seriesLabel: str | None = None
    confidence: float


class DetectionOut(Schema):
    id: int
    raw_text: str
    ocr_confidence: float
    detect_confidence: float
    quality_level: str
    quality_score: float
    bbox: list[int]
    crop_url: str | None
    vehicle_url: str | None
    frame_url: str | None
    camera: str
    elapsed_ms: int
    wall_time: datetime
    video_set_id: int


class PlateProfileOut(Schema):
    text: str
    review_status: str
    jurisdiction_code: str
    jurisdiction_name: str
    series_label: str
    series_kind: str
    jurisdiction_confidence: float
    alternatives: list[dict]
    first_seen: datetime | None
    last_seen: datetime | None
    detection_count: int
    sighting_count: int
    distinct_days: int
    crop_url: str | None
    vehicle_url: str | None
    places: list[str]
    events: list[PlateEventOut]
    detections: list[DetectionOut]


class JobsSummaryOut(Schema):
    queued: int
    running: int
    failed: int
    message: str
    progress_done: int
    progress_total: int
