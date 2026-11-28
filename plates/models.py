from __future__ import annotations

from django.db import models
from django.db.models import Q


class Plate(models.Model):
    """One plate identity: normalized text plus classification and review
    history. Detections are evidence attached to it, never merged away."""

    class ReviewStatus(models.TextChoices):
        AUTO = "auto", "Automatic"
        VERIFIED = "verified", "Verified"
        NEEDS_REVIEW = "needs_review", "Needs review"
        REJECTED = "rejected", "Rejected"
        MERGED = "merged", "Merged into another plate"

    text = models.CharField(max_length=16, unique=True)
    review_status = models.CharField(
        max_length=16,
        choices=ReviewStatus.choices,
        default=ReviewStatus.AUTO,
        db_index=True,
    )
    merged_into = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="merged_from"
    )

    # Aggregated jurisdiction assessment (evidence-weighted across detections).
    jurisdiction_code = models.CharField(max_length=4, blank=True, default="", db_index=True)
    jurisdiction_name = models.CharField(max_length=64, blank=True, default="")
    series_id = models.CharField(max_length=64, blank=True, default="")
    series_label = models.CharField(max_length=128, blank=True, default="")
    series_kind = models.CharField(max_length=32, blank=True, default="")
    jurisdiction_confidence = models.FloatField(default=0.0)
    jurisdiction_alternatives = models.JSONField(default=list, blank=True)

    # Denormalized rollups, maintained by the pipeline.
    first_seen = models.DateTimeField(null=True, blank=True, db_index=True)
    last_seen = models.DateTimeField(null=True, blank=True, db_index=True)
    detection_count = models.IntegerField(default=0)
    sighting_count = models.IntegerField(default=0)
    best_detection = models.ForeignKey(
        "PlateDetection", null=True, blank=True, on_delete=models.SET_NULL, related_name="+"
    )

    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-last_seen"]

    def __str__(self) -> str:
        return self.text


class FrameSample(models.Model):
    """One analyzed video frame. Rows are cheap metadata; the frame image is
    only kept on disk when something was detected in it."""

    video_file = models.ForeignKey(
        "library.VideoFile", on_delete=models.CASCADE, related_name="frames"
    )
    # Denormalized so a video set's frames/detections can be queried directly.
    video_set = models.ForeignKey(
        "library.VideoSet", on_delete=models.CASCADE, related_name="frames"
    )
    camera = models.CharField(max_length=32)
    elapsed_ms = models.IntegerField(help_text="Milliseconds since video-set start.")
    local_ms = models.IntegerField(help_text="Milliseconds inside the clip file.")
    wall_time = models.DateTimeField(db_index=True)
    analysis_version = models.IntegerField(default=1)
    detection_count = models.IntegerField(default=0)
    image = models.FileField(upload_to="frames/", blank=True, default="")

    class Meta:
        ordering = ["video_set", "elapsed_ms"]
        constraints = [
            models.UniqueConstraint(
                fields=["video_set", "camera", "elapsed_ms", "analysis_version"],
                name="framesample_unique_moment",
            )
        ]

    def __str__(self) -> str:
        return f"{self.camera} @ {self.elapsed_ms / 1000:.1f}s of set {self.video_set_id}"

    @property
    def elapsed_sec(self) -> float:
        return self.elapsed_ms / 1000.0


class PlateDetection(models.Model):
    """One plate reading in one frame (a 'plate instance')."""

    class QualityLevel(models.TextChoices):
        REJECTED = "rejected", "Rejected"
        LOW = "low", "Low"
        CANDIDATE = "candidate", "Candidate"
        GOOD = "good", "Good"
        VERIFIED = "verified", "Verified"

    class Status(models.TextChoices):
        ACCEPTED = "accepted", "Accepted"
        NEEDS_REVIEW = "needs_review", "Needs review"
        REJECTED = "rejected", "Rejected"
        RETRY_QUEUED = "retry_queued", "Retry queued"

    frame = models.ForeignKey(
        FrameSample, on_delete=models.CASCADE, related_name="detections"
    )
    plate = models.ForeignKey(
        Plate, null=True, blank=True, on_delete=models.SET_NULL, related_name="detections"
    )

    raw_text = models.CharField(max_length=32, blank=True, default="")
    norm_text = models.CharField(max_length=16, db_index=True)
    ocr_confidence = models.FloatField(default=0.0)
    detect_confidence = models.FloatField(default=0.0)
    ocr_alternatives = models.JSONField(default=list, blank=True)

    bbox_x1 = models.IntegerField(default=0)
    bbox_y1 = models.IntegerField(default=0)
    bbox_x2 = models.IntegerField(default=0)
    bbox_y2 = models.IntegerField(default=0)

    crop_image = models.FileField(upload_to="crops/", blank=True, default="")
    vehicle_image = models.FileField(upload_to="vehicles/", blank=True, default="")

    quality_level = models.CharField(
        max_length=16, choices=QualityLevel.choices, default=QualityLevel.LOW, db_index=True
    )
    quality_score = models.FloatField(default=0.0)
    quality_factors = models.JSONField(default=dict, blank=True)

    status = models.CharField(
        max_length=16, choices=Status.choices, default=Status.NEEDS_REVIEW, db_index=True
    )
    rejection_reason = models.CharField(max_length=200, blank=True, default="")

    # Per-detection jurisdiction guess (an auto-analysis snapshot).
    jurisdiction_code = models.CharField(max_length=4, blank=True, default="", db_index=True)
    series_label = models.CharField(max_length=128, blank=True, default="")
    jurisdiction_confidence = models.FloatField(default=0.0)
    jurisdiction_alternatives = models.JSONField(default=list, blank=True)

    analysis_version = models.IntegerField(default=1)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["frame__video_set", "frame__elapsed_ms"]
        indexes = [models.Index(fields=["norm_text", "status"])]

    def __str__(self) -> str:
        return f"{self.norm_text or self.raw_text} ({self.quality_level})"

    @property
    def bbox_width(self) -> int:
        return self.bbox_x2 - self.bbox_x1

    @property
    def bbox_height(self) -> int:
        return self.bbox_y2 - self.bbox_y1


class Sighting(models.Model):
    """Rollup of one plate appearing in one video set. The bidirectional
    bridge between plate history and video review."""

    plate = models.ForeignKey(Plate, on_delete=models.CASCADE, related_name="sightings")
    video_set = models.ForeignKey(
        "library.VideoSet", on_delete=models.CASCADE, related_name="sightings"
    )
    first_elapsed_ms = models.IntegerField(default=0)
    last_elapsed_ms = models.IntegerField(default=0)
    first_wall_time = models.DateTimeField(null=True, blank=True)
    last_wall_time = models.DateTimeField(null=True, blank=True)
    hit_count = models.IntegerField(default=0)
    best_detection = models.ForeignKey(
        PlateDetection, null=True, blank=True, on_delete=models.SET_NULL, related_name="+"
    )

    class Meta:
        ordering = ["-first_wall_time"]
        constraints = [
            models.UniqueConstraint(fields=["plate", "video_set"], name="sighting_unique")
        ]

    def __str__(self) -> str:
        return f"{self.plate} in set {self.video_set_id} ({self.hit_count} hits)"


class AnalysisResult(models.Model):
    """A versioned automatic analysis attached to a plate or a detection.
    Keeps provenance: what was derived, by which analyzer version, from what."""

    class Kind(models.TextChoices):
        JURISDICTION = "jurisdiction", "Jurisdiction"
        ISSUANCE_YEAR = "issuance_year", "Issuance year"
        VEHICLE_ATTRIBUTES = "vehicle_attributes", "Vehicle attributes"
        OTHER = "other", "Other"

    plate = models.ForeignKey(
        Plate, null=True, blank=True, on_delete=models.CASCADE, related_name="analyses"
    )
    detection = models.ForeignKey(
        PlateDetection, null=True, blank=True, on_delete=models.CASCADE, related_name="analyses"
    )
    kind = models.CharField(max_length=32, choices=Kind.choices, db_index=True)
    version = models.IntegerField(default=1)
    result = models.JSONField(default=dict)
    confidence = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                condition=(
                    (Q(plate__isnull=False) & Q(detection__isnull=True))
                    | (Q(plate__isnull=True) & Q(detection__isnull=False))
                ),
                name="analysis_exactly_one_subject",
            )
        ]

    def __str__(self) -> str:
        subject = self.plate or self.detection
        return f"{self.get_kind_display()} v{self.version} on {subject}"
